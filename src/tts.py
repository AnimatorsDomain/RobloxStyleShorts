"""ElevenLabs TTS + offline stub audio pipeline and manifest builder.

Generates per-shot 44.1 kHz mono 16-bit PCM WAVs, word timestamps, 20 Hz
normalized RMS mouth envelopes, and resolved SFX events in
`outputs/audio/manifest.json`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

# Support both package import (`from src.tts import ...`) and direct script run.
try:
    from .sfx import SAMPLE_RATE, ensure_sfx
except ImportError:
    _SRC_DIR = Path(__file__).resolve().parent
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from sfx import SAMPLE_RATE, ensure_sfx  # type: ignore[no-redef]

ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"
DEFAULT_TTS_MODEL = "eleven_multilingual_v2"
ENVELOPE_HZ = 20

# Distinct subtle pitch bases per speaker so offline stub tracks remain distinguishable.
_SPEAKER_STUB_PITCH: dict[str, float] = {
    "narrator": 195.0,
    "leo": 230.0,
    "max": 270.0,
    "kevin": 325.0,
}

_DEFAULT_VOICE_SETTINGS: dict[str, Any] = {
    "stability": 0.45,
    "similarity_boost": 0.78,
    "style": 0.35,
    "use_speaker_boost": True,
}


def _cache_key(text: str, voice_id: str, model_id: str) -> str:
    # Never include API keys in cache keys or filenames.
    payload = f"{text}\n{voice_id}\n{model_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_voice_id(story: dict[str, Any], speaker: str) -> str:
    if speaker == "narrator":
        narrator = story.get("narrator") or {}
        vid = str(narrator.get("voice_id") or "").strip()
        if vid:
            return vid
    chars = story.get("characters") or {}
    if speaker in chars:
        vid = str(chars[speaker].get("voice_id") or "").strip()
        if vid:
            return vid
    narrator = story.get("narrator") or {}
    fallback = str(narrator.get("voice_id") or "21m00Tcm4TlvDq8ikWAM").strip()
    return fallback


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    accept: str,
    timeout: int = 60,
) -> bytes:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": accept,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            body = ""
        # Never leak request headers or API keys in error messages.
        raise RuntimeError(f"ElevenLabs HTTP {exc.code} for {url}: {body}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"ElevenLabs network error for {url}: {exc.reason}") from None


def _fetch_elevenlabs_tts(
    text: str,
    voice_id: str,
    model_id: str,
    api_key: str,
    cache_dir: Path,
) -> tuple[Path, dict[str, Any] | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(text, voice_id, model_id)
    mp3_path = cache_dir / f"{key}.mp3"
    align_path = cache_dir / f"{key}.alignment.json"

    if mp3_path.is_file() and mp3_path.stat().st_size > 0 and align_path.is_file():
        cached_align = json.loads(align_path.read_text(encoding="utf-8"))
        return mp3_path, cached_align

    body = {
        "text": text,
        "model_id": model_id,
        "voice_settings": dict(_DEFAULT_VOICE_SETTINGS),
    }

    audio_bytes: bytes | None = None
    alignment: dict[str, Any] | None = None

    ts_url = f"{ELEVENLABS_BASE_URL}/{voice_id}/with-timestamps"
    try:
        raw = _http_post_json(ts_url, body, api_key, accept="application/json")
        parsed = json.loads(raw.decode("utf-8"))
        audio_b64 = parsed.get("audio_base64")
        if audio_b64:
            audio_bytes = base64.b64decode(audio_b64)
            alignment = parsed.get("alignment") or parsed.get("normalized_alignment")
    except Exception as exc:
        print(
            f"[tts] /with-timestamps unavailable ({exc}); falling back to plain TTS endpoint.",
            file=sys.stderr,
        )

    if audio_bytes is None:
        plain_url = f"{ELEVENLABS_BASE_URL}/{voice_id}"
        audio_bytes = _http_post_json(plain_url, body, api_key, accept="audio/mpeg")
        alignment = None

    mp3_path.write_bytes(audio_bytes)
    align_path.write_text(json.dumps(alignment, ensure_ascii=False), encoding="utf-8")
    return mp3_path, alignment


def _convert_mp3_to_wav(mp3_path: Path, wav_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to convert ElevenLabs MP3 output to 44.1 kHz WAV, "
            "but was not found on PATH. Install ffmpeg or run with --offline."
        )
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-sample_fmt",
        "s16",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip()[:400]
        raise RuntimeError(f"ffmpeg failed converting {mp3_path.name} to WAV: {err}")


def _pad_wav_if_shorter(wav_path: Path, target_duration_sec: float) -> float:
    """Pad trailing silence if WAV is shorter than shot target duration."""
    with wave.open(str(wav_path), "rb") as wf:
        params = wf.getparams()
        raw = wf.readframes(wf.getnframes())
    actual_frames = len(raw) // (params.nchannels * params.sampwidth)
    target_frames = max(actual_frames, int(round(target_duration_sec * params.framerate)))
    if target_frames > actual_frames:
        pad_bytes = b"\x00" * ((target_frames - actual_frames) * params.nchannels * params.sampwidth)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setparams(params)
            wf.writeframes(raw + pad_bytes)
    return target_frames / float(params.framerate)


def _read_wav_mono_floats(wav_path: Path) -> tuple[list[float], int]:
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if nframes == 0:
        return [], rate
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")
    vals = struct.unpack(f"<{nframes * channels}h", raw)
    if channels == 1:
        return [v / 32768.0 for v in vals], rate
    mono = [
        sum(vals[i * channels : (i + 1) * channels]) / (channels * 32768.0)
        for i in range(nframes)
    ]
    return mono, rate


def _write_wav_mono16(wav_path: Path, samples: list[float]) -> float:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = struct.pack(
        f"<{len(samples)}h",
        *(int(round(max(-1.0, min(1.0, s)) * 32767.0)) for s in samples),
    )
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return len(samples) / float(SAMPLE_RATE)


def _word_weight(word: str) -> float:
    alpha = re.sub(r"[^A-Za-z0-9]", "", word)
    vowels = len(re.findall(r"[aeiouyAEIOUY]+", alpha))
    base = max(1.0, 0.55 * len(alpha) + 0.9 * max(1, vowels))
    # Slight pause weight on punctuation for natural cadence.
    if word.endswith((".", "!", "?")):
        base += 1.4
    elif word.endswith((",", ";", ":", "—", "-")):
        base += 0.7
    return base


def estimate_word_timestamps(
    line: str,
    duration_sec: float,
    lead_in_sec: float = 0.04,
    tail_pad_sec: float = 0.06,
) -> list[dict[str, Any]]:
    """Smart proportional word timestamps inside `[0, duration_sec]`."""
    tokens = line.split()
    if not tokens or duration_sec <= 0.0:
        return []
    start = min(lead_in_sec, duration_sec * 0.1)
    end = max(start + 0.05, duration_sec - min(tail_pad_sec, duration_sec * 0.12))
    if end > duration_sec:
        end = duration_sec
    span = max(0.01, end - start)

    weights = [_word_weight(w) for w in tokens]
    total_w = sum(weights)
    cursor = start
    out: list[dict[str, Any]] = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        slot = span * (w / total_w)
        # Leave tiny breath gap between words (except trailing token).
        speak_end = cursor + slot * (0.90 if idx < len(tokens) - 1 else 1.0)
        w_start = round(max(0.0, min(duration_sec, cursor)), 4)
        w_end = round(max(w_start, min(duration_sec, speak_end)), 4)
        out.append({"word": tok, "start_sec": w_start, "end_sec": w_end})
        cursor += slot
    return out


def extract_word_timestamps(
    line: str,
    alignment: dict[str, Any] | None,
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Extract word timestamps from ElevenLabs character alignment or fallback."""
    if not line.strip():
        return []
    if alignment and isinstance(alignment, dict):
        chars = alignment.get("characters") or []
        starts = alignment.get("character_start_times_seconds") or []
        ends = alignment.get("character_end_times_seconds") or []
        n = min(len(chars), len(starts), len(ends))
        if n > 0:
            words: list[dict[str, Any]] = []
            buf: list[str] = []
            w_start: float | None = None
            w_end: float = 0.0
            for i in range(n):
                ch = str(chars[i])
                st = float(starts[i])
                en = float(ends[i])
                if ch.isspace():
                    if buf and w_start is not None:
                        s_clamped = round(max(0.0, min(duration_sec, w_start)), 4)
                        e_clamped = round(max(s_clamped, min(duration_sec, w_end)), 4)
                        words.append(
                            {
                                "word": "".join(buf),
                                "start_sec": s_clamped,
                                "end_sec": e_clamped,
                            }
                        )
                        buf = []
                        w_start = None
                else:
                    if w_start is None:
                        w_start = st
                    buf.append(ch)
                    w_end = max(en, w_start)
            if buf and w_start is not None:
                s_clamped = round(max(0.0, min(duration_sec, w_start)), 4)
                e_clamped = round(max(s_clamped, min(duration_sec, w_end)), 4)
                words.append(
                    {
                        "word": "".join(buf),
                        "start_sec": s_clamped,
                        "end_sec": e_clamped,
                    }
                )
            if words:
                return words
    return estimate_word_timestamps(line, duration_sec)


def _synthesize_offline_stub_wav(
    wav_path: Path,
    duration_sec: float,
    words: list[dict[str, Any]],
    speaker: str,
) -> float:
    """Generate a clean timed subtle-blip stub WAV matching ``duration_sec``.

    Soft word-cadence tone pips produce realistic 20 Hz RMS mouth envelopes
    so lip-flap animation and audio mixing can be verified cleanly offline.
    """
    n = max(1, int(round(duration_sec * SAMPLE_RATE)))
    samples = [0.0] * n
    base_hz = _SPEAKER_STUB_PITCH.get(speaker, 240.0)

    for idx, w in enumerate(words):
        st = max(0.0, float(w["start_sec"]))
        en = min(duration_sec, float(w["end_sec"]))
        if en <= st:
            continue
        i0 = int(st * SAMPLE_RATE)
        i1 = min(n, int(en * SAMPLE_RATE))
        span = i1 - i0
        if span <= 8:
            continue
        # Gentle syllable-like contour across each word so the envelope breathes.
        token = str(w.get("word", ""))
        syllables = max(1, min(4, len(re.findall(r"[aeiouyAEIOUY]+", token))))
        pitch = base_hz * (1.0 + 0.08 * ((idx % 3) - 1))
        if token.endswith("?"):
            pitch *= 1.12
        elif token.endswith("!"):
            pitch *= 1.07
        phase = 0.0
        for j in range(span):
            p = j / float(span)
            t = j / float(SAMPLE_RATE)
            attack = min(1.0, t / 0.012)
            release = min(1.0, (span - j) / max(1.0, 0.018 * SAMPLE_RATE))
            syll_mod = 0.45 + 0.55 * abs(math.sin(math.pi * syllables * p))
            amp = 0.075 * attack * release * syll_mod
            f = pitch * (1.0 + 0.05 * math.sin(2.0 * math.pi * 2.0 * p))
            phase += 2.0 * math.pi * f / SAMPLE_RATE
            samples[i0 + j] += amp * (
                0.78 * math.sin(phase) + 0.22 * math.sin(2.0 * phase)
            )
    return _write_wav_mono16(wav_path, samples)


def compute_mouth_envelope(
    wav_path: Path,
    duration_sec: float,
    hz: int = ENVELOPE_HZ,
) -> list[float]:
    """Compute normalized ``hz`` RMS envelope (0.0..1.0 floats) from a WAV."""
    samples, rate = _read_wav_mono_floats(wav_path)
    num_steps = max(1, int(math.ceil(duration_sec * hz)))
    if not samples or rate <= 0:
        return [0.0] * num_steps

    win = max(1, int(round(rate / float(hz))))
    rms_values: list[float] = []
    for i in range(num_steps):
        s0 = i * win
        s1 = min(len(samples), s0 + win)
        if s0 >= len(samples) or s1 <= s0:
            rms_values.append(0.0)
            continue
        seg = samples[s0:s1]
        mean_sq = sum(x * x for x in seg) / len(seg)
        rms_values.append(math.sqrt(mean_sq))

    peak = max(rms_values, default=0.0)
    if peak < 1e-4:
        return [0.0] * num_steps
    return [round(min(1.0, max(0.0, v / peak)), 4) for v in rms_values]


def _collect_required_sfx_names(story: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for shot in story.get("shots") or []:
        for ev in shot.get("sfx") or []:
            name = str(ev.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    ending = story.get("ending_effect") or {}
    for ev in ending.get("sfx") or []:
        name = str(ev.get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def build_audio_manifest(
    story_path: Path | str,
    out_dir: Path | str,
    fps: int = 30,
    offline: bool = False,
) -> Path:
    """Build per-shot audio WAVs, SFX WAVs, and `manifest.json`.

    Contract notes:
    - `shots[*].words[*].start_sec` and `end_sec` are **shot-relative** (0..duration_sec).
    - `sfx_events[*].time_sec` is **global** (relative to start of the whole short).
    - `mouth_envelope` is sampled at 20 Hz (normalized 0.0..1.0 floats).
    """
    story_file = Path(story_path).resolve()
    audio_dir = Path(out_dir).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = audio_dir / "cache"
    sfx_dir = audio_dir.parent / "sfx"

    story = json.loads(story_file.read_text(encoding="utf-8"))
    shots = story.get("shots") or []
    if not shots:
        raise ValueError(f"No shots found in {story_file}")

    model_id = str(
        story.get("tts_model")
        or os.environ.get("ELEVENLABS_MODEL")
        or DEFAULT_TTS_MODEL
    ).strip()

    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    use_offline = bool(offline)
    if not use_offline and not api_key:
        print(
            "[tts] ELEVENLABS_API_KEY not set; using offline stub audio mode.",
            file=sys.stderr,
        )
        use_offline = True

    mode = "offline" if use_offline else "elevenlabs"

    # Synthesize/ensure SFX referenced by story.json.
    sfx_names = _collect_required_sfx_names(story)
    sfx_paths = ensure_sfx(sfx_dir, names=sfx_names) if sfx_names else {}

    manifest_shots: list[dict[str, Any]] = []
    shot_start_map: dict[str, float] = {}
    sfx_events: list[dict[str, Any]] = []
    cursor_sec = 0.0

    for idx, shot in enumerate(shots):
        shot_id = str(shot.get("id") or f"shot_{idx + 1:02d}")
        speaker = str(shot.get("speaker") or "narrator")
        line = str(shot.get("line") or "").strip()
        target_dur = max(0.25, float(shot.get("duration_sec", 1.5)))
        wav_path = audio_dir / f"{shot_id}.wav"

        if not line:
            actual_dur = _synthesize_offline_stub_wav(wav_path, target_dur, [], speaker)
            words: list[dict[str, Any]] = []
        elif use_offline:
            words = estimate_word_timestamps(line, target_dur)
            actual_dur = _synthesize_offline_stub_wav(wav_path, target_dur, words, speaker)
        else:
            voice_id = _resolve_voice_id(story, speaker)
            mp3_path, alignment = _fetch_elevenlabs_tts(
                text=line,
                voice_id=voice_id,
                model_id=model_id,
                api_key=api_key,
                cache_dir=cache_dir,
            )
            _convert_mp3_to_wav(mp3_path, wav_path)
            with wave.open(str(wav_path), "rb") as wf:
                raw_dur = wf.getnframes() / float(wf.getframerate())
            # Keep scripted comedic beat pauses, or expand slightly if voiceover runs longer.
            desired_dur = max(target_dur, raw_dur + 0.06)
            actual_dur = _pad_wav_if_shorter(wav_path, desired_dur)
            words = extract_word_timestamps(line, alignment, actual_dur)

        mouth_env = compute_mouth_envelope(wav_path, actual_dur, hz=ENVELOPE_HZ)

        start_sec = round(cursor_sec, 4)
        dur_rounded = round(actual_dur, 4)
        end_sec = round(start_sec + dur_rounded, 4)
        shot_start_map[shot_id] = start_sec

        manifest_shots.append(
            {
                "id": shot_id,
                "speaker": speaker,
                "line": line,
                "audio_path": str(wav_path.resolve()),
                "duration_sec": dur_rounded,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "words": words,
                "mouth_envelope": mouth_env,
            }
        )

        for ev in shot.get("sfx") or []:
            name = str(ev.get("name") or "").strip()
            if name not in sfx_paths:
                continue
            offset = float(ev.get("time_offset", 0.0))
            sfx_events.append(
                {
                    "name": name,
                    "wav_path": str(sfx_paths[name]),
                    "time_sec": round(max(0.0, start_sec + offset), 4),
                    "volume": float(ev.get("volume", 1.0)),
                }
            )

        cursor_sec = end_sec

    ending = story.get("ending_effect") or {}
    if ending.get("sfx"):
        ending_shot_id = str(ending.get("shot_id") or manifest_shots[-1]["id"])
        ending_start = shot_start_map.get(ending_shot_id, manifest_shots[-1]["start_sec"])
        for ev in ending.get("sfx") or []:
            name = str(ev.get("name") or "").strip()
            if name not in sfx_paths:
                continue
            offset = float(ev.get("time_offset", 0.0))
            sfx_events.append(
                {
                    "name": name,
                    "wav_path": str(sfx_paths[name]),
                    "time_sec": round(max(0.0, ending_start + offset), 4),
                    "volume": float(ev.get("volume", 1.0)),
                }
            )

    sfx_events.sort(key=lambda e: (e["time_sec"], e["name"]))

    manifest: dict[str, Any] = {
        "fps": int(fps),
        "mode": mode,
        "total_duration_sec": round(cursor_sec, 4),
        "shots": manifest_shots,
        "sfx_events": sfx_events,
    }

    manifest_path = audio_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path.resolve()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build TTS dialogue audio, SFX events, and outputs/audio/manifest.json."
    )
    parser.add_argument(
        "--story",
        type=Path,
        default=Path("story.json"),
        help="Path to story.json (default: story.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/audio"),
        help="Output directory for WAVs and manifest.json (default: outputs/audio)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target video frame rate recorded in manifest.json (default: 30)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use clean timed stub WAVs instead of calling ElevenLabs API.",
    )
    args = parser.parse_args()

    manifest_path = build_audio_manifest(
        story_path=args.story,
        out_dir=args.out_dir,
        fps=args.fps,
        offline=args.offline,
    )
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(
        f"[tts] Built {manifest_path} | mode={data['mode']} | fps={data['fps']} | "
        f"shots={len(data['shots'])} | sfx_events={len(data['sfx_events'])} | "
        f"total_duration_sec={data['total_duration_sec']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
