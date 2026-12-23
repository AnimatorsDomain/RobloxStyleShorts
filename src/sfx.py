"""Procedural 44.1 kHz mono 16-bit PCM sound-effect synthesizer (pure stdlib).

Generates crisp cartoon/meme comedy SFX WAVs into `outputs/sfx/` via
`ensure_sfx(sfx_dir, names=...) -> dict[str, Path]`.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import wave
from pathlib import Path
from typing import Callable, Iterable

SAMPLE_RATE = 44100

DEFAULT_SFX: tuple[str, ...] = (
    "vine_boom",
    "pop",
    "whoosh",
    "boing",
    "record_scratch",
    "button_click",
    "alarm_buzz",
    "ding",
    "cash_chime",
    "bass_drop",
)

SFX_NAMES = DEFAULT_SFX


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _apply_fades(
    samples: list[float],
    fade_in_ms: float = 2.0,
    fade_out_ms: float = 8.0,
) -> list[float]:
    n = len(samples)
    if n == 0:
        return samples
    fi = min(n, max(1, int(SAMPLE_RATE * fade_in_ms / 1000.0)))
    fo = min(n, max(1, int(SAMPLE_RATE * fade_out_ms / 1000.0)))
    for i in range(fi):
        samples[i] *= i / fi
    for i in range(fo):
        samples[n - 1 - i] *= i / fo
    return samples


def _normalize(samples: list[float], peak: float = 0.92) -> list[float]:
    if not samples:
        return samples
    max_abs = max(abs(s) for s in samples)
    if max_abs < 1e-9:
        return samples
    gain = peak / max_abs
    return [_clamp(s * gain, -0.99, 0.99) for s in samples]


def _write_wav_mono16(path: Path, samples: list[float]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = struct.pack(
        f"<{len(samples)}h",
        *(int(round(_clamp(s, -1.0, 1.0) * 32767.0)) for s in samples),
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return path


def _synth_vine_boom() -> list[float]:
    duration = 1.15
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(101)
    out: list[float] = []
    phase = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        # Punchy drop from 125 Hz down to 36 Hz sub-bass.
        freq = 36.0 + 89.0 * math.exp(-t * 16.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        sub = math.sin(phase)
        harm2 = 0.45 * math.sin(2.0 * phase + 0.15)
        harm3 = 0.18 * math.sin(3.0 * phase)
        env = min(1.0, t / 0.004) * math.exp(-t * 2.85)
        # Brief low-end thump noise transient so it reads on small phone speakers.
        n_raw = rng.uniform(-1.0, 1.0)
        lp = 0.85 * lp + 0.15 * n_raw
        transient = lp * math.exp(-t * 55.0) * 0.55
        sig = math.tanh((sub + harm2 + harm3) * 1.85 * env + transient)
        out.append(sig * (1.0 - 0.1 * (t / duration)))
    return _normalize(_apply_fades(out, 1.5, 25.0), 0.94)


def _synth_pop() -> list[float]:
    duration = 0.12
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(202)
    out: list[float] = []
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        p = t / duration
        freq = 185.0 + 740.0 * (p ** 0.72)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = min(1.0, t / 0.0025) * math.exp(-t * 42.0)
        click = rng.uniform(-1.0, 1.0) * math.exp(-t * 260.0) * 0.35
        sig = (math.sin(phase) + 0.25 * math.sin(2.0 * phase)) * env + click
        out.append(sig)
    return _normalize(_apply_fades(out, 1.0, 8.0), 0.88)


def _synth_whoosh() -> list[float]:
    duration = 0.34
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(303)
    out: list[float] = []
    lp1 = 0.0
    lp2 = 0.0
    hp_prev_in = 0.0
    hp_prev_out = 0.0
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        p = t / duration
        # Smooth bell envelope skewed slightly early for a snappy cut.
        env = (math.sin(math.pi * (p ** 0.72))) ** 1.45
        raw = rng.uniform(-1.0, 1.0)
        # Sweep low-pass cutoff up then down.
        alpha = 0.04 + 0.42 * math.sin(math.pi * p)
        lp1 += alpha * (raw - lp1)
        lp2 += alpha * (lp1 - lp2)
        # Gentle high-pass to clear muddy sub rumble.
        hp = 0.94 * (hp_prev_out + lp2 - hp_prev_in)
        hp_prev_in = lp2
        hp_prev_out = hp
        # Subtle airy tonal whistle.
        w_freq = 220.0 + 620.0 * math.sin(math.pi * p)
        phase += 2.0 * math.pi * w_freq / SAMPLE_RATE
        air = 0.08 * math.sin(phase) * env
        out.append(hp * env * 2.2 + air)
    return _normalize(_apply_fades(out, 3.0, 12.0), 0.86)


def _synth_boing() -> list[float]:
    duration = 0.56
    n = int(SAMPLE_RATE * duration)
    out: list[float] = []
    phase = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        p = t / duration
        base = 175.0 + 185.0 * (1.0 - math.exp(-t * 9.0))
        wobble = (125.0 * math.exp(-t * 3.8)) * math.sin(2.0 * math.pi * 14.0 * t)
        freq = max(90.0, base + wobble)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = min(1.0, t / 0.004) * math.exp(-t * 4.4) * (1.0 - 0.12 * p)
        sig = 0.78 * math.sin(phase) + 0.24 * math.sin(2.0 * phase) + 0.10 * math.sin(3.0 * phase)
        out.append(sig * env)
    return _normalize(_apply_fades(out, 1.5, 18.0), 0.88)


def _synth_record_scratch() -> list[float]:
    duration = 0.44
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(505)
    out: list[float] = []
    phase = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        p = t / duration
        # Rapid back-and-forth stylus scrub curve ending in abrupt stop.
        if p < 0.28:
            vel = 1.0 - (p / 0.28) * 1.9
        elif p < 0.58:
            vel = -0.9 + ((p - 0.28) / 0.30) * 2.35
        else:
            vel = 1.45 * math.exp(-(p - 0.58) * 7.5)
        freq = 160.0 + abs(vel) * 1150.0 + 260.0 * math.sin(2.0 * math.pi * 23.0 * t)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        # Band-limited gritty sawtooth approximation.
        saw = (
            0.60 * math.sin(phase)
            + 0.30 * math.sin(2.0 * phase)
            + 0.18 * math.sin(3.0 * phase)
            + 0.10 * math.sin(4.0 * phase)
        )
        crackle = rng.uniform(-1.0, 1.0)
        lp = 0.45 * lp + 0.55 * crackle
        env = min(1.0, t / 0.005)
        if p > 0.78:
            env *= max(0.0, 1.0 - (p - 0.78) / 0.22) ** 1.7
        speed_gain = 0.42 + 0.58 * min(1.0, abs(vel))
        sig = math.tanh((saw * 0.9 + lp * 0.48) * 1.4) * env * speed_gain
        out.append(sig)
    return _normalize(_apply_fades(out, 1.5, 10.0), 0.90)


def _synth_button_click() -> list[float]:
    duration = 0.17
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(606)
    out: list[float] = []
    phase = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        freq = 95.0 + 185.0 * math.exp(-t * 36.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        body = math.sin(phase) * math.exp(-t * 28.0) * 0.75
        raw = rng.uniform(-1.0, 1.0)
        lp = 0.25 * lp + 0.75 * raw
        # Primary press snap + secondary bottom-out mechanical clack at 48ms.
        snap1 = lp * math.exp(-t * 220.0) * 0.95
        t2 = t - 0.048
        if t2 >= 0.0:
            snap2 = (
                lp * math.exp(-t2 * 190.0) * 0.75
                + math.sin(2.0 * math.pi * 620.0 * t2) * math.exp(-t2 * 120.0) * 0.35
            )
        else:
            snap2 = 0.0
        out.append(math.tanh((body + snap1 + snap2) * 1.35))
    return _normalize(_apply_fades(out, 1.0, 8.0), 0.90)


def _synth_alarm_buzz() -> list[float]:
    duration = 0.96
    n = int(SAMPLE_RATE * duration)
    out: list[float] = []
    phase1 = 0.0
    phase2 = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        # Two crisp vault security buzzer pulses.
        pulse_pos = (t % 0.48) / 0.48
        if pulse_pos < 0.74:
            gate = min(1.0, pulse_pos / 0.04) * min(1.0, (0.74 - pulse_pos) / 0.08)
        else:
            gate = 0.0
        f1 = 440.0 + 36.0 * (1.0 if pulse_pos < 0.37 else -0.3)
        f2 = 554.37 * 1.04  # Tense vault dissonance without ear-piercing harshness.
        phase1 += 2.0 * math.pi * f1 / SAMPLE_RATE
        phase2 += 2.0 * math.pi * f2 / SAMPLE_RATE
        raw = 0.0
        for h in (1, 2, 3, 4):
            w = 1.0 / h
            raw += w * (math.sin(h * phase1) + 0.8 * math.sin(h * phase2))
        lp = 0.58 * lp + 0.42 * math.tanh(raw * 0.7)
        out.append(lp * gate)
    return _normalize(_apply_fades(out, 2.0, 18.0), 0.84)


def _synth_ding() -> list[float]:
    duration = 0.78
    n = int(SAMPLE_RATE * duration)
    out: list[float] = []
    f0 = 1318.51  # E6
    partials = (
        (1.0, 1.0, 4.2),
        (2.0, 0.42, 6.8),
        (2.76, 0.24, 9.5),
        (4.07, 0.14, 14.0),
    )
    for i in range(n):
        t = i / SAMPLE_RATE
        env_in = min(1.0, t / 0.002)
        sig = sum(
            amp * math.sin(2.0 * math.pi * f0 * mult * t) * math.exp(-t * decay)
            for mult, amp, decay in partials
        )
        out.append(sig * env_in)
    return _normalize(_apply_fades(out, 1.0, 20.0), 0.85)


def _synth_cash_chime() -> list[float]:
    duration = 0.88
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(909)
    out = [0.0] * n
    # Sparkling ascending jackpot arpeggio: C6, E6, G6, C7.
    notes = (
        (0.00, 1046.50, 0.85),
        (0.07, 1318.51, 0.80),
        (0.14, 1567.98, 0.85),
        (0.22, 2093.00, 1.00),
    )
    for start_t, freq, amp in notes:
        start_i = int(start_t * SAMPLE_RATE)
        for i in range(start_i, n):
            dt = (i - start_i) / SAMPLE_RATE
            env = min(1.0, dt / 0.0025) * math.exp(-dt * 5.2)
            out[i] += amp * env * (
                math.sin(2.0 * math.pi * freq * dt)
                + 0.30 * math.sin(2.0 * math.pi * freq * 2.0 * dt) * math.exp(-dt * 9.0)
                + 0.15 * math.sin(2.0 * math.pi * freq * 3.0 * dt) * math.exp(-dt * 12.0)
            )
    # Subtle metallic register shimmer burst right at the start.
    prev = 0.0
    for i in range(min(n, int(0.16 * SAMPLE_RATE))):
        t = i / SAMPLE_RATE
        w = rng.uniform(-1.0, 1.0)
        hp = w - prev
        prev = w
        out[i] += hp * math.exp(-t * 32.0) * 0.16
    return _normalize(_apply_fades(out, 1.0, 22.0), 0.86)


def _synth_bass_drop() -> list[float]:
    duration = 1.35
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(1010)
    out: list[float] = []
    phase = 0.0
    lp = 0.0
    impact_t = 0.14
    for i in range(n):
        t = i / SAMPLE_RATE
        raw = rng.uniform(-1.0, 1.0)
        lp = 0.82 * lp + 0.18 * raw
        if t < impact_t:
            p = t / impact_t
            # Short tension micro-riser leading into the drop.
            freq = 65.0 + 185.0 * (p ** 2.2)
            phase += 2.0 * math.pi * freq / SAMPLE_RATE
            env = (p ** 1.6) * 0.42
            sig = math.sin(phase) * env + lp * env * 0.55
        else:
            dt = t - impact_t
            freq = 30.0 + 115.0 * math.exp(-dt * 5.2)
            phase += 2.0 * math.pi * freq / SAMPLE_RATE
            env = min(1.0, dt / 0.005) * math.exp(-dt * 2.1)
            growl = (
                math.sin(phase)
                + 0.48 * math.sin(2.0 * phase)
                + 0.20 * math.sin(3.0 * phase)
            )
            hit_noise = lp * math.exp(-dt * 18.0) * 0.7
            sig = math.tanh(growl * 1.9 * env + hit_noise)
        out.append(sig)
    return _normalize(_apply_fades(out, 2.0, 35.0), 0.94)


_GENERATORS: dict[str, Callable[[], list[float]]] = {
    "vine_boom": _synth_vine_boom,
    "pop": _synth_pop,
    "whoosh": _synth_whoosh,
    "boing": _synth_boing,
    "record_scratch": _synth_record_scratch,
    "button_click": _synth_button_click,
    "alarm_buzz": _synth_alarm_buzz,
    "ding": _synth_ding,
    "cash_chime": _synth_cash_chime,
    "bass_drop": _synth_bass_drop,
}


def _is_valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == SAMPLE_RATE
                and wf.getnframes() > 0
            )
    except (wave.Error, OSError):
        return False


def ensure_sfx(
    sfx_dir: Path | str,
    names: Iterable[str] | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Ensure requested procedural SFX WAVs exist inside ``sfx_dir``.

    Returns a mapping of SFX name -> resolved WAV Path.
    """
    out_dir = Path(sfx_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requested = list(DEFAULT_SFX if names is None else dict.fromkeys(names))
    unknown = [name for name in requested if name not in _GENERATORS]
    if unknown:
        raise ValueError(
            f"Unknown SFX name(s): {', '.join(unknown)}. "
            f"Available: {', '.join(DEFAULT_SFX)}"
        )

    paths: dict[str, Path] = {}
    for name in requested:
        wav_path = out_dir / f"{name}.wav"
        if force or not _is_valid_wav(wav_path):
            samples = _GENERATORS[name]()
            _write_wav_mono16(wav_path, samples)
        paths[name] = wav_path.resolve()
    return paths


def _wav_summary(path: Path) -> str:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        ch = wf.getnchannels()
        bits = wf.getsampwidth() * 8
        dur = frames / rate if rate else 0.0
    return f"{ch}ch {rate}Hz {bits}-bit {dur:.3f}s ({path.stat().st_size} bytes)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate procedural comedy SFX WAVs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/sfx"),
        help="Output directory for WAV files (default: outputs/sfx)",
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="Optional subset of SFX names to generate.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate WAV files even if valid cached files exist.",
    )
    args = parser.parse_args()

    sfx_map = ensure_sfx(args.out_dir, names=args.names, force=args.force)
    print(f"[sfx] Ready: {len(sfx_map)} file(s) in {args.out_dir}")
    for name, wav_path in sfx_map.items():
        print(f"  - {name}: {_wav_summary(wav_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
