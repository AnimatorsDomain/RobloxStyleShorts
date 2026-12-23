"""Post-production compositor & MP4 exporter for Roblox-style YouTube Shorts.

Reads ``story.json``, ``outputs/audio/manifest.json``, and ``outputs/timeline.json``,
applies the grayscale shock-collage ending and bold word-by-word animated captions
to processed frames in ``outputs/composed_frames/`` (never mutating raw
``outputs/frames/``), mixes dialogue + SFX WAVs via ``ffmpeg``, and muxes a crisp
H.264 / AAC ``+faststart`` MP4 at the target frame rate (30 or 60 FPS).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

FRAME_RE = re.compile(r"^frame_(\d+)\.png$", re.IGNORECASE)
REC709_MATRIX = (0.2126, 0.7152, 0.0722, 0.0)


def _resolve_path(raw: str | Path, base_dirs: list[Path]) -> Path:
    """Resolve a possibly relative path against candidate base directories."""
    p = Path(raw)
    if p.is_absolute():
        return p
    for base in base_dirs:
        candidate = (base / p).resolve()
        if candidate.exists():
            return candidate
    return (base_dirs[0] / p).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _find_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _clamp_rgb(color: Any, fallback: tuple[int, int, int] = (255, 230, 50)) -> tuple[int, int, int]:
    if isinstance(color, (list, tuple)) and len(color) >= 3:
        try:
            return tuple(max(0, min(255, int(round(float(c))))) for c in color[:3])  # type: ignore[return-value]
        except (TypeError, ValueError):
            pass
    return fallback


def _speaker_highlight_color(story: dict[str, Any], speaker: str) -> tuple[int, int, int]:
    if speaker == "narrator":
        raw = (story.get("narrator") or {}).get("caption_color")
        rgb = _clamp_rgb(raw, (255, 230, 50))
        # Pure white won't pop against inactive white caption words.
        if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 235:
            return (255, 230, 50)
        return rgb
    chars = story.get("characters") or {}
    raw = (chars.get(speaker) or {}).get("caption_color")
    rgb = _clamp_rgb(raw, (255, 230, 50))
    if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 235:
        return (255, 230, 50)
    return rgb


def _build_vignette_mask(size: tuple[int, int], strength: float) -> Image.Image:
    """Build a smooth black RGBA radial vignette overlay cached per size & strength."""
    w, h = size
    sw, sh = 180, max(180, int(round(180 * h / max(1, w))))
    small = Image.new("L", (sw, sh), 0)
    px = small.load()
    cx, cy = (sw - 1) * 0.5, (sh - 1) * 0.46
    inv_rx = 1.0 / max(1.0, sw * 0.56)
    inv_ry = 1.0 / max(1.0, sh * 0.56)
    max_alpha = max(0.0, min(1.0, strength)) * 255.0

    for y in range(sh):
        dy = (y - cy) * inv_ry
        dy2 = dy * dy
        for x in range(sw):
            dx = (x - cx) * inv_rx
            r = math.sqrt(dx * dx + dy2)
            t = max(0.0, min(1.0, (r - 0.38) / 0.78))
            alpha = int(round(max_alpha * (t * t)))
            px[x, y] = alpha

    mask = small.resize((w, h), resample=Image.Resampling.BICUBIC)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    overlay.putalpha(mask)
    return overlay


def _apply_zoom_and_shake(
    img: Image.Image,
    zoom: float,
    dx: float,
    dy: float,
    focus: tuple[float, float] = (0.5, 0.44),
) -> Image.Image:
    """Crop-zoom around focus with translation jitter, ensuring zero border gaps."""
    w, h = img.size
    zoom = max(1.0, zoom)
    crop_w = w / zoom
    crop_h = h / zoom

    # Guarantee enough zoom slack for the requested shake offset.
    if abs(dx) > 0.01 or abs(dy) > 0.01:
        need_w = w - 2.0 * abs(dx)
        need_h = h - 2.0 * abs(dy)
        if crop_w > need_w or crop_h > need_h:
            safe_zoom = max(
                w / max(1.0, need_w),
                h / max(1.0, need_h),
            ) * 1.005
            zoom = max(zoom, safe_zoom)
            crop_w = w / zoom
            crop_h = h / zoom

    cx = w * focus[0] + dx
    cy = h * focus[1] + dy
    left = max(0.0, min(w - crop_w, cx - crop_w * 0.5))
    top = max(0.0, min(h - crop_h, cy - crop_h * 0.5))
    cropped = img.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((w, h), resample=Image.Resampling.BICUBIC)


def _elastic_pop_scale(u: float) -> float:
    """Damped elastic pop-in curve from ~0.15 -> overshoot ~1.14 -> 1.0."""
    if u <= 0.0:
        return 0.08
    if u >= 1.0:
        return 1.0
    val = 1.0 + math.exp(-5.5 * u) * (-0.85 * math.cos(9.5 * u) + 0.15 * math.sin(9.5 * u))
    return max(0.08, val)


def _trim_transparent(img: Image.Image, pad_ratio: float = 0.08) -> Image.Image:
    """Trim excess transparent margin around a reaction cutout while keeping light padding."""
    bbox = img.getbbox()
    if bbox is None:
        return img
    x0, y0, x1, y1 = bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad = int(round(max(bw, bh) * pad_ratio))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(img.width, x1 + pad)
    y1 = min(img.height, y1 + pad)
    return img.crop((x0, y0, x1, y1))


def _make_polaroid_card(
    cutout_path: Path,
    label: str,
    target_width: int,
    tilt_deg: float,
) -> Image.Image:
    """Render a tilted white-bordered polaroid card with drop shadow around a reaction cutout."""
    raw = Image.open(cutout_path).convert("RGBA")
    trimmed = _trim_transparent(raw, pad_ratio=0.06)

    border = max(8, int(round(target_width * 0.055)))
    chin = max(24, int(round(target_width * 0.165)))
    photo_size = max(32, target_width - 2 * border)

    # Subtle dark slate radial backdrop so white border pops cleanly over grayscale frame.
    card_w = photo_size + 2 * border
    card_h = photo_size + border + chin
    card = Image.new("RGBA", (card_w, card_h), (248, 248, 250, 255))

    backdrop = Image.new("RGBA", (photo_size, photo_size), (32, 36, 46, 255))
    b_grad = Image.new("L", (64, 64), 0)
    gpx = b_grad.load()
    for y in range(64):
        for x in range(64):
            dx = (x - 31.5) / 36.0
            dy = (y - 26.0) / 38.0
            r = min(1.0, math.sqrt(dx * dx + dy * dy))
            gpx[x, y] = int(round(92 * (1.0 - r * r)))
    glow = Image.new("RGBA", (64, 64), (110, 145, 190, 255))
    glow.putalpha(b_grad)
    glow = glow.resize((photo_size, photo_size), resample=Image.Resampling.BICUBIC)
    backdrop = Image.alpha_composite(backdrop, glow)

    # Fit reaction cutout neatly inside photo square (slightly anchored toward bottom edge).
    scale = min((photo_size * 0.94) / max(1, trimmed.width), (photo_size * 0.94) / max(1, trimmed.height))
    nw = max(1, int(round(trimmed.width * scale)))
    nh = max(1, int(round(trimmed.height * scale)))
    fit = trimmed.resize((nw, nh), resample=Image.Resampling.LANCZOS)
    px = (photo_size - nw) // 2
    py = max(0, photo_size - nh)
    backdrop.alpha_composite(fit, (px, py))

    # Crisp dark inner hairline around the photo window.
    card.paste(backdrop, (border, border))
    draw = ImageDraw.Draw(card)
    draw.rectangle(
        (border, border, border + photo_size - 1, border + photo_size - 1),
        outline=(185, 188, 196, 255),
        width=max(1, border // 5),
    )
    draw.rectangle(
        (0, 0, card_w - 1, card_h - 1),
        outline=(210, 212, 218, 255),
        width=max(1, border // 4),
    )

    if label:
        font = _find_bold_font(max(14, int(round(chin * 0.48))))
        text = label.upper()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = (card_w - tw) * 0.5 - bbox[0]
        ty = border + photo_size + (chin - th) * 0.5 - bbox[1]
        draw.text((tx, ty), text, font=font, fill=(28, 30, 36, 255))

    rotated = card.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)

    # Soft offset drop shadow behind the tilted polaroid.
    shadow_pad = max(18, int(round(target_width * 0.09)))
    shadow_off_x = max(5, int(round(target_width * 0.02)))
    shadow_off_y = max(8, int(round(target_width * 0.032)))
    canvas_w = rotated.width + shadow_pad * 2 + abs(shadow_off_x)
    canvas_h = rotated.height + shadow_pad * 2 + abs(shadow_off_y)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    alpha = rotated.getchannel("A")
    shadow = Image.new("RGBA", rotated.size, (0, 0, 0, 175))
    shadow.putalpha(alpha.point(lambda a: int(a * 0.72)))
    sx = shadow_pad + max(0, shadow_off_x)
    sy = shadow_pad + max(0, shadow_off_y)
    canvas.alpha_composite(shadow, (sx, sy))
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=max(6.0, target_width * 0.03)))

    cx = shadow_pad + max(0, -shadow_off_x)
    cy = shadow_pad + max(0, -shadow_off_y)
    canvas.alpha_composite(rotated, (cx, cy))
    return canvas


def _resolve_card_center(pos: Any, w: int, h: int, fallback: tuple[float, float]) -> tuple[float, float]:
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        try:
            x = float(pos[0])
            y = float(pos[1])
            if abs(x) <= 1.5 and abs(y) <= 1.5:
                return x * w, y * h
            return x, y
        except (TypeError, ValueError):
            pass
    return fallback[0] * w, fallback[1] * h


def _chunk_words(words: list[dict[str, Any]], max_words: int = 4) -> list[list[dict[str, Any]]]:
    """Group word entries into crisp 3-4 word Shorts caption chunks."""
    if not words:
        return []
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0
    for item in words:
        text = str(item.get("word", "")).strip()
        if not text:
            continue
        would_be_chars = cur_chars + len(text) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or (len(cur) >= 3 and would_be_chars > 20)):
            chunks.append(cur)
            cur = []
            cur_chars = 0
        cur.append({**item, "word": text})
        cur_chars += len(text) + (1 if len(cur) > 1 else 0)
        # Prefer natural phrase breaks after punctuation if chunk has >= 2 words.
        if len(cur) >= 2 and text[-1] in ".!?;:,":
            chunks.append(cur)
            cur = []
            cur_chars = 0
    if cur:
        chunks.append(cur)
    return chunks


def _normalize_words_to_absolute(
    manifest_shot: dict[str, Any] | None,
    shot_start_sec: float,
    shot_end_sec: float,
) -> list[dict[str, Any]]:
    """Normalize word timestamps to absolute video seconds (supports relative or absolute)."""
    if not manifest_shot:
        return []
    raw_words = manifest_shot.get("words") or []
    if not raw_words:
        return []

    parsed: list[dict[str, Any]] = []
    for w in raw_words:
        text = str(w.get("word", "")).strip()
        if not text:
            continue
        ws = float(w.get("start_sec", 0.0))
        we = float(w.get("end_sec", ws + 0.15))
        parsed.append({"word": text, "start_sec": ws, "end_sec": max(ws + 0.01, we)})

    if not parsed:
        return []

    shot_dur = max(0.05, shot_end_sec - shot_start_sec)
    first_s = parsed[0]["start_sec"]
    last_e = parsed[-1]["end_sec"]

    # Heuristic: if timestamps sit inside [0, shot_dur + 0.25] and shot starts well after 0.25s,
    # treat them as shot-relative and offset by shot_start_sec.
    if shot_start_sec > 0.25 and first_s < shot_start_sec - 0.15 and last_e <= shot_dur + 0.5:
        for w in parsed:
            w["start_sec"] += shot_start_sec
            w["end_sec"] += shot_start_sec
    return parsed


def _build_fallback_words(line: str, start_sec: float, end_sec: float) -> list[dict[str, Any]]:
    tokens = [tok for tok in line.split() if tok.strip()]
    if not tokens:
        return []
    dur = max(0.1, end_sec - start_sec)
    weights = [max(1, len(re.sub(r"[^A-Za-z0-9]", "", t))) for t in tokens]
    total = float(sum(weights))
    cursor = start_sec
    out: list[dict[str, Any]] = []
    for tok, weight in zip(tokens, weights):
        seg = dur * (weight / total)
        out.append({"word": tok, "start_sec": cursor, "end_sec": cursor + seg})
        cursor += seg
    return out


def _draw_caption(
    frame: Image.Image,
    chunk: list[dict[str, Any]],
    active_idx: int,
    highlight_rgb: tuple[int, int, int],
    center_y: int,
    word_elapsed_sec: float,
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    badge_text: str | None = None,
) -> Image.Image:
    """Draw bold outlined uppercase caption chunk with popped active word & drop shadow."""
    w, h = frame.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    base_size = max(24, int(round(w * 0.068)))
    # Quick pop boost during first 0.10s of a spoken word.
    pop_t = max(0.0, min(1.0, word_elapsed_sec / 0.10))
    active_scale = 1.24 - 0.08 * pop_t  # 1.24 -> 1.16

    max_line_w = int(round(w * 0.88))
    words_upper = [str(item["word"]).upper() for item in chunk]

    def get_font(sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        sz = max(14, sz)
        if sz not in font_cache:
            font_cache[sz] = _find_bold_font(sz)
        return font_cache[sz]

    def measure_row(scale_factor: float):
        b_sz = max(16, int(round(base_size * scale_factor)))
        a_sz = max(18, int(round(b_sz * active_scale)))
        b_font = get_font(b_sz)
        a_font = get_font(a_sz)
        gap = max(8, int(round(b_sz * 0.28)))
        items = []
        total_w = 0
        for idx, text in enumerate(words_upper):
            is_active = idx == active_idx
            font = a_font if is_active else b_font
            stroke = max(3, int(round((a_sz if is_active else b_sz) * 0.115)))
            bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            items.append((text, font, stroke, bbox, tw, th, is_active))
            total_w += tw + (gap if idx > 0 else 0)
        return b_sz, total_w, gap, items

    scale_factor = 1.0
    b_sz, total_w, gap, items = measure_row(scale_factor)
    if total_w > max_line_w and total_w > 0:
        scale_factor = max(0.56, max_line_w / float(total_w))
        b_sz, total_w, gap, items = measure_row(scale_factor)

    # Support clean two-line wrapping if a chunk is still wider than max_line_w.
    rows: list[list[Any]]
    if total_w > max_line_w and len(items) >= 2:
        split_at = len(items) // 2
        rows = [items[:split_at], items[split_at:]]
    else:
        rows = [items]

    row_heights = [max(it[5] for it in row) for row in rows]
    line_gap = max(10, int(round(b_sz * 0.22)))
    block_h = sum(row_heights) + line_gap * (len(rows) - 1)
    y_cursor = center_y - block_h // 2

    # Optional subtle narrator tag pill above the ending punchline caption.
    if badge_text:
        tag_font = get_font(max(14, int(round(b_sz * 0.42))))
        tb = draw.textbbox((0, 0), badge_text.upper(), font=tag_font)
        tag_w = tb[2] - tb[0]
        tag_h = tb[3] - tb[1]
        pad_x = max(12, int(round(b_sz * 0.22)))
        pad_y = max(6, int(round(b_sz * 0.10)))
        pill_w = tag_w + 2 * pad_x
        pill_h = tag_h + 2 * pad_y
        px0 = (w - pill_w) // 2
        py0 = max(16, y_cursor - pill_h - max(10, int(round(b_sz * 0.22))))
        draw.rounded_rectangle(
            (px0, py0, px0 + pill_w, py0 + pill_h),
            radius=pill_h // 2,
            fill=(0, 0, 0, 185),
            outline=(255, 255, 255, 190),
            width=max(2, int(round(w * 0.0025))),
        )
        draw.text(
            (px0 + pad_x - tb[0], py0 + pad_y - tb[1]),
            badge_text.upper(),
            font=tag_font,
            fill=(255, 230, 50, 255),
        )

    shadow_dx = max(3, int(round(b_sz * 0.06)))
    shadow_dy = max(5, int(round(b_sz * 0.085)))

    for row, row_h in zip(rows, row_heights):
        row_w = sum(it[4] for it in row) + gap * max(0, len(row) - 1)
        x_cursor = (w - row_w) // 2
        row_mid_y = y_cursor + row_h * 0.5
        for text, font, stroke, bbox, tw, th, is_active in row:
            tx = x_cursor - bbox[0]
            ty = row_mid_y - th * 0.5 - bbox[1]
            # Drop shadow drawn behind the outline for punchy separation.
            draw.text(
                (tx + shadow_dx, ty + shadow_dy),
                text,
                font=font,
                fill=(0, 0, 0, 195),
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 195),
            )
            fill_rgba = (*highlight_rgb, 255) if is_active else (255, 255, 255, 255)
            draw.text(
                (tx, ty),
                text,
                font=font,
                fill=fill_rgba,
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 255),
            )
            x_cursor += tw + gap
        y_cursor += row_h + line_gap

    return Image.alpha_composite(frame, overlay)


def _find_rendered_frames(frames_dir: Path) -> list[tuple[int, Path]]:
    frames: list[tuple[int, Path]] = []
    if not frames_dir.is_dir():
        return frames
    for entry in frames_dir.iterdir():
        if not entry.is_file():
            continue
        m = FRAME_RE.match(entry.name)
        if m:
            frames.append((int(m.group(1)), entry))
    frames.sort(key=lambda item: item[0])
    return frames


def _build_shot_lookup(
    story: dict[str, Any],
    manifest: dict[str, Any],
    timeline: dict[str, Any],
    fps: int,
) -> list[dict[str, Any]]:
    manifest_shots = manifest.get("shots") or []
    m_by_id = {str(s.get("id")): s for s in manifest_shots if s.get("id") is not None}
    story_shots = story.get("shots") or []
    s_by_id = {str(s.get("id")): s for s in story_shots if s.get("id") is not None}

    resolved: list[dict[str, Any]] = []
    t_shots = timeline.get("shots") or []
    for idx, t_shot in enumerate(t_shots):
        sid = str(t_shot.get("id", f"shot_{idx}"))
        m_shot = m_by_id.get(sid) or (manifest_shots[idx] if idx < len(manifest_shots) else None)
        s_shot = s_by_id.get(sid) or (story_shots[idx] if idx < len(story_shots) else {})

        start_frame = int(t_shot.get("start_frame", 1))
        end_frame = int(t_shot.get("end_frame", start_frame))
        start_sec = float(t_shot.get("start_sec", (start_frame - 1) / max(1, fps)))
        end_sec = float(t_shot.get("end_sec", end_frame / max(1, fps)))
        speaker = str(t_shot.get("speaker") or (m_shot or {}).get("speaker") or s_shot.get("speaker") or "")
        line = str(t_shot.get("line") if t_shot.get("line") is not None else ((m_shot or {}).get("line") or s_shot.get("line") or "")).strip()

        words = _normalize_words_to_absolute(m_shot, start_sec, end_sec)
        if not words and line:
            words = _build_fallback_words(line, start_sec, end_sec)
        chunks = _chunk_words(words)

        resolved.append(
            {
                "id": sid,
                "speaker": speaker,
                "line": line,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "words": words,
                "chunks": chunks,
                "highlight_rgb": _speaker_highlight_color(story, speaker),
            }
        )
    return resolved


def _mux_video_and_audio(
    composed_dir: Path,
    frame_indices: list[int],
    output_mp4: Path,
    fps: int,
    manifest: dict[str, Any],
    base_dirs: list[Path],
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"ffmpeg was not found on PATH. Composed frames were saved to {composed_dir}. "
            "Install ffmpeg (e.g. `sudo apt-get install -y ffmpeg`) and re-run compose."
        )

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    first_frame = frame_indices[0]
    last_frame = frame_indices[-1]
    is_contiguous = len(frame_indices) == (last_frame - first_frame + 1)
    video_dur = len(frame_indices) / float(fps)

    # Collect dialogue WAVs and SFX WAVs.
    audio_tracks: list[tuple[Path, float, float]] = []
    for shot in manifest.get("shots") or []:
        raw_path = shot.get("audio_path")
        if not raw_path:
            continue
        wav_path = _resolve_path(raw_path, base_dirs)
        if wav_path.is_file():
            audio_tracks.append((wav_path, max(0.0, float(shot.get("start_sec", 0.0))), 1.0))
        else:
            print(f"[compose] warning: missing dialogue WAV: {wav_path}")

    for ev in manifest.get("sfx_events") or []:
        raw_path = ev.get("wav_path")
        if not raw_path:
            continue
        wav_path = _resolve_path(raw_path, base_dirs)
        if wav_path.is_file():
            audio_tracks.append(
                (
                    wav_path,
                    max(0.0, float(ev.get("time_sec", 0.0))),
                    max(0.0, float(ev.get("volume", 1.0))),
                )
            )
        else:
            print(f"[compose] warning: missing SFX WAV: {wav_path}")

    cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    concat_file: Path | None = None

    if is_contiguous:
        cmd.extend(
            [
                "-framerate",
                str(fps),
                "-start_number",
                str(first_frame),
                "-i",
                str(composed_dir / "frame_%04d.png"),
            ]
        )
        trim_start_sec = (first_frame - 1) / float(fps)
    else:
        print(
            f"[compose] note: non-contiguous frames detected ({len(frame_indices)} frames spanning "
            f"{first_frame}..{last_frame}); muxing via concat demuxer."
        )
        concat_file = composed_dir / "_concat_frames.txt"
        frame_dur = 1.0 / float(fps)
        lines: list[str] = []
        for idx in frame_indices:
            fpath = (composed_dir / f"frame_{idx:04d}.png").resolve()
            escaped = str(fpath).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
            lines.append(f"duration {frame_dur:.8f}")
        last_fpath = (composed_dir / f"frame_{frame_indices[-1]:04d}.png").resolve()
        escaped_last = str(last_fpath).replace("'", "'\\''")
        lines.append(f"file '{escaped_last}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd.extend(["-f", "concat", "-safe", "0", "-i", str(concat_file)])
        trim_start_sec = 0.0

    filter_parts: list[str] = []
    if audio_tracks:
        for i, (wav_path, start_sec, volume) in enumerate(audio_tracks):
            cmd.extend(["-i", str(wav_path)])
            in_idx = i + 1
            delay_ms = max(0, int(round(start_sec * 1000.0)))
            chain = f"[{in_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo"
            if abs(volume - 1.0) > 1e-4:
                chain += f",volume={volume:.4f}"
            if delay_ms > 0:
                chain += f",adelay={delay_ms}|{delay_ms}"
            chain += f"[a{i}]"
            filter_parts.append(chain)

        mix_inputs = "".join(f"[a{i}]" for i in range(len(audio_tracks)))
        filter_parts.append(
            f"{mix_inputs}amix=inputs={len(audio_tracks)}:duration=longest:"
            "dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95:attack=5:release=50[amix]"
        )
        trim_end_sec = trim_start_sec + video_dur
        filter_parts.append(
            f"[amix]apad=whole_dur={trim_end_sec:.6f},"
            f"atrim=start={trim_start_sec:.6f}:end={trim_end_sec:.6f},"
            "asetpts=PTS-STARTPTS[aout]"
        )
    else:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=44100",
            ]
        )
        filter_parts.append(
            f"[1:a]atrim=0:{video_dur:.6f},asetpts=PTS-STARTPTS[aout]"
        )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4),
        ]
    )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg mux failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
    finally:
        if concat_file is not None and concat_file.exists():
            try:
                concat_file.unlink()
            except OSError:
                pass

    return output_mp4


def compose_short(
    repo_root: Path,
    story_path: Path,
    manifest_path: Path,
    timeline_path: Path,
    frames_dir: Path,
    output_mp4: Path,
    fps: int = 30,
    skip_captions: bool = False,
    skip_ending: bool = False,
) -> Path:
    """Compose rendered PNG frames with shock ending, animated captions, and mixed audio."""
    repo_root = Path(repo_root).resolve()
    story_path = Path(story_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    timeline_path = Path(timeline_path).resolve()
    frames_dir = Path(frames_dir).resolve()
    output_mp4 = Path(output_mp4).resolve()

    if not story_path.is_file():
        raise FileNotFoundError(f"story.json not found: {story_path}")
    if not timeline_path.is_file():
        raise FileNotFoundError(
            f"timeline.json not found: {timeline_path}. Run Blender render/preview first."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Audio manifest not found: {manifest_path}. Run `python3 pipeline.py --mode audio` first."
        )

    story = _load_json(story_path)
    manifest = _load_json(manifest_path)
    timeline = _load_json(timeline_path)

    rendered = _find_rendered_frames(frames_dir)
    if not rendered:
        raise FileNotFoundError(
            f"No rendered frame_XXXX.png files found in {frames_dir}."
        )

    tl_fps = int(round(float(timeline.get("fps", fps))))
    effective_fps = max(1, int(fps))
    if tl_fps != effective_fps:
        print(
            f"[compose] warning: timeline fps ({tl_fps}) differs from requested fps ({effective_fps}); "
            f"timing overlays and MP4 export at {effective_fps} fps."
        )

    composed_dir = repo_root / "outputs" / "composed_frames"
    composed_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale composed frames from previous runs so old frames never leak into mux.
    for old_file in composed_dir.iterdir():
        if old_file.is_file() and (FRAME_RE.match(old_file.name) or old_file.name == "_concat_frames.txt"):
            old_file.unlink()

    shots = _build_shot_lookup(story, manifest, timeline, effective_fps)
    ending_cfg = story.get("ending_effect") or {}
    ending_frames = timeline.get("ending_effect_frames") or {}
    has_ending = (
        not skip_ending
        and bool(ending_cfg)
        and isinstance(ending_frames, dict)
        and "start_frame" in ending_frames
        and "end_frame" in ending_frames
    )
    ending_start = int(ending_frames.get("start_frame", 0)) if has_ending else -1
    ending_end = int(ending_frames.get("end_frame", -1)) if has_ending else -1
    ending_total_sec = max(0.05, (ending_end - ending_start + 1) / float(effective_fps)) if has_ending else 1.0
    ending_contrast = float(ending_cfg.get("contrast", 1.38))
    ending_vignette = float(ending_cfg.get("vignette", 0.66))
    ending_shake_px = float(ending_cfg.get("shake_px", 14.0))
    # First 6 frames at 30 FPS (~0.20s), scaled smoothly for 60 FPS so real-time feel matches.
    shake_duration_frames = max(6, int(round(6 * effective_fps / 30.0)))

    reactions_dir = repo_root / "outputs" / "reactions"
    polaroid_cache: dict[int, tuple[Image.Image, float, float, float]] = {}
    vignette_cache: dict[tuple[int, int], Image.Image] = {}
    font_cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
    warned_missing_cards: set[str] = set()

    def get_polaroid(idx: int, card_cfg: dict[str, Any], frame_w: int, frame_h: int):
        if idx in polaroid_cache:
            return polaroid_cache[idx]
        cid = str(card_cfg.get("character", "")).strip()
        expr = str(card_cfg.get("expression", "shock")).strip()
        cutout_path = reactions_dir / f"{cid}_{expr}.png"
        if not cutout_path.is_file():
            key = f"{cid}_{expr}"
            if key not in warned_missing_cards:
                print(f"[compose] warning: reaction cutout missing: {cutout_path}")
                warned_missing_cards.add(key)
            return None
        scale_ratio = float(card_cfg.get("scale", 0.34))
        target_w = max(80, int(round(frame_w * max(0.12, min(0.75, scale_ratio)))))
        tilt = float(card_cfg.get("tilt_deg", 0.0))
        appear_sec = max(0.0, float(card_cfg.get("appear_offset_sec", 0.0)))
        cx, cy = _resolve_card_center(card_cfg.get("position"), frame_w, frame_h, (0.5, 0.72))
        card_img = _make_polaroid_card(cutout_path, cid, target_w, tilt)
        polaroid_cache[idx] = (card_img, cx, cy, appear_sec)
        return polaroid_cache[idx]

    cards_cfg = ending_cfg.get("reaction_cards") or []
    frame_indices: list[int] = []
    base_dirs = [repo_root, manifest_path.parent, story_path.parent]

    for frame_idx, src_path in rendered:
        img = Image.open(src_path).convert("RGBA")
        w, h = img.size
        in_ending = has_ending and ending_start <= frame_idx <= ending_end

        if in_ending:
            elapsed_frames = frame_idx - ending_start
            elapsed_sec = elapsed_frames / float(effective_fps)
            progress = max(0.0, min(1.0, elapsed_sec / ending_total_sec))

            # High-contrast Rec.709 grayscale conversion.
            gray = img.convert("RGB").convert("L", matrix=REC709_MATRIX)
            gray = ImageEnhance.Contrast(gray).enhance(ending_contrast)
            img = gray.convert("RGBA")

            # Slow push-in zoom + brief micro camera-shake hit on opening ending frames.
            zoom = 1.0 + 0.10 * (1.0 - (1.0 - progress) * (1.0 - progress))
            dx = 0.0
            dy = 0.0
            if elapsed_frames < shake_duration_frames and ending_shake_px > 0:
                decay = 1.0 - (elapsed_frames / float(shake_duration_frames))
                amp = ending_shake_px * (w / 1080.0) * decay
                dx = math.sin(elapsed_frames * 2.7 + 0.4) * amp
                dy = math.cos(elapsed_frames * 3.4 + 1.1) * amp * 0.78
            img = _apply_zoom_and_shake(img, zoom, dx, dy, focus=(0.5, 0.44))

            # Radial vignette.
            if (w, h) not in vignette_cache:
                vignette_cache[(w, h)] = _build_vignette_mask((w, h), ending_vignette)
            img = Image.alpha_composite(img, vignette_cache[(w, h)])

            # Pop in tilted white-bordered polaroid reaction cutouts with elastic bounce.
            for card_idx, card_cfg in enumerate(cards_cfg):
                entry = get_polaroid(card_idx, card_cfg, w, h)
                if entry is None:
                    continue
                card_img, cx, cy, appear_sec = entry
                if elapsed_sec < appear_sec:
                    continue
                pop_u = (elapsed_sec - appear_sec) / 0.22
                pop_scale = _elastic_pop_scale(pop_u)
                if abs(pop_scale - 1.0) > 0.01:
                    cw = max(1, int(round(card_img.width * pop_scale)))
                    ch = max(1, int(round(card_img.height * pop_scale)))
                    draw_card = card_img.resize((cw, ch), resample=Image.Resampling.BICUBIC)
                else:
                    draw_card = card_img
                paste_x = int(round(cx - draw_card.width * 0.5))
                paste_y = int(round(cy - draw_card.height * 0.5))
                img.alpha_composite(draw_card, (paste_x, paste_y))

        if not skip_captions:
            active_shot = None
            for shot in shots:
                if shot["start_frame"] <= frame_idx <= shot["end_frame"]:
                    active_shot = shot
                    break

            if active_shot is not None and active_shot["chunks"]:
                t_sec = (frame_idx - 0.5) / float(effective_fps)
                selected_chunk = None
                selected_active_idx = -1
                selected_word_elapsed = 0.0

                for chunk in active_shot["chunks"]:
                    c_start = chunk[0]["start_sec"]
                    c_end = chunk[-1]["end_sec"]
                    if c_start - 0.08 <= t_sec <= c_end + 0.18:
                        selected_chunk = chunk
                        best_idx = 0
                        for w_idx, w_item in enumerate(chunk):
                            if t_sec >= w_item["start_sec"] - 0.04:
                                best_idx = w_idx
                            if w_item["start_sec"] <= t_sec <= w_item["end_sec"]:
                                best_idx = w_idx
                                break
                        selected_active_idx = best_idx
                        selected_word_elapsed = max(0.0, t_sec - chunk[best_idx]["start_sec"])
                        break

                if selected_chunk is not None:
                    cap_y = int(round(h * 0.74))
                    badge_text = None
                    if in_ending:
                        if active_shot["speaker"] == "narrator":
                            badge_text = "NARRATOR"
                        # Compute vertical ranges of reaction cards and pick a clear caption band.
                        card_spans: list[tuple[float, float]] = []
                        for c in cards_cfg:
                            _, c_cy = _resolve_card_center(c.get("position"), w, h, (0.5, 0.72))
                            c_scale = float(c.get("scale", 0.34))
                            c_half_h = (w * max(0.12, min(0.75, c_scale))) * 0.66
                            card_spans.append((c_cy - c_half_h, c_cy + c_half_h))

                        top_pad = h * (0.085 if badge_text else 0.055)
                        bot_pad = h * 0.055
                        for frac in (0.74, 0.78, 0.81, 0.45, 0.16):
                            cand = h * frac
                            overlaps = any(
                                (cand - top_pad) < span_bot and (cand + bot_pad) > span_top
                                for span_top, span_bot in card_spans
                            )
                            if not overlaps:
                                cap_y = int(round(cand))
                                break
                        else:
                            cap_y = int(round(h * 0.78))

                    img = _draw_caption(
                        frame=img,
                        chunk=selected_chunk,
                        active_idx=selected_active_idx,
                        highlight_rgb=active_shot["highlight_rgb"],
                        center_y=cap_y,
                        word_elapsed_sec=selected_word_elapsed,
                        font_cache=font_cache,
                        badge_text=badge_text,
                    )

        out_path = composed_dir / f"frame_{frame_idx:04d}.png"
        img.convert("RGB").save(out_path, format="PNG")
        frame_indices.append(frame_idx)

    print(f"[compose] wrote {len(frame_indices)} composed frame(s) to {composed_dir}")
    final_mp4 = _mux_video_and_audio(
        composed_dir=composed_dir,
        frame_indices=frame_indices,
        output_mp4=output_mp4,
        fps=effective_fps,
        manifest=manifest,
        base_dirs=base_dirs,
    )
    print(f"[compose] exported MP4 ({effective_fps} fps): {final_mp4}")
    return final_mp4


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Composite rendered frames with shock ending, captions, and mixed audio into MP4."
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--story", type=Path, default=None, help="Path to story.json")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to outputs/audio/manifest.json")
    parser.add_argument("--timeline", type=Path, default=None, help="Path to outputs/timeline.json")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Directory with raw frame_XXXX.png")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: outputs/short.mp4)")
    parser.add_argument("--fps", type=int, choices=(30, 60), default=30, help="Output frame rate (30 or 60)")
    parser.add_argument("--skip-captions", action="store_true", help="Disable word-by-word captions")
    parser.add_argument("--skip-ending", action="store_true", help="Disable grayscale shock-collage ending")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = args.repo_root.resolve()
    story_path = (args.story or root / "story.json").resolve()
    manifest_path = (args.manifest or root / "outputs" / "audio" / "manifest.json").resolve()
    timeline_path = (args.timeline or root / "outputs" / "timeline.json").resolve()
    frames_dir = (args.frames_dir or root / "outputs" / "frames").resolve()
    output_mp4 = (args.output or root / "outputs" / "short.mp4").resolve()

    compose_short(
        repo_root=root,
        story_path=story_path,
        manifest_path=manifest_path,
        timeline_path=timeline_path,
        frames_dir=frames_dir,
        output_mp4=output_mp4,
        fps=args.fps,
        skip_captions=args.skip_captions,
        skip_ending=args.skip_ending,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
