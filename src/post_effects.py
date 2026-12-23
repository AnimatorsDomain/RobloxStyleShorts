"""Grayscale shock-ending post-processing & reaction cutout collage overlay.

Implements the viral Roblox Shorts ending trope:
  - Converts the ending freeze-frame shot into high-contrast grayscale
  - Applies a dramatic radial vignette and subtle slow push-in zoom
  - Pops tilted grayscale sticker-bordered reaction images of shocked
    characters in around the frame on the beat

Uses Pillow when available for crisp anti-aliased rotation and white sticker
borders. Inside vanilla Blender Python without Pillow, falls back cleanly to
NumPy + Blender's built-in Image API (or skips rotation gracefully while still
compositing grayscale, vignette, contrast, and bordered reaction cards).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps  # type: ignore

    HAS_PIL = True
except ImportError:  # pragma: no cover - exercised inside vanilla Blender Python
    HAS_PIL = False

try:
    import bpy  # type: ignore

    HAS_BPY = True
except ImportError:
    HAS_BPY = False


_CARD_ANCHORS: Dict[str, Tuple[float, float]] = {
    "top_left": (0.20, 0.16),
    "top_right": (0.80, 0.16),
    "bottom_left": (0.20, 0.80),
    "bottom_right": (0.80, 0.80),
    "mid_left": (0.18, 0.44),
    "mid_right": (0.82, 0.44),
    "center_top": (0.50, 0.15),
}


def _apply_grayscale_pil(
    base_rgb: "Image.Image",
    contrast: float = 1.32,
    vignette: float = 0.62,
    zoom: float = 1.0,
) -> "Image.Image":
    w, h = base_rgb.size
    if zoom > 1.001:
        cw, ch = int(round(w / zoom)), int(round(h / zoom))
        left = (w - cw) // 2
        top = (h - ch) // 2
        base_rgb = base_rgb.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.LANCZOS)

    gray = ImageOps.grayscale(base_rgb)
    gray = ImageEnhance.Contrast(gray).enhance(contrast)
    gray = ImageEnhance.Brightness(gray).enhance(0.95)
    out = gray.convert("RGBA")

    if vignette > 0.0:
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)
        # Soft concentric elliptical darkening around screen borders
        steps = 18
        for i in range(steps):
            t = i / (steps - 1)
            alpha = int(round((t * t) * 255 * vignette))
            pad_x = int(w * (0.50 - 0.50 * t))
            pad_y = int(h * (0.50 - 0.50 * t))
            draw.ellipse(
                (-pad_x, -pad_y, w + pad_x, h + pad_y),
                outline=alpha,
                width=max(24, int(max(w, h) * 0.07)),
            )
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(12, w // 22)))
        dark = Image.new("RGBA", (w, h), (0, 0, 0, 255))
        out = Image.composite(dark, out, mask)
    return out


def _make_sticker_card_pil(
    reaction_path: Path,
    card_w: int,
    tilt_deg: float,
    contrast: float = 1.35,
) -> "Image.Image":
    src = Image.open(reaction_path).convert("RGBA")
    # Convert visible RGB to punchy grayscale while preserving alpha mask
    alpha = src.split()[3]
    gray = ImageOps.grayscale(src.convert("RGB"))
    gray = ImageEnhance.Contrast(gray).enhance(contrast)
    card_rgba = Image.merge("RGBA", (gray, gray, gray, alpha))

    # Resize proportionally to card_w
    ratio = card_w / max(1, card_rgba.width)
    card_h = max(1, int(round(card_rgba.height * ratio)))
    card_rgba = card_rgba.resize((card_w, card_h), Image.Resampling.LANCZOS)

    # White polaroid/comic border behind the cutout
    pad = max(12, card_w // 26)
    bg_w, bg_h = card_w + pad * 2, card_h + pad * 2
    framed = Image.new("RGBA", (bg_w, bg_h), (242, 244, 248, 255))
    inner = Image.new("RGBA", (card_w, card_h), (26, 28, 34, 255))
    inner.alpha_composite(card_rgba)
    framed.alpha_composite(inner, (pad, pad))

    # Crisp dark outline outside white frame
    border = Image.new("RGBA", (bg_w + 8, bg_h + 8), (12, 12, 16, 255))
    border.alpha_composite(framed, (4, 4))

    return border.rotate(tilt_deg, expand=True, resample=Image.Resampling.BICUBIC)


def apply_ending_to_image_pil(
    frame_path: Path,
    output_path: Path,
    effect: Mapping[str, Any],
    reaction_map: Mapping[str, Path],
    rel_frame: int,
    total_rel_frames: int,
) -> Path:
    """Apply grayscale shock collage effect to one PNG frame using Pillow."""
    contrast = float(effect.get("contrast", 1.32))
    vignette = float(effect.get("vignette", 0.62))
    base = Image.open(frame_path).convert("RGB")
    w, h = base.size
    progress = 0.0 if total_rel_frames <= 1 else min(1.0, max(0.0, rel_frame / (total_rel_frames - 1)))
    zoom = 1.0 + 0.08 * progress

    out = _apply_grayscale_pil(base, contrast=contrast, vignette=vignette, zoom=zoom)

    for card in effect.get("reaction_cards", []):
        appear = int(card.get("appear_offset", 0))
        if rel_frame < appear:
            continue
        cid = str(card.get("character", "")).lower()
        expr = str(card.get("expression", "shock")).lower()
        key = f"{cid}_{expr}"
        r_path = reaction_map.get(key)
        if r_path is None or not r_path.exists():
            continue

        scale = float(card.get("scale", 0.34))
        pop_age = rel_frame - appear
        # Quick 3-frame elastic pop-in scale
        pop_mult = 1.0
        if pop_age == 0:
            pop_mult = 1.14
        elif pop_age == 1:
            pop_mult = 1.05

        card_w = max(48, int(round(w * scale * pop_mult)))
        tilt = float(card.get("tilt_deg", 0.0))
        sticker = _make_sticker_card_pil(r_path, card_w=card_w, tilt_deg=tilt, contrast=contrast + 0.06)

        pos_spec = card.get("position", "top_left")
        if isinstance(pos_spec, (list, tuple)) and len(pos_spec) == 2:
            ax, ay = float(pos_spec[0]), float(pos_spec[1])
        else:
            ax, ay = _CARD_ANCHORS.get(str(pos_spec), (0.20, 0.16))

        px = int(round(ax * w - sticker.width * 0.5))
        py = int(round(ay * h - sticker.height * 0.5))
        out.alpha_composite(sticker, (px, py))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.convert("RGB").save(output_path, format="PNG")
    return output_path


def _apply_ending_numpy_bpy(
    frame_path: Path,
    output_path: Path,
    effect: Mapping[str, Any],
    reaction_map: Mapping[str, Path],
    rel_frame: int,
    total_rel_frames: int,
) -> Path:
    """Fallback grayscale + vignette + sticker collage using Blender Image + NumPy."""
    import numpy as np  # type: ignore

    contrast = float(effect.get("contrast", 1.32))
    vignette = float(effect.get("vignette", 0.62))

    base_img = bpy.data.images.load(str(frame_path.resolve()), check_existing=False)
    w, h = base_img.size[0], base_img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    base_img.pixels.foreach_get(arr)
    bpy.data.images.remove(base_img)
    canvas = arr.reshape((h, w, 4))

    # Rec.709 grayscale + dramatic contrast
    lum = 0.2126 * canvas[:, :, 0] + 0.7152 * canvas[:, :, 1] + 0.0722 * canvas[:, :, 2]
    lum = np.clip((lum - 0.5) * contrast + 0.46, 0.0, 1.0)

    if vignette > 0.0:
        yy, xx = np.mgrid[0:h, 0:w]
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        rad = np.clip(nx * nx + ny * ny, 0.0, 2.0)
        vig = np.clip(1.0 - vignette * 0.52 * rad, 0.14, 1.0)
        lum = lum * vig

    canvas[:, :, 0] = lum
    canvas[:, :, 1] = lum
    canvas[:, :, 2] = lum
    canvas[:, :, 3] = 1.0

    # Composite bordered grayscale reaction cards (bottom-up coordinates)
    for card in effect.get("reaction_cards", []):
        appear = int(card.get("appear_offset", 0))
        if rel_frame < appear:
            continue
        cid = str(card.get("character", "")).lower()
        expr = str(card.get("expression", "shock")).lower()
        key = f"{cid}_{expr}"
        r_path = reaction_map.get(key)
        if r_path is None or not r_path.exists():
            continue

        scale = float(card.get("scale", 0.34))
        card_w = max(48, int(round(w * scale)))
        r_img = bpy.data.images.load(str(r_path.resolve()), check_existing=False)
        rw, rh = r_img.size[0], r_img.size[1]
        card_h = max(48, int(round(card_w * (rh / max(1, rw)))))
        r_img.scale(card_w, card_h)
        rarr = np.empty(card_w * card_h * 4, dtype=np.float32)
        r_img.pixels.foreach_get(rarr)
        bpy.data.images.remove(r_img)
        rpix = rarr.reshape((card_h, card_w, 4))

        rlum = 0.2126 * rpix[:, :, 0] + 0.7152 * rpix[:, :, 1] + 0.0722 * rpix[:, :, 2]
        rlum = np.clip((rlum - 0.5) * (contrast + 0.08) + 0.48, 0.0, 1.0)
        ra = rpix[:, :, 3:4]

        pad = max(6, card_w // 26)
        fw, fh = card_w + pad * 2, card_h + pad * 2
        framed = np.full((fh, fw, 4), (0.94, 0.95, 0.97, 1.0), dtype=np.float32)
        inner_rgb = np.full((card_h, card_w, 3), 0.12, dtype=np.float32)
        fg_gray = np.stack([rlum, rlum, rlum], axis=-1)
        framed[pad : pad + card_h, pad : pad + card_w, :3] = fg_gray * ra + inner_rgb * (1.0 - ra)

        # Thin dark outer frame
        b = 3
        framed[:b, :, :3] = 0.05
        framed[-b:, :, :3] = 0.05
        framed[:, :b, :3] = 0.05
        framed[:, -b:, :3] = 0.05

        pos_spec = card.get("position", "top_left")
        if isinstance(pos_spec, (list, tuple)) and len(pos_spec) == 2:
            ax, ay = float(pos_spec[0]), float(pos_spec[1])
        else:
            ax, ay = _CARD_ANCHORS.get(str(pos_spec), (0.20, 0.16))

        cx = int(round(ax * w))
        cy = h - int(round(ay * h))  # flip top-down anchor into bottom-up coordinates
        x0 = max(0, min(w - fw, cx - fw // 2))
        y0 = max(0, min(h - fh, cy - fh // 2))
        canvas[y0 : y0 + fh, x0 : x0 + fw, :] = framed

    out_img = bpy.data.images.new("EndingPostFrame", width=w, height=h, alpha=False)
    out_img.pixels.foreach_set(canvas.ravel())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.filepath_raw = str(output_path.resolve())
    out_img.file_format = "PNG"
    out_img.save()
    bpy.data.images.remove(out_img)
    return output_path


def apply_ending_effect_to_frame(
    frame_path: Path,
    output_path: Path,
    effect: Mapping[str, Any],
    reaction_map: Mapping[str, Path],
    rel_frame: int,
    total_rel_frames: int,
) -> Path:
    """Apply grayscale shock collage to a PNG frame using Pillow or Blender+NumPy."""
    if HAS_PIL:
        return apply_ending_to_image_pil(frame_path, output_path, effect, reaction_map, rel_frame, total_rel_frames)
    if HAS_BPY:
        return _apply_ending_numpy_bpy(frame_path, output_path, effect, reaction_map, rel_frame, total_rel_frames)
    raise RuntimeError("Neither Pillow nor Blender bpy is available to apply ending_effect.")


def apply_ending_to_sequence(
    frames_dir: Path,
    effect: Mapping[str, Any],
    reaction_map: Mapping[str, Path],
    frame_prefix: str = "frame_",
) -> int:
    """Apply ending_effect in place across frames [start_frame..end_frame]."""
    start_f = int(effect.get("start_frame", 1))
    end_f = int(effect.get("end_frame", start_f))
    total = max(1, end_f - start_f + 1)
    processed = 0
    for f in range(start_f, end_f + 1):
        fp = frames_dir / f"{frame_prefix}{f:04d}.png"
        if not fp.exists():
            continue
        apply_ending_effect_to_frame(
            frame_path=fp,
            output_path=fp,
            effect=effect,
            reaction_map=reaction_map,
            rel_frame=f - start_f,
            total_rel_frames=total,
        )
        processed += 1
    return processed


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shot_list = json.loads((repo_root / "shot_list.json").read_text(encoding="utf-8"))
    effect = shot_list.get("ending_effect")
    if not effect:
        print("No ending_effect configured in shot_list.json.")
        return
    reactions_dir = repo_root / "outputs" / "reactions"
    reaction_map: Dict[str, Path] = {}
    for card in effect.get("reaction_cards", []):
        key = f"{str(card['character']).lower()}_{str(card['expression']).lower()}"
        reaction_map[key] = reactions_dir / f"{key}.png"
    count = apply_ending_to_sequence(repo_root / "outputs" / "frames", effect, reaction_map)
    print(f"Applied grayscale shock ending to {count} frames.")


if __name__ == "__main__":
    main()
