"""Procedural 512x512 transparent RGBA face decal generator (12 expressions).

Draws crisp Roblox-inspired cartoon expressions using Pillow (supersampled 2x
with LANCZOS downsampling). If Pillow is unavailable inside Blender's bundled
Python, falls back automatically to an anti-aliased pure-Python rasterizer and
stdlib PNG writer so zero external downloads or packages are required.

Available expressions:
  neutral, shock, angry, smug, laugh, dumb, confused, deadpan, cry,
  evil_grin, mindblown, wink
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from PIL import Image, ImageDraw  # type: ignore

    HAS_PIL = True
except ImportError:  # pragma: no cover - exercised inside vanilla Blender Python
    HAS_PIL = False

DEFAULT_EXPRESSIONS = (
    "neutral",
    "shock",
    "angry",
    "smug",
    "laugh",
    "dumb",
    "confused",
    "deadpan",
    "cry",
    "evil_grin",
    "mindblown",
    "wink",
)
SIZE = 512
SUPERSAMPLE = 2
INK = (22, 20, 26, 255)
WHITE = (255, 255, 255, 255)
MOUTH_DARK = (58, 18, 28, 255)
TONGUE = (242, 92, 114, 255)
TEAR_BLUE = (92, 206, 255, 235)
TEAR_LIGHT = (210, 246, 255, 235)
BLUSH = (255, 130, 140, 88)
GLINT = (255, 255, 255, 242)
TRANSPARENT = (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Minimal stdlib PNG writer + AA rasterizer fallback (no Pillow required)
# ---------------------------------------------------------------------------


def _write_png_rgba(path: Path, width: int, height: int, rgba: bytearray) -> None:
    """Write an 8-bit RGBA PNG using only Python's standard library."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    stride = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(rgba[start : start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


class _SimpleCanvas:
    """Tiny anti-aliased RGBA canvas used only when Pillow is not installed."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.buf = bytearray(size * size * 4)

    def _blend_px(self, x: int, y: int, color: Tuple[int, int, int, int], cov: float) -> None:
        if cov <= 0.0 or x < 0 or y < 0 or x >= self.size or y >= self.size:
            return
        idx = (y * self.size + x) * 4
        sa = (color[3] / 255.0) * min(1.0, cov)
        if sa <= 0.0:
            return
        da = self.buf[idx + 3] / 255.0
        oa = sa + da * (1.0 - sa)
        if oa <= 1e-6:
            return
        for c in range(3):
            out = (color[c] * sa + self.buf[idx + c] * da * (1.0 - sa)) / oa
            self.buf[idx + c] = max(0, min(255, int(round(out))))
        self.buf[idx + 3] = max(0, min(255, int(round(oa * 255.0))))

    def ellipse(
        self,
        bbox: Tuple[float, float, float, float],
        fill: Optional[Tuple[int, int, int, int]] = None,
        outline: Optional[Tuple[int, int, int, int]] = None,
        width: float = 0.0,
    ) -> None:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx, ry = max(1.0, (x1 - x0) * 0.5), max(1.0, (y1 - y0) * 0.5)
        pad = int(math.ceil(width)) + 2
        min_x, max_x = max(0, int(math.floor(x0)) - pad), min(self.size - 1, int(math.ceil(x1)) + pad)
        min_y, max_y = max(0, int(math.floor(y0)) - pad), min(self.size - 1, int(math.ceil(y1)) + pad)
        r_avg = math.sqrt(rx * ry)
        for y in range(min_y, max_y + 1):
            dy = (y + 0.5 - cy) / ry
            for x in range(min_x, max_x + 1):
                dx = (x + 0.5 - cx) / rx
                dist = (math.hypot(dx, dy) - 1.0) * r_avg
                if fill is not None:
                    cov = max(0.0, min(1.0, 0.5 - dist))
                    if cov > 0.0:
                        self._blend_px(x, y, fill, cov)
                if outline is not None and width > 0.0:
                    edge = abs(dist) - width * 0.5
                    cov = max(0.0, min(1.0, 0.5 - edge))
                    if cov > 0.0:
                        self._blend_px(x, y, outline, cov)

    def _dist_to_seg(self, px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        vx, vy = bx - ax, by - ay
        wx, wy = px - ax, py - ay
        denom = vx * vx + vy * vy
        t = 0.0 if denom <= 1e-9 else max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def polyline(self, pts: List[Tuple[float, float]], color: Tuple[int, int, int, int], width: float) -> None:
        if len(pts) < 2:
            return
        half = width * 0.5
        pad = int(math.ceil(half)) + 2
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            min_x = max(0, int(math.floor(min(ax, bx))) - pad)
            max_x = min(self.size - 1, int(math.ceil(max(ax, bx))) + pad)
            min_y = max(0, int(math.floor(min(ay, by))) - pad)
            max_y = min(self.size - 1, int(math.ceil(max(ay, by))) + pad)
            for y in range(min_y, max_y + 1):
                for x in range(min_x, max_x + 1):
                    d = self._dist_to_seg(x + 0.5, y + 0.5, ax, ay, bx, by)
                    cov = max(0.0, min(1.0, 0.5 - (d - half)))
                    if cov > 0.0:
                        self._blend_px(x, y, color, cov)

    def polygon(self, pts: List[Tuple[float, float]], fill: Tuple[int, int, int, int]) -> None:
        if len(pts) < 3:
            return
        min_x = max(0, int(math.floor(min(p[0] for p in pts))) - 1)
        max_x = min(self.size - 1, int(math.ceil(max(p[0] for p in pts))) + 1)
        min_y = max(0, int(math.floor(min(p[1] for p in pts))) - 1)
        max_y = min(self.size - 1, int(math.ceil(max(p[1] for p in pts))) + 1)
        n = len(pts)
        for y in range(min_y, max_y + 1):
            py = y + 0.5
            for x in range(min_x, max_x + 1):
                px = x + 0.5
                inside = False
                min_d = 1e9
                j = n - 1
                for i in range(n):
                    xi, yi = pts[i]
                    xj, yj = pts[j]
                    if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
                        inside = not inside
                    min_d = min(min_d, self._dist_to_seg(px, py, xi, yi, xj, yj))
                    j = i
                sd = -min_d if inside else min_d
                cov = max(0.0, min(1.0, 0.5 - sd))
                if cov > 0.0:
                    self._blend_px(x, y, fill, cov)

    def save(self, path: Path) -> None:
        _write_png_rgba(path, self.size, self.size, self.buf)


# ---------------------------------------------------------------------------
# Curve helpers & unified drawer
# ---------------------------------------------------------------------------


def _quad_curve(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    steps: int = 28,
) -> List[Tuple[float, float]]:
    out = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        out.append((
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ))
    return out


class _UnifiedDrawer:
    """Wraps either Pillow ImageDraw (supersampled) or _SimpleCanvas."""

    def __init__(self, size: int = SIZE) -> None:
        self.size = size
        self.use_pil = HAS_PIL
        if self.use_pil:
            self.scale = SUPERSAMPLE
            self.img = Image.new("RGBA", (size * self.scale, size * self.scale), TRANSPARENT)
            self.draw = ImageDraw.Draw(self.img)
        else:
            self.scale = 1
            self.canvas = _SimpleCanvas(size)

    def _s(self, v: float) -> float:
        return v * self.scale

    def _box(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        s = self.scale
        return (bbox[0] * s, bbox[1] * s, bbox[2] * s, bbox[3] * s)

    def _pts(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        s = self.scale
        return [(p[0] * s, p[1] * s) for p in pts]

    def ellipse(
        self,
        bbox: Tuple[float, float, float, float],
        fill: Optional[Tuple[int, int, int, int]] = None,
        outline: Optional[Tuple[int, int, int, int]] = None,
        width: float = 0.0,
    ) -> None:
        if self.use_pil:
            self.draw.ellipse(
                self._box(bbox),
                fill=fill,
                outline=outline,
                width=max(0, int(round(self._s(width)))),
            )
        else:
            self.canvas.ellipse(bbox, fill=fill, outline=outline, width=width)

    def stroke(self, pts: List[Tuple[float, float]], color: Tuple[int, int, int, int], width: float) -> None:
        if self.use_pil:
            scaled = self._pts(pts)
            w = max(1.0, self._s(width))
            r = w * 0.5
            for i in range(len(scaled) - 1):
                ax, ay = scaled[i]
                bx, by = scaled[i + 1]
                dist = math.hypot(bx - ax, by - ay)
                steps = max(1, int(math.ceil(dist / max(1.0, w * 0.12))))
                for s_idx in range(steps + 1):
                    t = s_idx / steps
                    px = ax + (bx - ax) * t
                    py = ay + (by - ay) * t
                    self.draw.ellipse((px - r, py - r, px + r, py + r), fill=color)
        else:
            self.canvas.polyline(pts, color=color, width=width)

    def polygon(
        self,
        pts: List[Tuple[float, float]],
        fill: Tuple[int, int, int, int],
        outline: Optional[Tuple[int, int, int, int]] = None,
        width: float = 0.0,
    ) -> None:
        if self.use_pil:
            self.draw.polygon(self._pts(pts), fill=fill)
        else:
            self.canvas.polygon(pts, fill=fill)
        if outline is not None and width > 0.0:
            self.stroke(pts + [pts[0]], outline, width)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.use_pil:
            out = self.img.resize((self.size, self.size), Image.Resampling.LANCZOS)
            out.save(path, format="PNG")
        else:
            self.canvas.save(path)


# ---------------------------------------------------------------------------
# 12 Expression recipes (coordinates tuned for 512x512 face decal)
# ---------------------------------------------------------------------------


def _draw_neutral(d: _UnifiedDrawer) -> None:
    d.stroke(_quad_curve((142, 160), (176, 146), (210, 158)), INK, 11)
    d.stroke(_quad_curve((302, 158), (336, 146), (370, 160)), INK, 11)
    for cx in (176, 336):
        d.ellipse((cx - 24, 184, cx + 24, 246), fill=INK)
        d.ellipse((cx - 12, 196, cx + 2, 214), fill=GLINT)
        d.ellipse((cx + 3, 224, cx + 11, 232), fill=GLINT)
    d.stroke(_quad_curve((194, 304), (256, 356), (318, 304)), INK, 14)


def _draw_shock(d: _UnifiedDrawer) -> None:
    d.stroke(_quad_curve((122, 128), (174, 86), (222, 122)), INK, 13)
    d.stroke(_quad_curve((290, 122), (338, 86), (390, 128)), INK, 13)
    for cx in (174, 338):
        d.ellipse((cx - 50, 140, cx + 50, 260), fill=WHITE, outline=INK, width=11)
        d.ellipse((cx - 16, 184, cx + 16, 218), fill=INK)
        d.ellipse((cx - 9, 189, cx - 1, 197), fill=GLINT)
    d.ellipse((202, 286, 310, 408), fill=MOUTH_DARK, outline=INK, width=12)
    d.ellipse((226, 356, 286, 398), fill=TONGUE)
    d.ellipse((202, 286, 310, 408), fill=None, outline=INK, width=12)


def _draw_angry(d: _UnifiedDrawer) -> None:
    for cx, side in ((174, -1), (338, 1)):
        d.ellipse((cx - 42, 174, cx + 42, 250), fill=WHITE, outline=INK, width=11)
        d.ellipse((cx - 18 - side * 4, 194, cx + 18 - side * 4, 232), fill=INK)
        d.ellipse((cx - 10 - side * 4, 200, cx - 2 - side * 4, 208), fill=GLINT)
    d.stroke([(122, 142), (228, 190)], INK, 20)
    d.stroke([(390, 142), (284, 190)], INK, 20)
    mouth_pts = [(164, 304), (348, 304), (336, 376), (176, 376)]
    d.polygon(mouth_pts, fill=WHITE, outline=INK, width=12)
    d.stroke([(170, 340), (342, 340)], INK, 8)
    for tx in (212, 256, 300):
        d.stroke([(tx, 304), (tx, 376)], INK, 7)


def _draw_smug(d: _UnifiedDrawer) -> None:
    d.stroke(_quad_curve((128, 152), (174, 160), (220, 164)), INK, 13)
    d.stroke(_quad_curve((296, 152), (344, 114), (388, 144)), INK, 13)
    for cx in (176, 336):
        d.ellipse((cx - 32, 182, cx + 32, 240), fill=WHITE, outline=INK, width=10)
        d.ellipse((cx - 10, 196, cx + 22, 232), fill=INK)
        d.ellipse((cx - 4, 202, cx + 5, 211), fill=GLINT)
        d.stroke([(cx - 38, 188), (cx + 38, 194)], INK, 15)
    d.stroke(_quad_curve((186, 330), (284, 352), (340, 292)), INK, 14)
    d.stroke(_quad_curve((336, 276), (350, 286), (354, 304)), INK, 10)


def _draw_laugh(d: _UnifiedDrawer) -> None:
    d.stroke(_quad_curve((124, 144), (174, 112), (218, 140)), INK, 13)
    d.stroke(_quad_curve((294, 140), (338, 112), (388, 144)), INK, 13)
    d.ellipse((98, 250, 162, 288), fill=BLUSH)
    d.ellipse((350, 250, 414, 288), fill=BLUSH)
    d.stroke(_quad_curve((130, 224), (176, 156), (222, 224)), INK, 17)
    d.stroke(_quad_curve((290, 224), (336, 156), (382, 224)), INK, 17)
    top_pts = [(148, 284), (364, 284)]
    bot_pts = _quad_curve((364, 284), (256, 496), (148, 284), steps=40)
    mouth_pts = top_pts + bot_pts
    d.polygon(mouth_pts, fill=MOUTH_DARK)
    d.polygon([(164, 286), (348, 286), (338, 320), (174, 320)], fill=WHITE)
    d.ellipse((208, 336, 304, 382), fill=TONGUE)
    d.stroke(mouth_pts + [top_pts[0]], INK, 13)


def _draw_dumb(d: _UnifiedDrawer) -> None:
    # Mismatched derpy eyebrows
    d.stroke(_quad_curve((128, 132), (174, 110), (216, 148)), INK, 12)
    d.stroke(_quad_curve((296, 166), (340, 178), (382, 148)), INK, 12)
    # Uneven googly eyes looking slightly cross-eyed
    d.ellipse((124, 154, 224, 256), fill=WHITE, outline=INK, width=11)
    d.ellipse((178, 198, 212, 232), fill=INK)
    d.ellipse((184, 203, 193, 212), fill=GLINT)

    d.ellipse((294, 170, 380, 250), fill=WHITE, outline=INK, width=11)
    d.ellipse((302, 184, 334, 216), fill=INK)
    d.ellipse((308, 189, 316, 197), fill=GLINT)

    # Goofy lopsided open mouth with pink tongue hanging slightly out
    d.ellipse((196, 304, 326, 378), fill=MOUTH_DARK, outline=INK, width=12)
    d.ellipse((248, 344, 316, 408), fill=TONGUE, outline=INK, width=9)
    # Tiny shiny drool drop
    d.ellipse((194, 366, 212, 396), fill=TEAR_BLUE)
    d.ellipse((198, 372, 204, 380), fill=TEAR_LIGHT)


def _draw_confused(d: _UnifiedDrawer) -> None:
    # One sky-high arched brow, one suspicious lowered brow
    d.stroke(_quad_curve((122, 130), (172, 92), (222, 128)), INK, 13)
    d.stroke([(292, 168), (386, 152)], INK, 14)
    # One wide eye, one narrow squinted eye
    d.ellipse((126, 152, 218, 250), fill=WHITE, outline=INK, width=11)
    d.ellipse((158, 186, 190, 218), fill=INK)
    d.ellipse((165, 191, 173, 199), fill=GLINT)

    d.ellipse((298, 186, 382, 238), fill=WHITE, outline=INK, width=11)
    d.ellipse((324, 198, 356, 226), fill=INK)
    d.ellipse((330, 202, 337, 209), fill=GLINT)
    # Squiggly uncertain mouth
    wave = _quad_curve((176, 336), (216, 296), (256, 330), steps=20) + _quad_curve((256, 330), (296, 362), (336, 318), steps=20)
    d.stroke(wave, INK, 14)


def _draw_deadpan(d: _UnifiedDrawer) -> None:
    # Heavy bored horizontal brows & flat half-closed eyes
    d.stroke([(130, 160), (218, 164)], INK, 13)
    d.stroke([(294, 164), (382, 160)], INK, 13)
    for cx in (174, 338):
        d.ellipse((cx - 32, 188, cx + 32, 234), fill=WHITE, outline=INK, width=9)
        d.ellipse((cx - 12, 198, cx + 12, 224), fill=INK)
        # Flat tired upper lid covering top half
        d.polygon([(cx - 38, 180), (cx + 38, 180), (cx + 38, 205), (cx - 38, 205)], fill=INK)
    # Emotionless flat line mouth
    d.stroke([(196, 326), (316, 326)], INK, 13)


def _draw_cry(d: _UnifiedDrawer) -> None:
    # Worried slanted-up brows
    d.stroke([(126, 154), (216, 118)], INK, 13)
    d.stroke([(386, 154), (296, 118)], INK, 13)
    # Waterfall cyan tear streams running underneath eyes
    for cx in (172, 340):
        d.polygon([(cx - 22, 212), (cx + 22, 212), (cx + 28, 336), (cx - 28, 336)], fill=TEAR_BLUE)
        d.stroke([(cx - 6, 224), (cx - 10, 324)], TEAR_LIGHT, 8)
    # Tightly squeezed "> <" crying eyes
    d.stroke([(136, 178), (206, 206), (136, 236)], INK, 15)
    d.stroke([(376, 178), (306, 206), (376, 236)], INK, 15)
    # Trembling wailing oval mouth
    d.ellipse((194, 292, 318, 396), fill=MOUTH_DARK, outline=INK, width=12)
    d.polygon([(210, 298), (302, 298), (296, 322), (216, 322)], fill=WHITE)
    d.ellipse((220, 350, 292, 390), fill=TONGUE)
    d.ellipse((194, 292, 318, 396), fill=None, outline=INK, width=12)


def _draw_evil_grin(d: _UnifiedDrawer) -> None:
    d.stroke([(118, 134), (232, 184)], INK, 18)
    d.stroke([(394, 134), (280, 184)], INK, 18)
    for cx, side in ((174, -1), (338, 1)):
        d.ellipse((cx - 38, 178, cx + 38, 240), fill=WHITE, outline=INK, width=10)
        d.ellipse((cx - 14 - side * 5, 194, cx + 14 - side * 5, 226), fill=INK)
        d.ellipse((cx - 6 - side * 5, 198, cx + 2 - side * 5, 206), fill=GLINT)
    # Wide sharp mischievous toothy grin
    top = _quad_curve((136, 296), (256, 322), (376, 296), steps=24)
    bot = _quad_curve((376, 296), (256, 434), (136, 296), steps=30)
    d.polygon(top + bot, fill=WHITE)
    d.stroke(top + bot + [top[0]], INK, 12)
    # Vertical cartoon teeth dividers
    for tx in (186, 222, 256, 290, 326):
        d.stroke([(tx, 306), (tx, 358 - abs(tx - 256) * 0.25)], INK, 7)


def _draw_mindblown(d: _UnifiedDrawer) -> None:
    # Ultra-high panicked brows
    d.stroke(_quad_curve((112, 118), (170, 68), (226, 108)), INK, 14)
    d.stroke(_quad_curve((286, 108), (342, 68), (400, 118)), INK, 14)
    # Giant shocked eyes with concentric spiral/ring pupils
    for cx in (172, 340):
        d.ellipse((cx - 56, 130, cx + 56, 258), fill=WHITE, outline=INK, width=12)
        d.ellipse((cx - 32, 162, cx + 32, 226), fill=None, outline=INK, width=7)
        d.ellipse((cx - 12, 182, cx + 12, 206), fill=INK)
        d.ellipse((cx - 22, 152, cx - 12, 162), fill=GLINT)
    # Huge trembling shocked mouth
    d.ellipse((178, 282, 334, 424), fill=MOUTH_DARK, outline=INK, width=13)
    d.polygon([(208, 294), (304, 294), (298, 320), (214, 320)], fill=WHITE)
    d.ellipse((214, 366, 298, 414), fill=TONGUE)
    d.ellipse((178, 282, 334, 424), fill=None, outline=INK, width=13)


def _draw_wink(d: _UnifiedDrawer) -> None:
    d.stroke(_quad_curve((128, 152), (174, 126), (218, 148)), INK, 12)
    d.stroke(_quad_curve((296, 158), (342, 138), (384, 164)), INK, 12)
    # Open shiny left eye
    d.ellipse((150, 178, 200, 242), fill=INK)
    d.ellipse((162, 190, 178, 210), fill=GLINT)
    # Playful winking "<" right eye
    d.stroke([(376, 186), (308, 212), (376, 236)], INK, 15)
    # Rosy cheek blush
    d.ellipse((100, 246, 158, 280), fill=BLUSH)
    d.ellipse((354, 246, 412, 280), fill=BLUSH)
    # Cheeky grin + tiny tongue poking out the corner
    d.stroke(_quad_curve((182, 304), (256, 366), (332, 300)), INK, 14)
    d.ellipse((268, 326, 322, 378), fill=TONGUE, outline=INK, width=10)


_BUILDERS = {
    "neutral": _draw_neutral,
    "shock": _draw_shock,
    "angry": _draw_angry,
    "smug": _draw_smug,
    "laugh": _draw_laugh,
    "dumb": _draw_dumb,
    "confused": _draw_confused,
    "deadpan": _draw_deadpan,
    "cry": _draw_cry,
    "evil_grin": _draw_evil_grin,
    "mindblown": _draw_mindblown,
    "wink": _draw_wink,
}


def generate_expression(name: str, output_path: Path, size: int = SIZE) -> Path:
    """Generate a single transparent PNG decal for the given expression name."""
    key = name.lower()
    if key not in _BUILDERS:
        raise ValueError(f"Unknown expression '{name}'. Available: {sorted(_BUILDERS)}")
    drawer = _UnifiedDrawer(size=size)
    _BUILDERS[key](drawer)
    drawer.save(output_path)
    return output_path


def ensure_expressions(
    output_dir: Path | str,
    names: Iterable[str] = DEFAULT_EXPRESSIONS,
    force: bool = False,
) -> Dict[str, Path]:
    """Ensure PNG decals exist for all requested expressions and return a map."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name in names:
        key = name.lower()
        png_path = out_dir / f"{key}.png"
        if force or not png_path.exists():
            generate_expression(key, png_path)
        paths[key] = png_path
    return paths


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "assets" / "expressions"
    paths = ensure_expressions(out_dir, force=True)
    backend = "Pillow (2x LANCZOS)" if HAS_PIL else "stdlib AA fallback"
    print(f"Generated {len(paths)} face decals via {backend}:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
