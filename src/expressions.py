"""Procedural 512x512 transparent RGBA face decal generator for Roblox R6+ characters.

Generates 14 expressive cartoon decals using 2x supersampled Pillow rendering
with dense circle-stamped curves (zero joint seams) and alpha-masked mouth
clipping (zero teeth/tongue bleed). Includes a fast anti-aliased pure-Python
stdlib SDF + PNG encoder fallback when Pillow is unavailable (e.g. inside
bundled Blender Python).
"""

from __future__ import annotations

import argparse
import math
import struct
import zlib
from pathlib import Path
from typing import Iterable, Sequence

try:
    from PIL import Image, ImageChops, ImageDraw

    HAS_PIL = True
except ImportError:  # pragma: no cover - exercised via HAS_PIL=False tests
    Image = None  # type: ignore[assignment]
    ImageChops = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    HAS_PIL = False

DEFAULT_EXPRESSIONS: tuple[str, ...] = (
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
    "talk_open",
    "talk_mid",
)

CANVAS_SIZE = 512

# Palette (sRGB RGBA)
INK = (22, 18, 26, 255)
WHITE = (252, 252, 255, 255)
MOUTH_BG = (52, 16, 24, 255)
TONGUE = (232, 78, 98, 255)
TONGUE_HI = (248, 128, 142, 255)
TEETH = (252, 252, 250, 255)
BLUSH = (255, 118, 132, 118)
TEAR = (76, 198, 255, 232)
TEAR_HI = (198, 244, 255, 245)
GOLD = (255, 214, 62, 255)
CYAN = (68, 236, 255, 255)
AMBER = (255, 178, 42, 255)
SWEAT = (108, 212, 255, 240)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def write_png_rgba(path: Path | str, width: int, height: int, rgba_bytes: bytes | bytearray | memoryview) -> Path:
    """Write raw straight-alpha RGBA pixel bytes to a PNG file using stdlib only."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(rgba_bytes)
    expected = width * height * 4
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} RGBA bytes for {width}x{height}, got {len(raw)}")

    stride = width * 4
    scanlines = bytearray((stride + 1) * height)
    for y in range(height):
        dst = y * (stride + 1)
        src = y * stride
        scanlines[dst] = 0  # filter type None
        scanlines[dst + 1 : dst + 1 + stride] = raw[src : src + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    compressed = zlib.compress(bytes(scanlines), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")
    out_path.write_bytes(png)
    return out_path


# ---------------------------------------------------------------------------
# Shared curve sampling helpers
# ---------------------------------------------------------------------------

def _quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 40,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 48,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _scale_pts(pts: Sequence[tuple[float, float]], s: float) -> list[tuple[float, float]]:
    return [(x * s, y * s) for x, y in pts]


def _ellipse_pts(cx: float, cy: float, rx: float, ry: float, steps: int = 64) -> list[tuple[float, float]]:
    return [
        (cx + rx * math.cos(2.0 * math.pi * i / steps), cy + ry * math.sin(2.0 * math.pi * i / steps))
        for i in range(steps)
    ]


def _round_mouth_d_pts(cx: float, top_y: float, hw: float, height: float, top_dip: float = 0.0) -> list[tuple[float, float]]:
    """Build a crisp D-shaped smile/laugh/wail mouth polygon."""
    pts: list[tuple[float, float]] = []
    # Top lip curve left -> right
    pts.extend(_quad_bezier((cx - hw, top_y), (cx, top_y + top_dip), (cx + hw, top_y), 20))
    # Bottom bowl curve right -> left
    pts.extend(_cubic_bezier((cx + hw, top_y), (cx + hw * 0.96, top_y + height * 1.15), (cx - hw * 0.96, top_y + height * 1.15), (cx - hw, top_y), 36)[1:-1])
    return pts


def _star_pts(cx: float, cy: float, r_outer: float, r_inner: float, spikes: int = 4, rot_rad: float = 0.0) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    total = spikes * 2
    for i in range(total):
        ang = rot_rad + i * math.pi / spikes
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


# ---------------------------------------------------------------------------
# Pillow 2x-supersampled renderer
# ---------------------------------------------------------------------------

def _pil_stamp_stroke(draw: "ImageDraw.ImageDraw", pts: Sequence[tuple[float, float]], width: float, color: tuple[int, int, int, int]) -> None:
    """Stamp dense overlapping circles along a polyline for seamless rounded strokes."""
    if not pts:
        return
    r = max(1.0, width * 0.5)
    step = max(1.0, r * 0.25)
    if len(pts) == 1:
        x, y = pts[0]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        return
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        count = max(1, int(math.ceil(dist / step)))
        for k in range(count + 1):
            t = k / count
            x = x0 + dx * t
            y = y0 + dy * t
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _pil_stamp_closed(draw: "ImageDraw.ImageDraw", pts: Sequence[tuple[float, float]], width: float, color: tuple[int, int, int, int]) -> None:
    if len(pts) < 2:
        return
    closed = list(pts) + [pts[0]]
    _pil_stamp_stroke(draw, closed, width, color)


def _pil_downsample_rgba(img: "Image.Image", size: int) -> "Image.Image":
    """Premultiplied-alpha LANCZOS downsample to avoid dark fringes around bright colors."""
    rgba = img.convert("RGBA")
    r, g, b, a = rgba.split()
    pm_r = ImageChops.multiply(r, a)
    pm_g = ImageChops.multiply(g, a)
    pm_b = ImageChops.multiply(b, a)
    merged = Image.merge("RGBA", (pm_r, pm_g, pm_b, a))
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS  # type: ignore[attr-defined]
    small = merged.resize((size, size), resample)
    sr, sg, sb, sa = small.split()

    def _unpremul_lut(ch_bytes: bytes, a_bytes: bytes) -> bytes:
        out = bytearray(len(ch_bytes))
        for i, av in enumerate(a_bytes):
            if av > 0:
                val = (ch_bytes[i] * 255 + (av >> 1)) // av
                out[i] = 255 if val > 255 else val
        return bytes(out)

    ab = sa.tobytes()
    ur = Image.frombytes("L", small.size, _unpremul_lut(sr.tobytes(), ab))
    ug = Image.frombytes("L", small.size, _unpremul_lut(sg.tobytes(), ab))
    ub = Image.frombytes("L", small.size, _unpremul_lut(sb.tobytes(), ab))
    return Image.merge("RGBA", (ur, ug, ub, sa))


def _pil_clipped_mouth(
    base: "Image.Image",
    mouth_poly: Sequence[tuple[float, float]],
    rim_width: float,
    fill_color: tuple[int, int, int, int] = MOUTH_BG,
    teeth_polys: Sequence[Sequence[tuple[float, float]]] = (),
    teeth_lines: Sequence[tuple[tuple[float, float], tuple[float, float], float]] = (),
    tongue_ellipses: Sequence[tuple[float, float, float, float, tuple[int, int, int, int]]] = (),
    closed_outline: bool = True,
) -> None:
    """Fill mouth, clip teeth & tongue cleanly inside mouth mask, then ink rim on top."""
    size = base.size
    mask = Image.new("L", size, 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.polygon(mouth_poly, fill=255)

    interior = Image.new("RGBA", size, (0, 0, 0, 0))
    idraw = ImageDraw.Draw(interior)
    idraw.polygon(mouth_poly, fill=fill_color)
    for tx0, ty0, tx1, ty1, tcol in tongue_ellipses:
        idraw.ellipse((tx0, ty0, tx1, ty1), fill=tcol)
    for tp in teeth_polys:
        idraw.polygon(tp, fill=TEETH)
    for p0, p1, lw in teeth_lines:
        _pil_stamp_stroke(idraw, [p0, p1], lw, INK)

    # Strictly zero alpha outside mouth mask
    empty = Image.new("RGBA", size, (0, 0, 0, 0))
    clipped = Image.composite(interior, empty, mask)
    base.alpha_composite(clipped)

    draw = ImageDraw.Draw(base)
    if closed_outline:
        _pil_stamp_closed(draw, mouth_poly, rim_width, INK)
    else:
        _pil_stamp_stroke(draw, mouth_poly, rim_width, INK)


def _pil_render_expression(name: str, out_size: int = CANVAS_SIZE) -> "Image.Image":
    s = 2  # 2x supersampling -> 1024x1024
    w = out_size * s
    img = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Normalized helper coords (0..512 mapped by *s)
    def px(v: float) -> float:
        return v * s

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * s, y * s)

    def eye_oval(cx: float, cy: float, rx: float, ry: float, col=INK, shine: bool = True, shine_offset=(-0.28, -0.32)) -> None:
        draw.ellipse((px(cx - rx), px(cy - ry), px(cx + rx), px(cy + ry)), fill=col)
        if shine:
            sr = max(4.5, min(rx, ry) * 0.30)
            sx = cx + rx * shine_offset[0]
            sy = cy + ry * shine_offset[1]
            draw.ellipse((px(sx - sr), px(sy - sr), px(sx + sr), px(sy + sr)), fill=WHITE)
            sr2 = sr * 0.48
            draw.ellipse((px(cx + rx * 0.28 - sr2), px(cy + ry * 0.30 - sr2), px(cx + rx * 0.28 + sr2), px(cy + ry * 0.30 + sr2)), fill=(245, 248, 255, 190))

    def sclera_eye(cx: float, cy: float, rx: float, ry: float, prx: float, pry: float, pox: float = 0.0, poy: float = 0.0, rim: float = 9.0, pcol=INK, shine: bool = True) -> None:
        # Clip pupil cleanly inside sclera
        mask = Image.new("L", (w, w), 0)
        ImageDraw.Draw(mask).ellipse((px(cx - rx), px(cy - ry), px(cx + rx), px(cy + ry)), fill=255)
        layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.ellipse((px(cx - rx), px(cy - ry), px(cx + rx), px(cy + ry)), fill=WHITE)
        pcx, pcy = cx + pox, cy + poy
        ld.ellipse((px(pcx - prx), px(pcy - pry), px(pcx + prx), px(pcy + pry)), fill=pcol)
        if shine:
            sr = max(3.5, min(prx, pry) * 0.38)
            ld.ellipse((px(pcx - prx * 0.32 - sr), px(pcy - pry * 0.32 - sr), px(pcx - prx * 0.32 + sr), px(pcy - pry * 0.32 + sr)), fill=WHITE)
        empty = Image.new("RGBA", (w, w), (0, 0, 0, 0))
        img.alpha_composite(Image.composite(layer, empty, mask))
        _pil_stamp_closed(draw, _scale_pts(_ellipse_pts(cx, cy, rx, ry, 64), s), px(rim), INK)

    def blush(cx: float, cy: float, rx: float = 34.0, ry: float = 18.0) -> None:
        ov = Image.new("RGBA", (w, w), (0, 0, 0, 0))
        ImageDraw.Draw(ov).ellipse((px(cx - rx), px(cy - ry), px(cx + rx), px(cy + ry)), fill=BLUSH)
        img.alpha_composite(ov)

    def brow(p0, p1, p2, width: float = 15.0) -> None:
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier(p0, p1, p2, 32), s), px(width), INK)

    def sweat_drop(cx: float, cy: float, scale: float = 1.0) -> None:
        pts = [
            pt(cx, cy - 28 * scale),
            pt(cx + 15 * scale, cy + 4 * scale),
            pt(cx + 13 * scale, cy + 16 * scale),
            pt(cx, cy + 22 * scale),
            pt(cx - 13 * scale, cy + 16 * scale),
            pt(cx - 15 * scale, cy + 4 * scale),
        ]
        drop_pts = _scale_pts(
            _cubic_bezier((cx, cy - 26 * scale), (cx + 22 * scale, cy + 4 * scale), (cx + 18 * scale, cy + 24 * scale), (cx, cy + 24 * scale), 20)
            + _cubic_bezier((cx, cy + 24 * scale), (cx - 18 * scale, cy + 24 * scale), (cx - 22 * scale, cy + 4 * scale), (cx, cy - 26 * scale), 20)[1:-1],
            s,
        )
        del pts
        draw.polygon(drop_pts, fill=SWEAT)
        draw.ellipse((px(cx - 7 * scale), px(cy - 2 * scale), px(cx - 1 * scale), px(cy + 9 * scale)), fill=TEAR_HI)
        _pil_stamp_closed(draw, drop_pts, px(4.5 * scale), INK)

    def sparkle(cx: float, cy: float, r: float, color=GOLD, rot: float = 0.0) -> None:
        sp = _scale_pts(_star_pts(cx, cy, r, r * 0.28, spikes=4, rot_rad=rot), s)
        draw.polygon(sp, fill=color)
        _pil_stamp_closed(draw, sp, px(3.5), INK)

    lx, rx_e = 172.0, 340.0
    ey = 216.0

    if name == "neutral":
        brow((134, 152), (172, 140), (208, 149), 13.0)
        brow((304, 149), (340, 140), (378, 152), 13.0)
        eye_oval(lx, ey, 22, 34)
        eye_oval(rx_e, ey, 22, 34)
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((198, 314), (256, 366), (314, 314), 40), s), px(14.5), INK)

    elif name == "shock":
        brow((124, 118), (170, 92), (214, 112), 15.0)
        brow((298, 112), (342, 92), (388, 118), 15.0)
        sclera_eye(lx, ey, 44, 52, 10, 12, 0, 2, rim=10.0)
        sclera_eye(rx_e, ey, 44, 52, 10, 12, 0, 2, rim=10.0)
        mouth = _scale_pts(_ellipse_pts(256, 356, 48, 66, 64), s)
        teeth = [_scale_pts([(212, 290), (300, 290), (294, 314), (218, 314)], s)]
        tongue = [
            (px(214), px(384), px(298), px(444), TONGUE),
            (px(228), px(394), px(274), px(424), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(12.0), teeth_polys=teeth, tongue_ellipses=tongue)
        sweat_drop(426, 206, 0.92)

    elif name == "angry":
        # Intense tilted eyes clipped under fierce flat slanted lids
        for side, cx in ((-1, lx), (1, rx_e)):
            mask = Image.new("L", (w, w), 0)
            poly = _scale_pts(
                [(cx - 42, ey - 10 + (16 if side == 1 else -6)), (cx + 42, ey - 10 + (-6 if side == 1 else 16)), (cx + 38, ey + 34), (cx - 38, ey + 34)],
                s,
            )
            ImageDraw.Draw(mask).polygon(poly, fill=255)
            layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.ellipse((px(cx - 40), px(ey - 22), px(cx + 40), px(ey + 36)), fill=WHITE)
            ld.ellipse((px(cx - 17 - side * 4), px(ey - 12), px(cx + 17 - side * 4), px(ey + 24)), fill=INK)
            ld.ellipse((px(cx - 8 - side * 4), px(ey - 6), px(cx + 1 - side * 4), px(ey + 3)), fill=AMBER)
            ld.ellipse((px(cx - 12 - side * 4), px(ey - 10), px(cx - 4 - side * 4), px(ey - 2)), fill=WHITE)
            img.alpha_composite(Image.composite(layer, Image.new("RGBA", (w, w), (0, 0, 0, 0)), mask))
            _pil_stamp_closed(draw, poly, px(9.0), INK)

        brow((112, 134), (168, 166), (226, 188), 19.0)
        brow((400, 134), (344, 166), (286, 188), 19.0)

        # Clenched snarling gritted teeth trapezoid
        mouth = _scale_pts([(174, 326), (338, 326), (322, 386), (190, 386)], s)
        teeth = [_scale_pts([(176, 326), (336, 326), (324, 386), (188, 386)], s)]
        lines = [
            (pt(180, 356), pt(332, 356), px(6.0)),
            (pt(214, 326), pt(218, 386), px(5.5)),
            (pt(256, 326), pt(256, 386), px(5.5)),
            (pt(298, 326), pt(294, 386), px(5.5)),
        ]
        _pil_clipped_mouth(img, mouth, px(12.0), fill_color=TEETH, teeth_polys=teeth, teeth_lines=lines)

    elif name == "smug":
        brow((124, 166), (170, 160), (214, 174), 15.0)
        brow((298, 152), (344, 118), (392, 138), 15.0)
        # Half-lidded sly eyes
        for cx, lid_l, lid_r in ((lx, 206, 214), (rx_e, 214, 200)):
            mask = Image.new("L", (w, w), 0)
            lid_poly = _scale_pts([(cx - 44, lid_l), (cx + 44, lid_r), (cx + 44, 266), (cx - 44, 266)], s)
            ImageDraw.Draw(mask).polygon(lid_poly, fill=255)
            layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.ellipse((px(cx - 38), px(ey - 28), px(cx + 38), px(ey + 34)), fill=WHITE)
            ld.ellipse((px(cx + 4 - 16), px(ey + 4 - 18), px(cx + 4 + 16), px(ey + 4 + 18)), fill=INK)
            ld.ellipse((px(cx - 2 - 5), px(ey - 5 - 5), px(cx - 2 + 5), px(ey - 5 + 5)), fill=WHITE)
            img.alpha_composite(Image.composite(layer, Image.new("RGBA", (w, w), (0, 0, 0, 0)), mask))
            _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((cx - 40, lid_l), (cx, (lid_l + lid_r) * 0.5 - 3), (cx + 40, lid_r), 24), s), px(12.0), INK)
            _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((cx - 34, ey + 20), (cx, ey + 38), (cx + 34, ey + 20), 24), s), px(7.0), INK)

        # Asymmetric smirk + cheek dimple
        _pil_stamp_stroke(draw, _scale_pts(_cubic_bezier((198, 344), (254, 358), (308, 346), (344, 304), 40), s), px(14.0), INK)
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((342, 294), (355, 306), (352, 319), 16), s), px(9.5), INK)

    elif name == "laugh":
        blush(124, 276, 36, 18)
        blush(388, 276, 36, 18)
        brow((124, 134), (170, 108), (212, 132), 14.5)
        brow((300, 132), (342, 108), (388, 134), 14.5)
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((126, 232), (172, 164), (218, 232), 36), s), px(18.0), INK)
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((294, 232), (340, 164), (386, 232), 36), s), px(18.0), INK)
        # Tiny happy tear flicks on outer corners
        for sx, dx in ((110, -1), (402, 1)):
            td = _scale_pts(_ellipse_pts(sx, 236, 10, 7, 24), s)
            del td
            draw.ellipse((px(sx - 10), px(228), px(sx + 10), px(244)), fill=TEAR)
            _pil_stamp_closed(draw, _scale_pts(_ellipse_pts(sx, 236, 10, 8, 24), s), px(3.0), INK)
            del dx
        mouth = _scale_pts(_round_mouth_d_pts(256, 296, 98, 108, top_dip=10), s)
        teeth = [_scale_pts([(156, 292), (356, 292), (344, 326), (168, 326)], s)]
        tongue = [
            (px(194), px(348), px(318), px(424), TONGUE),
            (px(214), px(362), px(286), px(398), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(13.0), teeth_polys=teeth, tongue_ellipses=tongue)

    elif name == "dumb":
        # Mismatched goofy brows
        brow((126, 118), (172, 102), (214, 134), 14.0)
        brow((296, 170), (344, 152), (388, 140), 15.0)
        # Walleyed / mismatched sizes looking opposite directions
        sclera_eye(164, 214, 48, 50, 12, 13, -17, -4, rim=9.5)
        sclera_eye(348, 228, 36, 36, 10, 11, 12, 10, rim=9.5)
        # Goofy lopsided open mouth with single front tooth & drooping tongue
        mouth = _scale_pts(
            _cubic_bezier((178, 316), (222, 304), (304, 330), (342, 314), 24)
            + _cubic_bezier((342, 314), (356, 392), (212, 412), (178, 316), 34)[1:-1],
            s,
        )
        teeth = [_scale_pts([(236, 314), (268, 318), (266, 346), (234, 342)], s)]
        tongue = [
            (px(236), px(344), px(338), px(416), TONGUE),
            (px(254), px(356), px(316), px(394), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(12.0), teeth_polys=teeth, tongue_ellipses=tongue)

    elif name == "confused":
        # One sky-high arched brow, one puzzled down brow
        brow((122, 128), (168, 86), (214, 124), 15.0)
        brow((294, 152), (340, 172), (388, 160), 15.5)
        sclera_eye(lx, ey, 40, 44, 13, 15, 10, -8, rim=9.5)
        sclera_eye(rx_e, ey + 6, 32, 34, 12, 13, 8, -4, rim=9.5)
        # Wobbly squiggle mouth
        pts = _cubic_bezier((178, 346), (214, 314), (242, 374), (276, 336), 30) + _cubic_bezier((276, 336), (304, 306), (324, 356), (344, 332), 20)[1:]
        _pil_stamp_stroke(draw, _scale_pts(pts, s), px(13.5), INK)
        sweat_drop(424, 214, 0.95)

    elif name == "deadpan":
        brow((126, 172), (172, 172), (216, 172), 16.0)
        brow((296, 172), (340, 172), (386, 172), 16.0)
        # Flat heavy-lidded unimpressed half-eyes
        for cx in (lx, rx_e):
            mask = Image.new("L", (w, w), 0)
            ImageDraw.Draw(mask).rectangle((px(cx - 42), px(ey - 2), px(cx + 42), px(ey + 40)), fill=255)
            layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.ellipse((px(cx - 34), px(ey - 28), px(cx + 34), px(ey + 30)), fill=WHITE)
            ld.ellipse((px(cx - 14), px(ey - 8), px(cx + 14), px(ey + 20)), fill=INK)
            ld.ellipse((px(cx - 8), px(ey + 1), px(cx - 1), px(ey + 8)), fill=WHITE)
            img.alpha_composite(Image.composite(layer, Image.new("RGBA", (w, w), (0, 0, 0, 0)), mask))
            _pil_stamp_stroke(draw, [pt(cx - 40, ey - 2), pt(cx + 40, ey - 2)], px(13.0), INK)
            _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((cx - 30, ey + 20), (cx, ey + 34), (cx + 30, ey + 20), 20), s), px(7.0), INK)
        _pil_stamp_stroke(draw, [pt(204, 344), pt(308, 344)], px(14.0), INK)

    elif name == "cry":
        brow((118, 152), (168, 134), (214, 108), 16.0)
        brow((394, 152), (344, 134), (298, 108), 16.0)
        # Overflowing cyan tear waterfalls behind closed squeezed eyes
        for cx in (lx, rx_e):
            draw.rounded_rectangle((px(cx - 26), px(218), px(cx + 26), px(454)), radius=px(20), fill=TEAR)
            draw.rounded_rectangle((px(cx - 12), px(226), px(cx - 3), px(432)), radius=px(5), fill=TEAR_HI)
            draw.rounded_rectangle((px(cx + 8), px(262), px(cx + 15), px(406)), radius=px(4), fill=TEAR_HI)
            _pil_stamp_stroke(draw, [pt(cx - 26, 224), pt(cx - 26, 444)], px(5.0), (28, 118, 186, 235))
            _pil_stamp_stroke(draw, [pt(cx + 26, 224), pt(cx + 26, 444)], px(5.0), (28, 118, 186, 235))
        # Squeezed > < crying eyes
        _pil_stamp_stroke(draw, [pt(130, 192), pt(208, 218), pt(130, 244)], px(18.0), INK)
        _pil_stamp_stroke(draw, [pt(382, 192), pt(304, 218), pt(382, 244)], px(18.0), INK)
        # Wide wailing mouth
        mouth = _scale_pts(
            _cubic_bezier((198, 304), (228, 288), (284, 288), (314, 304), 24)
            + _cubic_bezier((314, 304), (354, 386), (344, 412), (256, 408), 24)[1:]
            + _cubic_bezier((256, 408), (168, 412), (158, 386), (198, 304), 24)[1:-1],
            s,
        )
        teeth = [_scale_pts([(192, 290), (320, 290), (316, 316), (196, 316)], s)]
        tongue = [
            (px(198), px(360), px(314), px(432), TONGUE),
            (px(218), px(374), px(280), px(404), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(12.5), teeth_polys=teeth, tongue_ellipses=tongue)

    elif name == "evil_grin":
        brow((112, 128), (168, 166), (228, 184), 19.0)
        brow((400, 128), (344, 166), (284, 184), 19.0)
        # Narrowed wicked amber-glint eyes
        for side, cx in ((-1, lx), (1, rx_e)):
            poly = _scale_pts(
                [(cx - 42, ey - 10 + (18 if side == 1 else -4)), (cx + 42, ey - 10 + (-4 if side == 1 else 18)), (cx + 34, ey + 24), (cx - 34, ey + 24)],
                s,
            )
            mask = Image.new("L", (w, w), 0)
            ImageDraw.Draw(mask).polygon(poly, fill=255)
            layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            ld.polygon(poly, fill=(255, 246, 200, 255))
            ld.ellipse((px(cx - 12 - side * 5), px(ey - 8), px(cx + 12 - side * 5), px(ey + 20)), fill=INK)
            ld.ellipse((px(cx - 5 - side * 5), px(ey - 2), px(cx + 5 - side * 5), px(ey + 8)), fill=GOLD)
            img.alpha_composite(Image.composite(layer, Image.new("RGBA", (w, w), (0, 0, 0, 0)), mask))
            _pil_stamp_closed(draw, poly, px(9.5), INK)

        # Wide crescent grin filled with sharp zigzag cartoon teeth
        mouth = _scale_pts(
            _quad_bezier((132, 294), (256, 356), (380, 294), 30)
            + _cubic_bezier((380, 294), (358, 418), (154, 418), (132, 294), 36)[1:-1],
            s,
        )
        # Clipped sharp teeth polygon + divider seams
        teeth_top = _scale_pts([(132, 286), (380, 286), (366, 350), (336, 330), (308, 358), (282, 332), (256, 362), (230, 332), (204, 358), (176, 330), (146, 350)], s)
        teeth_bot = _scale_pts([(142, 412), (370, 412), (354, 366), (326, 386), (296, 358), (270, 384), (256, 364), (242, 384), (216, 358), (186, 386), (158, 366)], s)
        _pil_clipped_mouth(img, mouth, px(12.5), fill_color=MOUTH_BG, teeth_polys=[teeth_top, teeth_bot])

    elif name == "mindblown":
        brow((112, 108), (168, 70), (218, 100), 15.0)
        brow((294, 100), (344, 70), (400, 108), 15.0)
        # Giant electric glowing cyan/gold concentric burst eyes with star pupils
        for cx in (lx, rx_e):
            sclera_eye(cx, 206, 52, 54, 34, 34, 0, 0, rim=10.5, pcol=CYAN, shine=False)
            draw.ellipse((px(cx - 24), px(206 - 24), px(cx + 24), px(206 + 24)), fill=INK)
            sp = _scale_pts(_star_pts(cx, 206, 20, 7, spikes=4, rot_rad=math.pi / 8), s)
            draw.polygon(sp, fill=GOLD)
            draw.ellipse((px(cx - 6), px(200), px(cx + 6), px(212)), fill=WHITE)
        # Massive jaw-drop mouth
        mouth = _scale_pts(_ellipse_pts(256, 362, 58, 74, 64), s)
        teeth = [_scale_pts([(200, 286), (312, 286), (306, 316), (206, 316)], s)]
        tongue = [
            (px(206), px(390), px(306), px(454), TONGUE),
            (px(222), px(400), px(276), px(432), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(13.0), teeth_polys=teeth, tongue_ellipses=tongue)
        # Crisp sparkles flanking cheeks (safe under hair & cap)
        sparkle(76, 232, 26, GOLD, rot=0.18)
        sparkle(436, 224, 28, CYAN, rot=-0.12)
        sparkle(96, 318, 16, WHITE, rot=0.35)
        sparkle(418, 322, 16, GOLD, rot=0.22)

    elif name == "wink":
        blush(118, 274, 32, 16)
        blush(394, 274, 32, 16)
        brow((126, 152), (172, 134), (212, 148), 14.0)
        brow((298, 148), (344, 118), (390, 136), 14.5)
        eye_oval(lx, ey, 26, 38)
        # Cheeky happy wink curve on viewer's right
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((296, 228), (342, 174), (386, 228), 32), s), px(18.0), INK)
        # Bright playful smirk
        _pil_stamp_stroke(draw, _scale_pts(_cubic_bezier((188, 336), (244, 368), (308, 356), (342, 308), 40), s), px(14.5), INK)
        _pil_stamp_stroke(draw, _scale_pts(_quad_bezier((340, 298), (352, 308), (350, 322), 16), s), px(9.5), INK)
        sparkle(426, 184, 22, GOLD, rot=0.1)

    elif name == "talk_open":
        brow((128, 138), (172, 122), (212, 134), 13.5)
        brow((300, 134), (340, 122), (384, 138), 13.5)
        eye_oval(lx, ey, 23, 35)
        eye_oval(rx_e, ey, 23, 35)
        mouth = _scale_pts(_ellipse_pts(256, 352, 54, 52, 64), s)
        teeth = [_scale_pts([(204, 298), (308, 298), (300, 322), (212, 322)], s)]
        tongue = [
            (px(214), px(366), px(298), px(424), TONGUE),
            (px(230), px(376), px(274), px(404), TONGUE_HI),
        ]
        _pil_clipped_mouth(img, mouth, px(12.5), teeth_polys=teeth, tongue_ellipses=tongue)

    elif name == "talk_mid":
        brow((128, 144), (172, 130), (212, 142), 13.5)
        brow((300, 142), (340, 130), (384, 144), 13.5)
        eye_oval(lx, ey, 23, 35)
        eye_oval(rx_e, ey, 23, 35)
        mouth = _scale_pts(_ellipse_pts(256, 344, 46, 25, 56), s)
        teeth = [_scale_pts([(212, 316), (300, 316), (294, 333), (218, 333)], s)]
        tongue = [(px(222), px(348), px(290), px(384), TONGUE)]
        _pil_clipped_mouth(img, mouth, px(12.0), teeth_polys=teeth, tongue_ellipses=tongue)

    else:
        raise ValueError(f"Unknown expression name: {name!r}")

    return _pil_downsample_rgba(img, out_size)


# ---------------------------------------------------------------------------
# Pure-Python stdlib anti-aliased SDF fallback renderer
# ---------------------------------------------------------------------------

def _point_in_poly(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _dist_to_segment(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    vx = x1 - x0
    vy = y1 - y0
    l2 = vx * vx + vy * vy
    if l2 <= 1e-9:
        return math.hypot(px - x0, py - y0)
    t = ((px - x0) * vx + (py - y0) * vy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))


class _SDFCanvas:
    """Compact bounding-box anti-aliased RGBA canvas using pure Python stdlib."""

    def __init__(self, size: int = CANVAS_SIZE) -> None:
        self.size = size
        self.buf = bytearray(size * size * 4)

    def _blend(self, idx: int, r: int, g: int, b: int, alpha_01: float) -> None:
        if alpha_01 <= 0.002:
            return
        if alpha_01 > 1.0:
            alpha_01 = 1.0
        da = self.buf[idx + 3] / 255.0
        oa = alpha_01 + da * (1.0 - alpha_01)
        if oa <= 1e-6:
            return
        inv = 1.0 / oa
        dr = self.buf[idx]
        dg = self.buf[idx + 1]
        db = self.buf[idx + 2]
        self.buf[idx] = int(min(255, max(0, round((r * alpha_01 + dr * da * (1.0 - alpha_01)) * inv))))
        self.buf[idx + 1] = int(min(255, max(0, round((g * alpha_01 + dg * da * (1.0 - alpha_01)) * inv))))
        self.buf[idx + 2] = int(min(255, max(0, round((b * alpha_01 + db * da * (1.0 - alpha_01)) * inv))))
        self.buf[idx + 3] = int(min(255, max(0, round(oa * 255.0))))

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, color: tuple[int, int, int, int]) -> None:
        r, g, b, ca = color
        a_scale = ca / 255.0
        x0 = max(0, int(math.floor(cx - rx - 2)))
        x1 = min(self.size - 1, int(math.ceil(cx + rx + 2)))
        y0 = max(0, int(math.floor(cy - ry - 2)))
        y1 = min(self.size - 1, int(math.ceil(cy + ry + 2)))
        avg_r = max(1.0, (rx + ry) * 0.5)
        for y in range(y0, y1 + 1):
            ny = (y + 0.5 - cy) / ry
            row = y * self.size
            for x in range(x0, x1 + 1):
                nx = (x + 0.5 - cx) / rx
                d = (math.hypot(nx, ny) - 1.0) * avg_r
                cov = max(0.0, min(1.0, 0.5 - d))
                if cov > 0.0:
                    self._blend((row + x) * 4, r, g, b, cov * a_scale)

    def stroke(self, pts: Sequence[tuple[float, float]], width: float, color: tuple[int, int, int, int], closed: bool = False) -> None:
        if len(pts) < 2:
            return
        segs = list(zip(pts[:-1], pts[1:]))
        if closed:
            segs.append((pts[-1], pts[0]))
        half = width * 0.5
        r, g, b, ca = color
        a_scale = ca / 255.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(math.floor(min(xs) - half - 2)))
        x1 = min(self.size - 1, int(math.ceil(max(xs) + half + 2)))
        y0 = max(0, int(math.floor(min(ys) - half - 2)))
        y1 = min(self.size - 1, int(math.ceil(max(ys) + half + 2)))
        for y in range(y0, y1 + 1):
            py = y + 0.5
            row = y * self.size
            for x in range(x0, x1 + 1):
                px = x + 0.5
                min_d = 1e9
                for (ax, ay), (bx, by) in segs:
                    d = _dist_to_segment(px, py, ax, ay, bx, by)
                    if d < min_d:
                        min_d = d
                cov = max(0.0, min(1.0, half + 0.5 - min_d))
                if cov > 0.0:
                    self._blend((row + x) * 4, r, g, b, cov * a_scale)

    def rect(self, x0: float, y0: float, x1: float, y1: float, color: tuple[int, int, int, int]) -> None:
        self.polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], color)

    def polygon(self, poly: Sequence[tuple[float, float]], color: tuple[int, int, int, int]) -> None:
        if len(poly) < 3:
            return
        segs = list(zip(poly, poly[1:] + poly[:1]))
        r, g, b, ca = color
        a_scale = ca / 255.0
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        bx0 = max(0, int(math.floor(min(xs) - 2)))
        bx1 = min(self.size - 1, int(math.ceil(max(xs) + 2)))
        by0 = max(0, int(math.floor(min(ys) - 2)))
        by1 = min(self.size - 1, int(math.ceil(max(ys) + 2)))
        for y in range(by0, by1 + 1):
            py = y + 0.5
            row = y * self.size
            for x in range(bx0, bx1 + 1):
                px = x + 0.5
                inside = _point_in_poly(px, py, poly)
                min_d = 1e9
                for (ax, ay), (bx, by) in segs:
                    d = _dist_to_segment(px, py, ax, ay, bx, by)
                    if d < min_d:
                        min_d = d
                sdf = -min_d if inside else min_d
                cov = max(0.0, min(1.0, 0.5 - sdf))
                if cov > 0.0:
                    self._blend((row + x) * 4, r, g, b, cov * a_scale)

    def apply_mask_from(self, src: "_SDFCanvas", mask_canvas: "_SDFCanvas") -> None:
        buf = self.buf
        sbuf = src.buf
        mbuf = mask_canvas.buf
        for i in range(0, len(buf), 4):
            ma = mbuf[i + 3] / 255.0
            if ma <= 0.002:
                continue
            sa = (sbuf[i + 3] / 255.0) * ma
            if sa <= 0.002:
                continue
            da = buf[i + 3] / 255.0
            oa = sa + da * (1.0 - sa)
            inv = 1.0 / oa
            buf[i] = int(min(255, max(0, round((sbuf[i] * sa + buf[i] * da * (1.0 - sa)) * inv))))
            buf[i + 1] = int(min(255, max(0, round((sbuf[i + 1] * sa + buf[i + 1] * da * (1.0 - sa)) * inv))))
            buf[i + 2] = int(min(255, max(0, round((sbuf[i + 2] * sa + buf[i + 2] * da * (1.0 - sa)) * inv))))
            buf[i + 3] = int(min(255, max(0, round(oa * 255.0))))


def _fallback_render_expression(name: str, out_size: int = CANVAS_SIZE) -> bytes:
    """Anti-aliased pure-Python stdlib fallback covering all 14 expressions."""
    c = _SDFCanvas(out_size)
    sc = out_size / 512.0

    def p(x: float, y: float) -> tuple[float, float]:
        return (x * sc, y * sc)

    def pts(seq: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * sc, y * sc) for x, y in seq]

    def eye_oval(cx: float, cy: float, rx: float, ry: float) -> None:
        c.ellipse(cx * sc, cy * sc, rx * sc, ry * sc, INK)
        sr = max(4.5, min(rx, ry) * 0.30)
        c.ellipse((cx - rx * 0.28) * sc, (cy - ry * 0.32) * sc, sr * sc, sr * sc, WHITE)

    def sclera_eye(cx: float, cy: float, rx: float, ry: float, prx: float, pry: float, ox=0.0, oy=0.0, pcol=INK, shine=True) -> None:
        mc = _SDFCanvas(out_size)
        mc.ellipse(cx * sc, cy * sc, rx * sc, ry * sc, WHITE)
        lay = _SDFCanvas(out_size)
        lay.ellipse(cx * sc, cy * sc, rx * sc, ry * sc, WHITE)
        lay.ellipse((cx + ox) * sc, (cy + oy) * sc, prx * sc, pry * sc, pcol)
        if shine:
            sr = max(3.5, min(prx, pry) * 0.38)
            lay.ellipse((cx + ox - prx * 0.32) * sc, (cy + oy - pry * 0.32) * sc, sr * sc, sr * sc, WHITE)
        c.apply_mask_from(lay, mc)
        c.stroke(pts(_ellipse_pts(cx, cy, rx, ry, 40)), 9.5 * sc, INK, closed=True)

    def clipped_mouth(poly_512, rim=12.0, bg=MOUTH_BG, teeth=(), tlines=(), tongues=()):
        poly = pts(poly_512)
        mc = _SDFCanvas(out_size)
        mc.polygon(poly, WHITE)
        lay = _SDFCanvas(out_size)
        lay.polygon(poly, bg)
        for tx, ty, trx, try_, tcol in tongues:
            lay.ellipse(tx * sc, ty * sc, trx * sc, try_ * sc, tcol)
        for tp in teeth:
            lay.polygon(pts(tp), TEETH)
        for a, b, lw in tlines:
            lay.stroke([p(*a), p(*b)], lw * sc, INK)
        c.apply_mask_from(lay, mc)
        c.stroke(poly, rim * sc, INK, closed=True)

    def brow(p0, p1, p2, lw=15.0):
        c.stroke(pts(_quad_bezier(p0, p1, p2, 20)), lw * sc, INK)

    def sweat(cx, cy, scale=1.0):
        poly = _cubic_bezier((cx, cy - 26 * scale), (cx + 22 * scale, cy + 4 * scale), (cx + 18 * scale, cy + 24 * scale), (cx, cy + 24 * scale), 12) + _cubic_bezier((cx, cy + 24 * scale), (cx - 18 * scale, cy + 24 * scale), (cx - 22 * scale, cy + 4 * scale), (cx, cy - 26 * scale), 12)[1:-1]
        c.polygon(pts(poly), SWEAT)
        c.stroke(pts(poly), 4.5 * scale * sc, INK, closed=True)

    lx, rx_e, ey = 172.0, 340.0, 216.0

    if name == "neutral":
        brow((134, 152), (172, 140), (208, 149), 13.0)
        brow((304, 149), (340, 140), (378, 152), 13.0)
        eye_oval(lx, ey, 22, 34)
        eye_oval(rx_e, ey, 22, 34)
        c.stroke(pts(_quad_bezier((198, 314), (256, 366), (314, 314), 24)), 14.5 * sc, INK)

    elif name == "shock":
        brow((124, 118), (170, 92), (214, 112), 15.0)
        brow((298, 112), (342, 92), (388, 118), 15.0)
        sclera_eye(lx, ey, 44, 52, 10, 12, 0, 2)
        sclera_eye(rx_e, ey, 44, 52, 10, 12, 0, 2)
        clipped_mouth(_ellipse_pts(256, 356, 48, 66, 36), 12.0, teeth=[[(212, 290), (300, 290), (294, 314), (218, 314)]], tongues=[(256, 412, 42, 30, TONGUE)])
        sweat(426, 206, 0.92)

    elif name == "angry":
        for side, cx in ((-1, lx), (1, rx_e)):
            poly = [(cx - 42, ey - 10 + (16 if side == 1 else -6)), (cx + 42, ey - 10 + (-6 if side == 1 else 16)), (cx + 38, ey + 34), (cx - 38, ey + 34)]
            mc = _SDFCanvas(out_size)
            mc.polygon(pts(poly), WHITE)
            lay = _SDFCanvas(out_size)
            lay.ellipse(cx * sc, (ey + 6) * sc, 40 * sc, 30 * sc, WHITE)
            lay.ellipse((cx - side * 4) * sc, (ey + 6) * sc, 17 * sc, 18 * sc, INK)
            lay.ellipse((cx - side * 4 - 4) * sc, (ey - 2) * sc, 4 * sc, 4 * sc, WHITE)
            c.apply_mask_from(lay, mc)
            c.stroke(pts(poly), 9.0 * sc, INK, closed=True)
        brow((112, 134), (168, 166), (226, 188), 19.0)
        brow((400, 134), (344, 166), (286, 188), 19.0)
        clipped_mouth(
            [(174, 326), (338, 326), (322, 386), (190, 386)],
            12.0,
            bg=TEETH,
            tlines=[((180, 356), (332, 356), 6.0), ((214, 326), (218, 386), 5.5), ((256, 326), (256, 386), 5.5), ((298, 326), (294, 386), 5.5)],
        )

    elif name == "smug":
        brow((124, 166), (170, 160), (214, 174), 15.0)
        brow((298, 152), (344, 118), (392, 138), 15.0)
        for cx, ll, lr in ((lx, 206, 214), (rx_e, 214, 200)):
            mc = _SDFCanvas(out_size)
            mc.polygon(pts([(cx - 44, ll), (cx + 44, lr), (cx + 44, 266), (cx - 44, 266)]), WHITE)
            lay = _SDFCanvas(out_size)
            lay.ellipse(cx * sc, (ey + 3) * sc, 38 * sc, 31 * sc, WHITE)
            lay.ellipse((cx + 4) * sc, (ey + 4) * sc, 16 * sc, 18 * sc, INK)
            lay.ellipse((cx - 2) * sc, (ey - 5) * sc, 5 * sc, 5 * sc, WHITE)
            c.apply_mask_from(lay, mc)
            c.stroke(pts([(cx - 40, ll), (cx + 40, lr)]), 12.0 * sc, INK)
            c.stroke(pts(_quad_bezier((cx - 34, ey + 20), (cx, ey + 38), (cx + 34, ey + 20), 16)), 7.0 * sc, INK)
        c.stroke(pts(_cubic_bezier((198, 344), (254, 358), (308, 346), (344, 304), 24)), 14.0 * sc, INK)

    elif name == "laugh":
        c.ellipse(124 * sc, 276 * sc, 36 * sc, 18 * sc, BLUSH)
        c.ellipse(388 * sc, 276 * sc, 36 * sc, 18 * sc, BLUSH)
        brow((124, 134), (170, 108), (212, 132), 14.5)
        brow((300, 132), (342, 108), (388, 134), 14.5)
        c.stroke(pts(_quad_bezier((126, 232), (172, 164), (218, 232), 20)), 18.0 * sc, INK)
        c.stroke(pts(_quad_bezier((294, 232), (340, 164), (386, 232), 20)), 18.0 * sc, INK)
        clipped_mouth(_round_mouth_d_pts(256, 296, 98, 108, 10), 13.0, teeth=[[(156, 292), (356, 292), (344, 326), (168, 326)]], tongues=[(256, 386, 62, 38, TONGUE)])

    elif name == "dumb":
        brow((126, 118), (172, 102), (214, 134), 14.0)
        brow((296, 170), (344, 152), (388, 140), 15.0)
        sclera_eye(164, 214, 48, 50, 12, 13, -17, -4)
        sclera_eye(348, 228, 36, 36, 10, 11, 12, 10)
        mouth = _cubic_bezier((178, 316), (222, 304), (304, 330), (342, 314), 14) + _cubic_bezier((342, 314), (356, 392), (212, 412), (178, 316), 20)[1:-1]
        clipped_mouth(mouth, 12.0, teeth=[[(236, 314), (268, 318), (266, 346), (234, 342)]], tongues=[(286, 380, 48, 34, TONGUE)])

    elif name == "confused":
        brow((122, 128), (168, 86), (214, 124), 15.0)
        brow((294, 152), (340, 172), (388, 160), 15.5)
        sclera_eye(lx, ey, 40, 44, 13, 15, 10, -8)
        sclera_eye(rx_e, ey + 6, 32, 34, 12, 13, 8, -4)
        sq = _cubic_bezier((178, 346), (214, 314), (242, 374), (276, 336), 18) + _cubic_bezier((276, 336), (304, 306), (324, 356), (344, 332), 14)[1:]
        c.stroke(pts(sq), 13.5 * sc, INK)
        sweat(424, 214, 0.95)

    elif name == "deadpan":
        brow((126, 172), (172, 172), (216, 172), 16.0)
        brow((296, 172), (340, 172), (386, 172), 16.0)
        for cx in (lx, rx_e):
            mc = _SDFCanvas(out_size)
            mc.rect((cx - 42) * sc, (ey - 2) * sc, (cx + 42) * sc, (ey + 40) * sc, WHITE)
            lay = _SDFCanvas(out_size)
            lay.ellipse(cx * sc, (ey + 1) * sc, 34 * sc, 29 * sc, WHITE)
            lay.ellipse(cx * sc, (ey + 6) * sc, 14 * sc, 14 * sc, INK)
            c.apply_mask_from(lay, mc)
            c.stroke([p(cx - 40, ey - 2), p(cx + 40, ey - 2)], 13.0 * sc, INK)
            c.stroke(pts(_quad_bezier((cx - 30, ey + 20), (cx, ey + 34), (cx + 30, ey + 20), 16)), 7.0 * sc, INK)
        c.stroke([p(204, 344), p(308, 344)], 14.0 * sc, INK)

    elif name == "cry":
        brow((118, 152), (168, 134), (214, 108), 16.0)
        brow((394, 152), (344, 134), (298, 108), 16.0)
        for cx in (lx, rx_e):
            c.rect((cx - 26) * sc, 218 * sc, (cx + 26) * sc, 452 * sc, TEAR)
            c.rect((cx - 12) * sc, 226 * sc, (cx - 3) * sc, 430 * sc, TEAR_HI)
        c.stroke(pts([(130, 192), (208, 218), (130, 244)]), 18.0 * sc, INK)
        c.stroke(pts([(382, 192), (304, 218), (382, 244)]), 18.0 * sc, INK)
        mouth = (
            _cubic_bezier((198, 304), (228, 288), (284, 288), (314, 304), 16)
            + _cubic_bezier((314, 304), (354, 386), (344, 412), (256, 408), 16)[1:]
            + _cubic_bezier((256, 408), (168, 412), (158, 386), (198, 304), 16)[1:-1]
        )
        clipped_mouth(mouth, 12.5, teeth=[[(192, 290), (320, 290), (316, 316), (196, 316)]], tongues=[(256, 396, 58, 36, TONGUE)])

    elif name == "evil_grin":
        brow((112, 128), (168, 166), (228, 184), 19.0)
        brow((400, 128), (344, 166), (284, 184), 19.0)
        for side, cx in ((-1, lx), (1, rx_e)):
            poly = [(cx - 42, ey - 10 + (18 if side == 1 else -4)), (cx + 42, ey - 10 + (-4 if side == 1 else 18)), (cx + 34, ey + 24), (cx - 34, ey + 24)]
            c.polygon(pts(poly), (255, 246, 200, 255))
            c.ellipse((cx - side * 5) * sc, (ey + 6) * sc, 12 * sc, 13 * sc, INK)
            c.ellipse((cx - side * 5) * sc, (ey + 3) * sc, 5 * sc, 5 * sc, GOLD)
            c.stroke(pts(poly), 9.5 * sc, INK, closed=True)
        mouth = _quad_bezier((132, 294), (256, 356), (380, 294), 18) + _cubic_bezier((380, 294), (358, 418), (154, 418), (132, 294), 22)[1:-1]
        t_top = [(132, 286), (380, 286), (366, 350), (336, 330), (308, 358), (282, 332), (256, 362), (230, 332), (204, 358), (176, 330), (146, 350)]
        t_bot = [(142, 412), (370, 412), (354, 366), (326, 386), (296, 358), (270, 384), (256, 364), (242, 384), (216, 358), (186, 386), (158, 366)]
        clipped_mouth(mouth, 12.5, teeth=[t_top, t_bot])

    elif name == "mindblown":
        brow((112, 108), (168, 70), (218, 100), 15.0)
        brow((294, 100), (344, 70), (400, 108), 15.0)
        for cx in (lx, rx_e):
            sclera_eye(cx, 206, 52, 54, 34, 34, pcol=CYAN, shine=False)
            c.ellipse(cx * sc, 206 * sc, 24 * sc, 24 * sc, INK)
            c.polygon(pts(_star_pts(cx, 206, 20, 7, 4, math.pi / 8)), GOLD)
        clipped_mouth(_ellipse_pts(256, 362, 58, 74, 36), 13.0, teeth=[[(200, 286), (312, 286), (306, 316), (206, 316)]], tongues=[(256, 422, 50, 32, TONGUE)])
        for sx, sy, sr, scol, rot in ((76, 232, 26, GOLD, 0.18), (436, 224, 28, CYAN, -0.12)):
            sp = pts(_star_pts(sx, sy, sr, sr * 0.28, 4, rot))
            c.polygon(sp, scol)
            c.stroke(sp, 3.5 * sc, INK, closed=True)

    elif name == "wink":
        c.ellipse(118 * sc, 274 * sc, 32 * sc, 16 * sc, BLUSH)
        c.ellipse(394 * sc, 274 * sc, 32 * sc, 16 * sc, BLUSH)
        brow((126, 152), (172, 134), (212, 148), 14.0)
        brow((298, 148), (344, 118), (390, 136), 14.5)
        eye_oval(lx, ey, 26, 38)
        c.stroke(pts(_quad_bezier((296, 228), (342, 174), (386, 228), 20)), 18.0 * sc, INK)
        c.stroke(pts(_cubic_bezier((188, 336), (244, 368), (308, 356), (342, 308), 24)), 14.5 * sc, INK)
        sp = pts(_star_pts(426, 184, 22, 6, 4, 0.1))
        c.polygon(sp, GOLD)
        c.stroke(sp, 3.5 * sc, INK, closed=True)

    elif name == "talk_open":
        brow((128, 138), (172, 122), (212, 134), 13.5)
        brow((300, 134), (340, 122), (384, 138), 13.5)
        eye_oval(lx, ey, 23, 35)
        eye_oval(rx_e, ey, 23, 35)
        clipped_mouth(_ellipse_pts(256, 352, 54, 52, 36), 12.5, teeth=[[(204, 298), (308, 298), (300, 322), (212, 322)]], tongues=[(256, 395, 42, 29, TONGUE)])

    elif name == "talk_mid":
        brow((128, 144), (172, 130), (212, 142), 13.5)
        brow((300, 142), (340, 130), (384, 144), 13.5)
        eye_oval(lx, ey, 23, 35)
        eye_oval(rx_e, ey, 23, 35)
        clipped_mouth(_ellipse_pts(256, 344, 46, 25, 32), 12.0, teeth=[[(212, 316), (300, 316), (294, 333), (218, 333)]], tongues=[(256, 366, 34, 18, TONGUE)])

    else:
        raise ValueError(f"Unknown expression name: {name!r}")

    return bytes(c.buf)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ensure_expressions(
    output_dir: Path | str,
    names: Iterable[str] = DEFAULT_EXPRESSIONS,
    force: bool = False,
) -> dict[str, Path]:
    """Ensure transparent 512x512 RGBA face decals exist for all requested names.

    Returns mapping ``{expression_name: png_path}``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}

    for name in names:
        if name not in DEFAULT_EXPRESSIONS:
            raise ValueError(f"Unsupported expression {name!r}; expected one of {DEFAULT_EXPRESSIONS}")
        path = out_dir / f"{name}.png"
        if force or not path.exists():
            if HAS_PIL and Image is not None:
                img = _pil_render_expression(name, CANVAS_SIZE)
                img.save(path, format="PNG")
            else:
                rgba = _fallback_render_expression(name, CANVAS_SIZE)
                write_png_rgba(path, CANVAS_SIZE, CANVAS_SIZE, rgba)
        result[name] = path

    return result


def main(argv: Sequence[str] | None = None) -> int:
    global HAS_PIL
    parser = argparse.ArgumentParser(description="Generate procedural 512x512 Roblox face decal PNGs.")
    parser.add_argument("--out-dir", type=Path, default=Path("assets/expressions"))
    parser.add_argument("--force", action="store_true", help="Regenerate PNGs even if they already exist.")
    parser.add_argument("--no-pil", action="store_true", help="Force pure-Python stdlib anti-aliased fallback.")
    args = parser.parse_args(argv)

    prev = HAS_PIL
    if args.no_pil:
        HAS_PIL = False
    try:
        paths = ensure_expressions(args.out_dir, DEFAULT_EXPRESSIONS, force=args.force)
    finally:
        HAS_PIL = prev

    mode = "stdlib-SDF" if args.no_pil or not prev else "Pillow-2x-LANCZOS"
    print(f"Generated/verified {len(paths)} expression PNGs in {args.out_dir} ({mode})")
    for expr, path in paths.items():
        size = path.stat().st_size if path.exists() else 0
        print(f"  - {expr}: {path} ({size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
