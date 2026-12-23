"""Dramatic indoor 'Million-Dollar Vault Game Room' set builder for Blender 5.3+.

Designed for vertical 9:16 Roblox Shorts with clean front (-Y) camera sightlines,
vivid @JakessWorld-style lighting contrast, giant circular beveled Vault Door,
glowing cyan/gold paneled steel floor, overhead industrial trusses, cash & gold
glass showcase, and a hazard-striped shiny RED BUTTON pedestal at (-1.78, 0.35, 0).

Blender 5.3+ safety:
- ZERO Boolean modifiers
- ZERO mesh.use_auto_smooth
- Uses Principled BSDF "Specular IOR Level" (fallback "Specular")
- Converts all sRGB colors to scene-linear RGB via srgb_to_linear()
- Applies WEIGHTED_NORMAL on smooth-shaded beveled boxes
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

from .expressions import write_png_rgba
from .rig_r6 import (
    _add_beveled_box,
    _add_cylinder,
    _add_tube_along_points,
    _add_uv_sphere,
    _finalize_mesh,
    _get_or_load_image,
    _link_obj,
    _set_bsdf_input,
    make_plastic_material,
    srgb_to_linear,
)

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _HAS_PIL = False


# Compact crisp 5x7 uppercase bitmap font (pure-Python stdlib fallback for textures)
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "$": ("00100", "01111", "10100", "01110", "00101", "11110", "00100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
}


# ---------------------------------------------------------------------------
# Procedural textures (Pillow with pure-Python 5x7 bitmap fallback)
# ---------------------------------------------------------------------------

def _blit_pixel(buf: bytearray, w: int, h: int, x: int, y: int, rgba: tuple[int, int, int, int]) -> None:
    if 0 <= x < w and 0 <= y < h:
        idx = (y * w + x) * 4
        buf[idx] = rgba[0]
        buf[idx + 1] = rgba[1]
        buf[idx + 2] = rgba[2]
        buf[idx + 3] = rgba[3]


def _fill_rect(buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, rgba: tuple[int, int, int, int]) -> None:
    cx0, cx1 = max(0, x0), min(w, x1)
    cy0, cy1 = max(0, y0), min(h, y1)
    r, g, b, a = rgba
    for y in range(cy0, cy1):
        row = y * w * 4
        for x in range(cx0, cx1):
            i = row + x * 4
            buf[i] = r
            buf[i + 1] = g
            buf[i + 2] = b
            buf[i + 3] = a


def _draw_bitmap_text(buf: bytearray, w: int, h: int, text: str, cx: int, cy: int, scale: int, rgba: tuple[int, int, int, int], gap: int = 1) -> None:
    chars = text.upper()
    total_w = len(chars) * (5 + gap) * scale - gap * scale
    total_h = 7 * scale
    start_x = cx - total_w // 2
    start_y = cy - total_h // 2
    for ci, ch in enumerate(chars):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        gx = start_x + ci * (5 + gap) * scale
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == "1":
                    _fill_rect(buf, w, h, gx + rx * scale, start_y + ry * scale, gx + (rx + 1) * scale, start_y + (ry + 1) * scale, rgba)


def _ensure_vault_textures(tex_dir: Path) -> dict[str, Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Hazard yellow/black diagonal stripes
    hazard_path = tex_dir / "hazard_stripes.png"
    if not hazard_path.exists():
        w, h = 256, 256
        buf = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                stripe = ((x + y) // 28) % 2 == 0
                col = (248, 200, 26, 255) if stripe else (24, 24, 28, 255)
                _blit_pixel(buf, w, h, x, y, col)
        write_png_rgba(hazard_path, w, h, buf)
    paths["hazard"] = hazard_path

    # 2. Red Button warning plate ("NO!" + "DO NOT PRESS")
    warn_path = tex_dir / "warning_no.png"
    if not warn_path.exists():
        w, h = 512, 384
        if _HAS_PIL and Image is not None and ImageDraw is not None:
            img = Image.new("RGBA", (w, h), (248, 202, 24, 255))
            d = ImageDraw.Draw(img)
            # Bold black hazard border
            d.rectangle((0, 0, w - 1, h - 1), outline=(22, 20, 24, 255), width=26)
            d.rectangle((26, 26, w - 27, h - 27), outline=(220, 28, 32, 255), width=10)
            # Subtle hazard corners
            for bx in range(-h, w + h, 54):
                d.polygon([(bx, 0), (bx + 26, 0), (bx - 2, 26), (bx - 28, 26)], fill=(22, 20, 24, 255))
                d.polygon([(bx, h - 26), (bx + 26, h - 26), (bx - 2, h), (bx - 28, h)], fill=(22, 20, 24, 255))
            # Load crisp bold font if available, else draw bitmap fallback into PIL
            loaded_big = None
            loaded_sm = None
            if ImageFont is not None:
                for fp in (
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                ):
                    if Path(fp).exists():
                        loaded_big = ImageFont.truetype(fp, 178)
                        loaded_sm = ImageFont.truetype(fp, 44)
                        break
            if loaded_big is not None and loaded_sm is not None:
                d.text((w // 2, 168), "NO!", fill=(205, 18, 22, 255), font=loaded_big, anchor="mm", stroke_width=6, stroke_fill=(24, 20, 24, 255))
                d.text((w // 2, 300), "DO NOT PRESS", fill=(20, 18, 22, 255), font=loaded_sm, anchor="mm")
                img.save(warn_path, format="PNG")
            else:
                buf = bytearray(img.tobytes())
                _draw_bitmap_text(buf, w, h, "NO!", w // 2, 165, 22, (205, 18, 22, 255))
                _draw_bitmap_text(buf, w, h, "DO NOT", w // 2, 286, 8, (20, 18, 22, 255))
                write_png_rgba(warn_path, w, h, buf)
        else:
            buf = bytearray(w * h * 4)
            _fill_rect(buf, w, h, 0, 0, w, h, (248, 202, 24, 255))
            _fill_rect(buf, w, h, 0, 0, w, 24, (22, 20, 24, 255))
            _fill_rect(buf, w, h, 0, h - 24, w, h, (22, 20, 24, 255))
            _fill_rect(buf, w, h, 0, 0, 24, h, (22, 20, 24, 255))
            _fill_rect(buf, w, h, w - 24, 0, w, h, (22, 20, 24, 255))
            _fill_rect(buf, w, h, 26, 26, w - 26, 36, (215, 24, 28, 255))
            _fill_rect(buf, w, h, 26, h - 36, w - 26, h - 26, (215, 24, 28, 255))
            _fill_rect(buf, w, h, 26, 26, 36, h - 26, (215, 24, 28, 255))
            _fill_rect(buf, w, h, w - 36, 26, w - 26, h - 26, (215, 24, 28, 255))
            _draw_bitmap_text(buf, w, h, "NO!", w // 2, 165, 22, (205, 18, 22, 255))
            _draw_bitmap_text(buf, w, h, "DO NOT", w // 2, 286, 8, (20, 18, 22, 255))
            write_png_rgba(warn_path, w, h, buf)
    paths["warning_no"] = warn_path

    # 3. Vault marquee sign ("$10,000,000")
    sign_path = tex_dir / "vault_sign.png"
    if not sign_path.exists():
        w, h = 1024, 224
        if _HAS_PIL and Image is not None and ImageDraw is not None:
            img = Image.new("RGBA", (w, h), (10, 22, 34, 255))
            d = ImageDraw.Draw(img)
            d.rectangle((6, 6, w - 7, h - 7), outline=(44, 232, 212, 255), width=12)
            d.rectangle((24, 24, w - 25, h - 25), outline=(252, 200, 56, 255), width=5)
            loaded = None
            if ImageFont is not None:
                for fp in (
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                ):
                    if Path(fp).exists():
                        loaded = ImageFont.truetype(fp, 118)
                        break
            if loaded is not None:
                d.text((w // 2, h // 2 + 4), "$10,000,000", fill=(115, 255, 178, 255), font=loaded, anchor="mm", stroke_width=4, stroke_fill=(12, 42, 36, 255))
                img.save(sign_path, format="PNG")
            else:
                buf = bytearray(img.tobytes())
                _draw_bitmap_text(buf, w, h, "$10,000,000", w // 2, h // 2, 13, (115, 255, 178, 255))
                write_png_rgba(sign_path, w, h, buf)
        else:
            buf = bytearray(w * h * 4)
            _fill_rect(buf, w, h, 0, 0, w, h, (10, 22, 34, 255))
            _fill_rect(buf, w, h, 6, 6, w - 6, 18, (44, 232, 212, 255))
            _fill_rect(buf, w, h, 6, h - 18, w - 6, h - 6, (44, 232, 212, 255))
            _fill_rect(buf, w, h, 6, 6, 18, h - 6, (44, 232, 212, 255))
            _fill_rect(buf, w, h, w - 18, 6, w - 6, h - 6, (44, 232, 212, 255))
            _draw_bitmap_text(buf, w, h, "$10,000,000", w // 2, h // 2, 13, (115, 255, 178, 255))
            write_png_rgba(sign_path, w, h, buf)
    paths["vault_sign"] = sign_path

    # 4. Crisp green cash bill stack texture
    cash_path = tex_dir / "cash_bill.png"
    if not cash_path.exists():
        w, h = 256, 128
        buf = bytearray(w * h * 4)
        _fill_rect(buf, w, h, 0, 0, w, h, (46, 148, 72, 255))
        _fill_rect(buf, w, h, 10, 10, w - 10, h - 10, (124, 198, 132, 255))
        _fill_rect(buf, w, h, 18, 18, w - 18, h - 18, (54, 156, 78, 255))
        _fill_rect(buf, w, h, 98, 26, 158, 102, (162, 218, 156, 255))
        _draw_bitmap_text(buf, w, h, "$", w // 2, h // 2, 8, (24, 92, 42, 255))
        write_png_rgba(cash_path, w, h, buf)
    paths["cash"] = cash_path

    return paths


def _make_image_material(
    name: str,
    image_path: Path,
    roughness: float = 0.36,
    specular: float = 0.45,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    assert nt is not None
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (380, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-260, 0)
    tex.image = _get_or_load_image(image_path)
    tex.extension = "CLIP"
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emission_strength > 0.0:
        em_in = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        links.new(tex.outputs["Color"], bsdf.inputs[em_in])
        _set_bsdf_input(bsdf, ("Emission Strength",), float(emission_strength))
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_bsdf_input(bsdf, ("Roughness",), float(roughness))
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), float(specular))
    return mat


def _make_glass_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    nt = mat.node_tree
    assert nt is not None
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    lin = srgb_to_linear((0.78, 0.94, 1.0))
    _set_bsdf_input(bsdf, ("Base Color",), (*lin, 1.0))
    _set_bsdf_input(bsdf, ("Roughness",), 0.04)
    _set_bsdf_input(bsdf, ("IOR",), 1.45)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.85)
    _set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.85)
    _set_bsdf_input(bsdf, ("Alpha",), 0.16)
    return mat


def _add_textured_plane(
    name: str,
    width: float,
    height: float,
    location: tuple[float, float, float],
    rot_euler: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Plane facing -Y with upright UVs."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    hw, hh = width * 0.5, height * 0.5
    v0 = bm.verts.new((-hw, 0.0, -hh))
    v1 = bm.verts.new((hw, 0.0, -hh))
    v2 = bm.verts.new((hw, 0.0, hh))
    v3 = bm.verts.new((-hw, 0.0, hh))
    face = bm.faces.new((v0, v1, v2, v3))  # normal (+X) x (+Z) = -Y
    for loop, coord in zip(face.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        loop[uv].uv = coord
    return _finalize_mesh(name, bm, mat, location, rot_euler, col, parent, smooth=False)


def _add_ring_mesh(
    name: str,
    r_inner: float,
    r_outer: float,
    depth: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    segments: int = 56,
    rot_euler: tuple[float, float, float] = (math.pi * 0.5, 0.0, 0.0),
    bevel_width: float = 0.015,
    start_ang: float = 0.0,
    end_ang: float = math.pi * 2.0,
) -> bpy.types.Object:
    """Solid cylindrical ring/arc extruded along local Z (zero Booleans!)."""
    full = abs(end_ang - start_ang) >= math.pi * 2.0 - 1e-4
    bm = bmesh.new()
    hz = depth * 0.5
    count = segments if full else segments + 1
    in_b, out_b, in_t, out_t = [], [], [], []
    for i in range(count):
        ang = start_ang + (end_ang - start_ang) * (i / segments)
        ca, sa = math.cos(ang), math.sin(ang)
        in_b.append(bm.verts.new((r_inner * ca, r_inner * sa, -hz)))
        out_b.append(bm.verts.new((r_outer * ca, r_outer * sa, -hz)))
        in_t.append(bm.verts.new((r_inner * ca, r_inner * sa, hz)))
        out_t.append(bm.verts.new((r_outer * ca, r_outer * sa, hz)))

    segs_iter = segments
    for i in range(segs_iter):
        ni = (i + 1) % count
        bm.faces.new((in_t[i], out_t[i], out_t[ni], in_t[ni]))
        bm.faces.new((out_b[i], in_b[i], in_b[ni], out_b[ni]))
        bm.faces.new((out_t[i], out_b[i], out_b[ni], out_t[ni]))
        bm.faces.new((in_b[i], in_t[i], in_t[ni], in_b[ni]))
    if not full:
        bm.faces.new((in_b[0], out_b[0], out_t[0], in_t[0]))
        bm.faces.new((out_b[-1], in_b[-1], in_t[-1], out_t[-1]))

    if bevel_width > 1e-4:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel_width, (r_outer - r_inner) * 0.30, depth * 0.30),
            segments=2,
            profile=0.55,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finalize_mesh(name, bm, mat, location, rot_euler, col, None, smooth=True, weighted_normal=True)


def _aim_object_at(obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    direction = Vector(target) - obj.location
    quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = quat.to_euler("XYZ")


def _add_light(
    name: str,
    light_type: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    color_srgb: Sequence[float],
    energy: float,
    col: bpy.types.Collection,
    size: float = 2.0,
    spot_deg: float = 48.0,
    spot_blend: float = 0.38,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type=light_type)
    ldata.color = srgb_to_linear(color_srgb)
    ldata.energy = float(energy)
    if light_type == "AREA":
        ldata.size = float(size)
    elif light_type == "SPOT":
        ldata.spot_size = math.radians(spot_deg)
        ldata.spot_blend = float(spot_blend)
        ldata.shadow_soft_size = 0.35
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = location
    _aim_object_at(lobj, target)
    return _link_obj(lobj, col)


# ---------------------------------------------------------------------------
# Main Vault Room builder
# ---------------------------------------------------------------------------

def _build_floor(col: bpy.types.Collection, m_floor: bpy.types.Material, m_floor_alt: bpy.types.Material, m_cyan_glow: bpy.types.Material, m_gold_glow: bpy.types.Material) -> None:
    # Dark under-slab catches gaps cleanly
    _add_beveled_box("Vault_Subfloor", (14.4, 14.0, 0.12), (0.0, -1.2, -0.072), m_floor_alt, col, None, bevel_width=0.01, segments=1, weighted_normal=False)

    # Individual beveled dark brushed-steel panels on 1.22m grid -> exact top surface Z = 0.000
    pitch = 1.22
    panel_w = 1.175
    tile_h = 0.024
    for ix in range(-5, 6):
        for iy in range(-6, 5):
            cx = ix * pitch
            cy = iy * pitch
            mat = m_floor if (ix + iy) % 2 == 0 else m_floor_alt
            _add_beveled_box(
                f"Floor_Tile_{ix}_{iy}",
                (panel_w, panel_w, tile_h),
                (cx, cy, -tile_h * 0.5),
                mat,
                col,
                None,
                bevel_width=0.010,
                segments=2,
            )

    # Glowing cyan/gold recessed grid trim channels (flush at Z = -0.004)
    for ix in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -3.5, 3.5):
        gx = ix * pitch
        mat = m_gold_glow if abs(ix) in (1.5, 2.5) else m_cyan_glow
        _add_beveled_box(f"Floor_Glow_X_{ix}", (0.028, 12.6, 0.008), (gx, -1.2, -0.004), mat, col, None, bevel_width=0.002, segments=1, weighted_normal=False)
    for iy in (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5):
        gy = iy * pitch
        mat = m_gold_glow if iy in (0.5, 2.5) else m_cyan_glow
        _add_beveled_box(f"Floor_Glow_Y_{iy}", (11.6, 0.028, 0.008), (0.0, gy, -0.004), mat, col, None, bevel_width=0.002, segments=1, weighted_normal=False)


def _build_walls_and_ceiling(
    col: bpy.types.Collection,
    m_wall: bpy.types.Material,
    m_pilaster: bpy.types.Material,
    m_dark: bpy.types.Material,
    m_cyan_glow: bpy.types.Material,
    m_gold_glow: bpy.types.Material,
) -> None:
    wall_h = 6.4
    # Tall steel back wall flanking the giant circular vault door
    _add_beveled_box("Vault_BackWall", (12.8, 0.45, wall_h), (0.0, 3.92, wall_h * 0.5), m_wall, col, None, bevel_width=0.03, segments=2)
    # Recessed lower & upper armored panel plates on back wall
    for sx in (-1.0, 1.0):
        for iz, pz in enumerate((0.95, 2.55, 4.15, 5.55)):
            _add_beveled_box(f"Back_Panel_{'l' if sx > 0 else 'r'}_{iz}", (2.45, 0.14, 1.38), (sx * 3.65, 3.68, pz), m_pilaster, col, None, bevel_width=0.035, segments=2)
        # Tall vertical steel pilasters + glowing LED accent strips
        _add_beveled_box(f"Back_Pilaster_{'l' if sx > 0 else 'r'}", (0.42, 0.34, wall_h), (sx * 2.38, 3.58, wall_h * 0.5), m_pilaster, col, None, bevel_width=0.03, segments=2)
        glow_mat = m_gold_glow if sx > 0 else m_cyan_glow
        _add_beveled_box(f"Back_LED_{'l' if sx > 0 else 'r'}", (0.065, 0.08, 5.6), (sx * 2.62, 3.56, 3.0), glow_mat, col, None, bevel_width=0.01, segments=1, weighted_normal=False)
        # Angled corner wings sweeping forward like a dramatic curved vault chamber
        for k in range(3):
            ang_abs = math.radians(24.0 + k * 24.0)
            ang = sx * ang_abs
            cx = sx * (4.65 + k * 0.58 - (0.35 if k == 2 else 0.0))
            cy = 3.20 - k * 1.45
            _add_beveled_box(f"Wing_Wall_{'l' if sx > 0 else 'r'}_{k}", (1.95, 0.34, wall_h), (cx, cy, wall_h * 0.5), m_wall, col, None, bevel_width=0.03, segments=2, rot_euler=(0.0, 0.0, -ang))
            nx = -sx * math.sin(ang_abs)
            ny = -math.cos(ang_abs)
            _add_beveled_box(f"Wing_LED_{'l' if sx > 0 else 'r'}_{k}", (0.06, 0.09, 4.9), (cx + nx * 0.21, cy + ny * 0.21, 2.85), glow_mat, col, None, bevel_width=0.01, segments=1, rot_euler=(0.0, 0.0, -ang), weighted_normal=False)

    # Heavy horizontal ceiling bulkhead beam & dark ceiling slab
    _add_beveled_box("Vault_Ceiling", (14.4, 14.0, 0.35), (0.0, -1.2, 6.38), m_dark, col, None, bevel_width=0.02, segments=1, weighted_normal=False)
    _add_beveled_box("Vault_Header_Beam", (11.8, 0.55, 0.58), (0.0, 3.48, 5.88), m_pilaster, col, None, bevel_width=0.04, segments=2)
    _add_beveled_box("Vault_Baseboard", (11.8, 0.28, 0.26), (0.0, 3.62, 0.13), m_dark, col, None, bevel_width=0.025, segments=2)


def _build_vault_door(
    col: bpy.types.Collection,
    m_steel: bpy.types.Material,
    m_dark_steel: bpy.types.Material,
    m_chrome: bpy.types.Material,
    m_brass: bpy.types.Material,
    m_green_glow: bpy.types.Material,
    m_red_glow: bpy.types.Material,
    m_cyan_glow: bpy.types.Material,
    tex_paths: dict[str, Path],
) -> None:
    cy = 3.54
    cz = 2.40

    # Massive outer circular bulkhead frame ring + inner recess collar
    _add_ring_mesh("Vault_Outer_Frame", 1.84, 2.18, 0.42, (0.0, cy, cz), m_dark_steel, col, segments=56, bevel_width=0.03)
    _add_ring_mesh("Vault_Bezel_Frame", 1.74, 1.90, 0.48, (0.0, cy - 0.06, cz), m_steel, col, segments=56, bevel_width=0.02)

    # Glowing green status ring + red armed alert accent segments at top
    _add_ring_mesh("Vault_Status_Ring_Green", 1.69, 1.77, 0.26, (0.0, cy - 0.22, cz), m_green_glow, col, segments=56, bevel_width=0.01)
    _add_ring_mesh("Vault_Status_Arc_Red_L", 1.68, 1.78, 0.29, (0.0, cy - 0.23, cz), m_red_glow, col, segments=16, bevel_width=0.008, start_ang=math.radians(105), end_ang=math.radians(145))
    _add_ring_mesh("Vault_Status_Arc_Red_R", 1.68, 1.78, 0.29, (0.0, cy - 0.23, cz), m_red_glow, col, segments=16, bevel_width=0.008, start_ang=math.radians(35), end_ang=math.radians(75))

    # Giant circular beveled steel door slab + concentric machined step rings
    _add_cylinder("Vault_Door_Slab", 1.66, 1.63, 0.34, (0.0, cy - 0.16, cz), m_steel, col, None, segments=56, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.04, weighted_normal=True)
    _add_cylinder("Vault_Door_InnerPlate", 1.24, 1.18, 0.12, (0.0, cy - 0.34, cz), m_dark_steel, col, None, segments=48, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.025, weighted_normal=True)
    _add_ring_mesh("Vault_Door_ChromeRing", 1.16, 1.26, 0.10, (0.0, cy - 0.36, cz), m_chrome, col, segments=48, bevel_width=0.012)

    # 24 perimeter chrome rivets around outer frame
    for i in range(24):
        ang = 2.0 * math.pi * i / 24.0
        rx = 2.03 * math.cos(ang)
        rz = cz + 2.03 * math.sin(ang)
        _add_cylinder(f"Vault_Rivet_{i}", 0.052, 0.044, 0.09, (rx, cy - 0.22, rz), m_chrome, col, None, segments=6, rot_euler=(math.pi * 0.5, 0.0, ang), bevel_caps=0.008)

    # 8 heavy radial chrome locking bolts
    for i in range(8):
        ang = math.radians(22.5 + i * 45.0)
        bx = 1.46 * math.cos(ang)
        bz = cz + 1.46 * math.sin(ang)
        _add_cylinder(f"Vault_Bolt_{i}", 0.068, 0.068, 0.56, (bx, cy - 0.34, bz), m_chrome, col, None, segments=20, rot_euler=(0.0, math.pi * 0.5 - ang, 0.0), bevel_caps=0.014)
        # Locking collar socket
        sx = 1.18 * math.cos(ang)
        sz = cz + 1.18 * math.sin(ang)
        _add_beveled_box(f"Vault_BoltBlock_{i}", (0.20, 0.14, 0.20), (sx, cy - 0.36, sz), m_dark_steel, col, None, bevel_width=0.02, segments=2, rot_euler=(0.0, -ang, 0.0))

    # Giant central 5-spoke brass/gold handwheel
    wy = cy - 0.50
    _add_cylinder("Vault_Wheel_Shaft", 0.18, 0.16, 0.24, (0.0, cy - 0.43, cz), m_dark_steel, col, None, segments=28, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.02)
    _add_ring_mesh("Vault_Wheel_Rim", 0.59, 0.70, 0.11, (0.0, wy, cz), m_brass, col, segments=48, bevel_width=0.028)
    _add_cylinder("Vault_Wheel_Hub", 0.19, 0.15, 0.16, (0.0, wy - 0.02, cz), m_brass, col, None, segments=28, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.022)
    for i in range(5):
        ang = math.radians(18.0 + i * 72.0)
        sx = 0.35 * math.cos(ang)
        sz = cz + 0.35 * math.sin(ang)
        _add_cylinder(f"Vault_Wheel_Spoke_{i}", 0.044, 0.038, 0.62, (sx, wy, sz), m_brass, col, None, segments=16, rot_euler=(0.0, math.pi * 0.5 - ang, 0.0), bevel_caps=0.008)
        # Outer grip peg
        gx = 0.73 * math.cos(ang)
        gz = cz + 0.73 * math.sin(ang)
        _add_cylinder(f"Vault_Wheel_Grip_{i}", 0.034, 0.028, 0.12, (gx, wy - 0.06, gz), m_chrome, col, None, segments=14, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.008)

    # Dual upper beacon alarm pods flanking door arch
    for sx, bmat, label in ((-1.0, m_red_glow, "L"), (1.0, m_red_glow, "R")):
        _add_beveled_box(f"Vault_BeaconBase_{label}", (0.24, 0.24, 0.10), (sx * 2.15, 3.30, 3.92), m_dark_steel, col, None, bevel_width=0.02, segments=2)
        _add_uv_sphere(f"Vault_BeaconBulb_{label}", 0.10, (sx * 2.15, 3.24, 3.98), bmat, col, None, scale=(1.0, 1.0, 1.15), segments=20, rings=12)

    # Vault marquee "$10,000,000" above arch
    _add_beveled_box("Vault_Sign_Housing", (3.08, 0.18, 0.72), (0.0, 3.38, 4.86), m_dark_steel, col, None, bevel_width=0.03, segments=2)
    m_sign = _make_image_material("Vault_Sign_Mat", tex_paths["vault_sign"], roughness=0.22, specular=0.60, emission_strength=1.15)
    _add_textured_plane("Vault_Sign_Face", 2.94, 0.62, (0.0, 3.285, 4.86), (0.0, 0.0, 0.0), m_sign, col)

    # Digital security keypad beside door (right side)
    _add_beveled_box("Vault_Keypad_Box", (0.34, 0.14, 0.52), (2.42, 3.35, 1.56), m_dark_steel, col, None, bevel_width=0.02, segments=2)
    _add_beveled_box("Vault_Keypad_Screen", (0.24, 0.04, 0.14), (2.42, 3.275, 1.70), m_cyan_glow, col, None, bevel_width=0.005, segments=1, weighted_normal=False)
    for row in range(3):
        for col_i in range(3):
            _add_beveled_box(
                f"Vault_Key_{row}_{col_i}",
                (0.055, 0.035, 0.055),
                (2.34 + col_i * 0.08, 3.275, 1.54 - row * 0.075),
                m_chrome,
                col,
                None,
                bevel_width=0.006,
                segments=1,
            )


def _build_overhead_trusses(col: bpy.types.Collection, m_truss: bpy.types.Material, m_dark: bpy.types.Material, m_cyan_glow: bpy.types.Material, m_warm_glow: bpy.types.Material) -> None:
    for ti, ty in enumerate((-0.55, 1.55)):
        z_bot = 4.92
        z_top = 5.30
        span = 11.2
        # Top & bottom dual chord rails
        for dy in (-0.18, 0.18):
            _add_beveled_box(f"Truss_{ti}_Bot_{dy}", (span, 0.075, 0.075), (0.0, ty + dy, z_bot), m_truss, col, None, bevel_width=0.01, segments=1, weighted_normal=False)
            _add_beveled_box(f"Truss_{ti}_Top_{dy}", (span, 0.075, 0.075), (0.0, ty + dy, z_top), m_truss, col, None, bevel_width=0.01, segments=1, weighted_normal=False)
        # Cross ties & diagonal web struts
        for sx in range(-5, 6):
            x = sx * 0.96
            _add_beveled_box(f"Truss_{ti}_Post_{sx}", (0.055, 0.42, 0.055), (x, ty, z_bot), m_truss, col, None, bevel_width=0.008, segments=1, weighted_normal=False)
            if sx < 5:
                ang = math.radians(24.0 if sx % 2 == 0 else -24.0)
                _add_beveled_box(f"Truss_{ti}_Diag_{sx}", (0.05, 0.05, 0.46), (x + 0.48, ty - 0.18, (z_bot + z_top) * 0.5), m_truss, col, None, bevel_width=0.006, segments=1, rot_euler=(0.0, ang, 0.0), weighted_normal=False)
                _add_beveled_box(f"Truss_{ti}_DiagB_{sx}", (0.05, 0.05, 0.46), (x + 0.48, ty + 0.18, (z_bot + z_top) * 0.5), m_truss, col, None, bevel_width=0.006, segments=1, rot_euler=(0.0, -ang, 0.0), weighted_normal=False)

        # Hanging spotlight fixtures with glowing lenses
        for sx, lx in enumerate((-2.6, 0.0, 2.6)):
            lens_mat = m_warm_glow if sx == 1 else m_cyan_glow
            _add_cylinder(f"Truss_{ti}_SpotCan_{sx}", 0.14, 0.10, 0.24, (lx, ty - 0.06, z_bot - 0.18), m_dark, col, None, segments=18, rot_euler=(math.radians(-22), 0.0, 0.0), bevel_caps=0.015)
            _add_cylinder(f"Truss_{ti}_SpotLens_{sx}", 0.115, 0.115, 0.03, (lx, ty - 0.10, z_bot - 0.29), lens_mat, col, None, segments=18, rot_euler=(math.radians(-22), 0.0, 0.0), bevel_caps=0.004)


def _add_gold_bar(name: str, location: tuple[float, float, float], rot_z: float, m_gold: bpy.types.Material, col: bpy.types.Collection) -> None:
    """Trapezoidal bullion ingot bar."""
    bm = bmesh.new()
    bw, bd = 0.19, 0.095
    tw, td = 0.15, 0.072
    h = 0.055
    v = [
        bm.verts.new((-bw * 0.5, -bd * 0.5, 0.0)),
        bm.verts.new((bw * 0.5, -bd * 0.5, 0.0)),
        bm.verts.new((bw * 0.5, bd * 0.5, 0.0)),
        bm.verts.new((-bw * 0.5, bd * 0.5, 0.0)),
        bm.verts.new((-tw * 0.5, -td * 0.5, h)),
        bm.verts.new((tw * 0.5, -td * 0.5, h)),
        bm.verts.new((tw * 0.5, td * 0.5, h)),
        bm.verts.new((-tw * 0.5, td * 0.5, h)),
    ]
    bm.faces.new((v[3], v[2], v[1], v[0]))
    bm.faces.new((v[4], v[5], v[6], v[7]))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((v[i], v[ni], v[ni + 4], v[i + 4]))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.006, segments=2, profile=0.55, affect="EDGES", clamp_overlap=True)
    _finalize_mesh(name, bm, m_gold, location, (0.0, 0.0, rot_z), col, None, smooth=True, weighted_normal=True)


def _add_cash_stack(name: str, location: tuple[float, float, float], rot_z: float, m_cash: bpy.types.Material, m_band: bpy.types.Material, col: bpy.types.Collection) -> None:
    _add_beveled_box(name, (0.22, 0.105, 0.058), (location[0], location[1], location[2] + 0.029), m_cash, col, None, bevel_width=0.008, segments=2, rot_euler=(0.0, 0.0, rot_z))
    _add_beveled_box(f"{name}_band", (0.048, 0.112, 0.062), (location[0], location[1], location[2] + 0.029), m_band, col, None, bevel_width=0.004, segments=1, rot_euler=(0.0, 0.0, rot_z), weighted_normal=False)


def _build_cash_display(
    col: bpy.types.Collection,
    m_dark_steel: bpy.types.Material,
    m_brass: bpy.types.Material,
    m_gold: bpy.types.Material,
    m_cyan_glow: bpy.types.Material,
    m_band: bpy.types.Material,
    m_glass: bpy.types.Material,
    tex_paths: dict[str, Path],
) -> None:
    m_cash = _make_image_material("Vault_Cash_Mat", tex_paths["cash"], roughness=0.52, specular=0.28)
    cx, cy = 0.0, 1.68

    # Tall sleek pedestal behind center Leo so cash/gold sparkles visibly above his shoulders!
    ped_h = 1.28
    _add_beveled_box("Display_Base_Foot", (1.16, 0.88, 0.12), (cx, cy, 0.06), m_dark_steel, col, None, bevel_width=0.022, segments=2)
    _add_beveled_box("Display_Base_GlowBot", (1.06, 0.78, 0.032), (cx, cy, 0.132), m_cyan_glow, col, None, bevel_width=0.005, segments=1, weighted_normal=False)
    _add_beveled_box("Display_Column", (0.94, 0.68, ped_h - 0.24), (cx, cy, 0.14 + (ped_h - 0.24) * 0.5), m_dark_steel, col, None, bevel_width=0.028, segments=3)
    _add_beveled_box("Display_Top_Glow", (1.00, 0.74, 0.032), (cx, cy, ped_h - 0.08), m_cyan_glow, col, None, bevel_width=0.005, segments=1, weighted_normal=False)
    _add_beveled_box("Display_Deck", (1.08, 0.82, 0.09), (cx, cy, ped_h - 0.02), m_brass, col, None, bevel_width=0.018, segments=2)

    deck_z = ped_h + 0.025
    # Stacked gold bullion pyramid + green cash bundles
    for layer in range(3):
        count = 3 - layer
        for i in range(count):
            bx = cx + (i - (count - 1) * 0.5) * 0.21
            _add_gold_bar(f"Display_Gold_{layer}_{i}", (bx, cy + 0.11, deck_z + layer * 0.055), math.radians(2.0 if i % 2 == 0 else -2.0), m_gold, col)
    for layer in range(4):
        for sx in (-0.24, 0.0, 0.24):
            _add_cash_stack(f"Display_Cash_{layer}_{sx}", (cx + sx, cy - 0.12, deck_z + layer * 0.058), math.radians(3.0 if layer % 2 == 0 else -3.0), m_cash, m_band, col)

    # Crisp glass showcase cube framed with slim metallic corner posts
    case_h = 0.76
    hw, hd = 0.49, 0.36
    # Corner posts
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            _add_beveled_box(f"Display_Post_{sx}_{sy}", (0.032, 0.032, case_h), (cx + sx * hw, cy + sy * hd, deck_z + case_h * 0.5), m_brass, col, None, bevel_width=0.006, segments=1, weighted_normal=False)
    # Top frame rim
    for sy in (-1.0, 1.0):
        _add_beveled_box(f"Display_RimX_{sy}", (hw * 2.0 + 0.032, 0.032, 0.032), (cx, cy + sy * hd, deck_z + case_h), m_brass, col, None, bevel_width=0.006, segments=1, weighted_normal=False)
    for sx in (-1.0, 1.0):
        _add_beveled_box(f"Display_RimY_{sx}", (0.032, hd * 2.0 + 0.032, 0.032), (cx + sx * hw, cy, deck_z + case_h), m_brass, col, None, bevel_width=0.006, segments=1, weighted_normal=False)

    # Thin translucent glass panes (shadow disabled so treasures glow vividly!)
    panes = [
        ("Glass_Front", (hw * 2.0 - 0.02, 0.012, case_h - 0.02), (cx, cy - hd, deck_z + case_h * 0.5)),
        ("Glass_Back", (hw * 2.0 - 0.02, 0.012, case_h - 0.02), (cx, cy + hd, deck_z + case_h * 0.5)),
        ("Glass_Left", (0.012, hd * 2.0 - 0.02, case_h - 0.02), (cx - hw, cy, deck_z + case_h * 0.5)),
        ("Glass_Right", (0.012, hd * 2.0 - 0.02, case_h - 0.02), (cx + hw, cy, deck_z + case_h * 0.5)),
        ("Glass_Top", (hw * 2.0 - 0.02, hd * 2.0 - 0.02, 0.012), (cx, cy, deck_z + case_h)),
    ]
    for pname, psize, ploc in panes:
        pobj = _add_beveled_box(pname, psize, ploc, m_glass, col, None, bevel_width=0.001, segments=1, weighted_normal=False)
        pobj.visible_shadow = False

    # Two flanking treasure floor pallets visible between Leo-Kevin & Leo-Max gaps!
    for sx, tag in ((-0.94, "L"), (0.94, "R")):
        py = 2.14
        _add_beveled_box(f"Pallet_{tag}", (0.58, 0.44, 0.08), (sx, py, 0.04), m_dark_steel, col, None, bevel_width=0.012, segments=2)
        for layer in range(3):
            _add_gold_bar(f"Pallet_{tag}_GoldA_{layer}", (sx - 0.12, py, 0.08 + layer * 0.055), math.radians(6.0 * (layer - 1)), m_gold, col)
            _add_cash_stack(f"Pallet_{tag}_CashA_{layer}", (sx + 0.13, py - 0.02, 0.08 + layer * 0.058), math.radians(-8.0), m_cash, m_band, col)


def _build_red_button_pedestal(
    col: bpy.types.Collection,
    m_dark_steel: bpy.types.Material,
    m_chrome: bpy.types.Material,
    m_red_button: bpy.types.Material,
    m_glass: bpy.types.Material,
    tex_paths: dict[str, Path],
) -> None:
    """Chunky hazard-striped shiny RED BUTTON pedestal at exact (-1.78, 0.35, 0.0)."""
    px, py = -1.78, 0.35
    m_hazard = _make_image_material("Hazard_Stripes_Mat", tex_paths["hazard"], roughness=0.40, specular=0.45)
    m_warn = _make_image_material("Warning_NO_Mat", tex_paths["warning_no"], roughness=0.34, specular=0.48, emission_strength=0.45)

    # Heavy hazard base plinth (Z 0.0..0.13)
    _add_beveled_box("Btn_Base_Steel", (0.38, 0.38, 0.065), (px, py, 0.0325), m_dark_steel, col, None, bevel_width=0.014, segments=2)
    _add_beveled_box("Btn_Base_Hazard", (0.32, 0.32, 0.075), (px, py, 0.100), m_hazard, col, None, bevel_width=0.010, segments=2)

    # Slim armored column (clears Kevin's right arm at X≈-1.68 cleanly!)
    _add_beveled_box("Btn_Column", (0.20, 0.20, 0.62), (px, py, 0.445), m_dark_steel, col, None, bevel_width=0.022, segments=3)
    # Hazard band collar right below top deck
    _add_beveled_box("Btn_Collar_Hazard", (0.255, 0.255, 0.065), (px, py, 0.775), m_hazard, col, None, bevel_width=0.010, segments=2)
    # Beveled dark control housing deck (Z 0.80..0.885)
    _add_beveled_box("Btn_Deck", (0.265, 0.265, 0.085), (px, py, 0.845), m_dark_steel, col, None, bevel_width=0.020, segments=3)

    # Crisp tilted front "NO!" warning plate facing -Y
    _add_beveled_box("Btn_Plate_Frame", (0.255, 0.030, 0.200), (px, py - 0.132, 0.625), m_dark_steel, col, None, bevel_width=0.006, segments=1, rot_euler=(math.radians(-10.0), 0.0, 0.0))
    _add_textured_plane("Btn_Plate_NO", 0.232, 0.175, (px, py - 0.149, 0.625), (math.radians(-10.0), 0.0, 0.0), m_warn, col)

    # Chrome circular bezel ring + gleaming shiny candy-RED dome button
    _add_cylinder("Btn_Bezel", 0.104, 0.098, 0.042, (px, py, 0.902), m_chrome, col, None, segments=32, bevel_caps=0.008)
    _add_uv_sphere("Btn_Red_Dome", 0.086, (px, py, 0.916), m_red_button, col, None, scale=(1.0, 1.0, 0.78), segments=32, rings=18)

    # Flipped-open clear plastic hinged safety cover resting behind button (+Y)
    _add_beveled_box("Btn_Hinge", (0.14, 0.032, 0.028), (px, py + 0.115, 0.900), m_chrome, col, None, bevel_width=0.005, segments=1)
    guard = _add_beveled_box("Btn_Guard", (0.20, 0.018, 0.19), (px, py + 0.155, 0.985), m_glass, col, None, bevel_width=0.004, segments=1, rot_euler=(math.radians(32.0), 0.0, 0.0), weighted_normal=False)
    guard.visible_shadow = False


def build_vault_set(scene: bpy.types.Scene, assets_dir: Path | str) -> bpy.types.Collection:
    """Build the Million-Dollar Vault Game Room set and return its Collection."""
    col = bpy.data.collections.new("VaultSet")
    scene.collection.children.link(col)

    tex_dir = Path(assets_dir) / "vault"
    tex_paths = _ensure_vault_textures(tex_dir)

    # Set dark moody navy-slate world background so dramatic lights carve crisp contrast
    if scene.world is None:
        scene.world = bpy.data.worlds.new("VaultWorld")
    scene.world.use_nodes = True
    wnodes = scene.world.node_tree.nodes
    wlinks = scene.world.node_tree.links
    wnodes.clear()
    wout = wnodes.new("ShaderNodeOutputWorld")
    wbg = wnodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (*srgb_to_linear((0.02, 0.035, 0.068)), 1.0)
    wbg.inputs["Strength"].default_value = 0.65
    wlinks.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Materials (sRGB converted cleanly via srgb_to_linear)
    m_floor = make_plastic_material("Vault_Floor_A", (0.12, 0.15, 0.20), roughness=0.26, specular=0.62, metallic=0.68, coat_weight=0.18)
    m_floor_alt = make_plastic_material("Vault_Floor_B", (0.09, 0.11, 0.15), roughness=0.32, specular=0.55, metallic=0.62, coat_weight=0.10)
    m_wall = make_plastic_material("Vault_Wall", (0.13, 0.16, 0.22), roughness=0.40, specular=0.48, metallic=0.60, coat_weight=0.04)
    m_pilaster = make_plastic_material("Vault_Pilaster", (0.18, 0.21, 0.28), roughness=0.34, specular=0.54, metallic=0.72, coat_weight=0.08)
    m_steel = make_plastic_material("Vault_Door_Steel", (0.30, 0.34, 0.40), roughness=0.28, specular=0.62, metallic=0.84, coat_weight=0.14)
    m_dark_steel = make_plastic_material("Vault_Dark_Steel", (0.10, 0.11, 0.14), roughness=0.36, specular=0.52, metallic=0.74, coat_weight=0.08)
    m_truss = make_plastic_material("Vault_Truss", (0.16, 0.18, 0.22), roughness=0.42, specular=0.48, metallic=0.78, coat_weight=0.0)
    m_chrome = make_plastic_material("Vault_Chrome", (0.86, 0.89, 0.94), roughness=0.16, specular=0.75, metallic=0.96, coat_weight=0.20)
    m_brass = make_plastic_material("Vault_Brass", (0.94, 0.72, 0.24), roughness=0.24, specular=0.68, metallic=0.90, coat_weight=0.18)
    m_gold = make_plastic_material("Vault_GoldBar", (1.00, 0.80, 0.16), roughness=0.18, specular=0.75, metallic=0.96, coat_weight=0.24)
    m_band = make_plastic_material("Vault_CashBand", (0.96, 0.92, 0.74), roughness=0.60, specular=0.25, metallic=0.0, coat_weight=0.0)
    m_red_button = make_plastic_material("Vault_RedButton", (0.96, 0.08, 0.09), roughness=0.14, specular=0.78, metallic=0.05, coat_weight=0.95, emission_color=(1.0, 0.10, 0.10), emission_strength=0.65)
    m_cyan_glow = make_plastic_material("Vault_CyanGlow", (0.18, 0.92, 1.0), roughness=0.18, emission_color=(0.18, 0.92, 1.0), emission_strength=4.2)
    m_green_glow = make_plastic_material("Vault_GreenGlow", (0.18, 1.0, 0.48), roughness=0.18, emission_color=(0.18, 1.0, 0.48), emission_strength=3.8)
    m_red_glow = make_plastic_material("Vault_RedGlow", (1.0, 0.16, 0.16), roughness=0.18, emission_color=(1.0, 0.16, 0.16), emission_strength=4.5)
    m_gold_glow = make_plastic_material("Vault_GoldGlow", (1.0, 0.74, 0.22), roughness=0.18, emission_color=(1.0, 0.74, 0.22), emission_strength=3.6)
    m_warm_glow = make_plastic_material("Vault_WarmGlow", (1.0, 0.93, 0.78), roughness=0.15, emission_color=(1.0, 0.93, 0.78), emission_strength=6.5)
    m_glass = _make_glass_material("Vault_Glass")

    # Architecture & props
    _build_floor(col, m_floor, m_floor_alt, m_cyan_glow, m_gold_glow)
    _build_walls_and_ceiling(col, m_wall, m_pilaster, m_dark_steel, m_cyan_glow, m_gold_glow)
    _build_vault_door(col, m_steel, m_dark_steel, m_chrome, m_brass, m_green_glow, m_red_glow, m_cyan_glow, tex_paths)
    _build_overhead_trusses(col, m_truss, m_dark_steel, m_cyan_glow, m_warm_glow)
    _build_cash_display(col, m_dark_steel, m_brass, m_gold, m_cyan_glow, m_band, m_glass, tex_paths)
    _build_red_button_pedestal(col, m_dark_steel, m_chrome, m_red_button, m_glass, tex_paths)

    # Vivid cinematic lighting rig (kept inside VaultSet so reaction cutouts stay brightly lit!)
    _add_light("Key_Warm", "AREA", (2.6, -3.6, 3.45), (0.0, 0.10, 1.12), (1.0, 0.93, 0.84), 460.0, col, size=2.5)
    _add_light("Fill_SoftCool", "AREA", (-3.1, -3.5, 2.25), (-0.15, 0.18, 1.02), (0.76, 0.88, 1.0), 210.0, col, size=3.4)
    _add_light("Rim_Cyan_Spot", "SPOT", (-3.15, 2.35, 4.10), (-0.45, 0.15, 1.25), (0.22, 0.90, 1.0), 720.0, col, spot_deg=54.0, spot_blend=0.40)
    _add_light("Rim_Gold_Spot", "SPOT", (3.15, 2.35, 4.10), (0.45, 0.15, 1.25), (1.0, 0.72, 0.28), 660.0, col, spot_deg=54.0, spot_blend=0.40)
    _add_light("Vault_Door_Wash", "AREA", (0.0, 1.75, 4.45), (0.0, 3.55, 2.45), (0.38, 0.94, 0.92), 380.0, col, size=2.2)
    _add_light("Display_Cash_Spot", "SPOT", (0.0, 0.82, 3.35), (0.0, 1.68, 1.55), (1.0, 0.94, 0.76), 190.0, col, spot_deg=34.0, spot_blend=0.35)
    _add_light("RedButton_Spot", "SPOT", (-1.82, -0.45, 2.05), (-1.78, 0.35, 0.90), (1.0, 0.82, 0.78), 95.0, col, spot_deg=36.0, spot_blend=0.35)

    return col
