"""Bright stylized cartoon town street set framed for 9:16 vertical Shorts.

Builds a sidewalk, asphalt street with crosswalk stripes, colorful storefronts
with awnings and windows, a park bench, a glowing cartoon lamppost, a street
sign ("BLOX AVE"), blocky trees/bushes, puffy sky clouds, a procedural sky
gradient world shader, and balanced sunny three-point lighting. Zero Booleans
and zero external asset downloads.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import bmesh
import bpy

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    HAS_PIL = True
except ImportError:  # pragma: no cover - exercised inside vanilla Blender Python
    HAS_PIL = False

from .rig_r6 import make_plastic_material, srgb_to_linear

# Compact 5x7 uppercase bitmap glyphs for zero-dependency sign/banner text rendering.
_FONT_5X7 = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "11100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00100", "00100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "?": ("01110", "10001", "00010", "00100", "00100", "00000", "00100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
}


def draw_bitmap_text_rgba(
    buf: bytearray,
    img_w: int,
    img_h: int,
    text: str,
    x: int,
    y: int,
    scale: int,
    color_rgba: Tuple[int, int, int, int],
) -> None:
    """Stamp crisp 5x7 uppercase bitmap text into a top-down RGBA bytearray."""
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y + gy * scale + sy
                    if py < 0 or py >= img_h:
                        continue
                    for sx in range(scale):
                        px = cx + gx * scale + sx
                        if 0 <= px < img_w:
                            idx = (py * img_w + px) * 4
                            buf[idx : idx + 4] = bytes(color_rgba)
        cx += 6 * scale


def _link(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    col.objects.link(obj)
    return obj


def _make_emissive_material(
    name: str,
    color_rgb: Tuple[float, float, float],
    strength: float = 2.6,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    lin = srgb_to_linear(color_rgb)
    em.inputs["Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _box(
    name: str,
    size: Tuple[float, float, float],
    location: Tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    bevel: float = 0.02,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(size) * 0.35),
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)
    mesh.polygons.foreach_set("use_smooth", [bevel > 0.0] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    return _link(obj, col)


def _cylinder(
    name: str,
    radius: float,
    depth: float,
    location: Tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    verts: int = 20,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=verts,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    return _link(obj, col)


def _ensure_sign_texture(sign_dir: Path) -> Optional[Path]:
    """Generate a crisp green BLOX AVE street-sign PNG (Pillow or stdlib bitmap fallback)."""
    sign_dir.mkdir(parents=True, exist_ok=True)
    path = sign_dir / "blox_ave.png"
    if path.exists():
        return path

    w, h = 512, 160
    if HAS_PIL:
        img = Image.new("RGBA", (w, h), (18, 128, 66, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((8, 8, w - 9, h - 9), radius=20, outline=(245, 250, 246, 255), width=8)
        font = None
        for candidate in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            if Path(candidate).exists():
                font = ImageFont.truetype(candidate, 72)
                break
        if font is None:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), "BLOX AVE", font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((w - tw) * 0.5 - bbox[0], (h - th) * 0.5 - bbox[1]), "BLOX AVE", fill=(255, 255, 255, 255), font=font)
        img.save(path, format="PNG")
        return path

    from .expressions import _write_png_rgba

    buf = bytearray([18, 128, 66, 255] * (w * h))
    # Crisp white inner border
    for y in range(10, h - 10):
        for x in range(10, w - 10):
            if y < 18 or y >= h - 18 or x < 18 or x >= w - 18:
                idx = (y * w + x) * 4
                buf[idx : idx + 4] = bytes((245, 250, 246, 255))
    text = "BLOX AVE"
    scale = 9
    tw = len(text) * 6 * scale - scale
    th = 7 * scale
    draw_bitmap_text_rgba(buf, w, h, text, (w - tw) // 2, (h - th) // 2, scale, (255, 255, 255, 255))
    _write_png_rgba(path, w, h, buf)
    return path


def _make_sign_face_material(name: str, sign_path: Optional[Path]) -> bpy.types.Material:
    if sign_path is None or not sign_path.exists():
        return make_plastic_material(name, (0.08, 0.50, 0.25), roughness=0.35)
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.28
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(sign_path.resolve()), check_existing=True)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_plane_quad(
    name: str,
    width: float,
    height: float,
    location: Tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    hw, hh = width * 0.5, height * 0.5
    v0 = bm.verts.new((-hw, 0.0, -hh))
    v1 = bm.verts.new((hw, 0.0, -hh))
    v2 = bm.verts.new((hw, 0.0, hh))
    v3 = bm.verts.new((-hw, 0.0, hh))
    face = bm.faces.new((v0, v1, v2, v3))
    for loop, uv in zip(face.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv_layer].uv = uv
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    return _link(obj, col)


def _setup_world_and_lighting(scene: bpy.types.Scene, col: bpy.types.Collection) -> None:
    world = bpy.data.worlds.new("TownSkyWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (520, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (280, 0)
    bg.inputs["Strength"].default_value = 0.72

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-520, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-320, 0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-60, 0)
    elems = ramp.color_ramp.elements
    c0 = srgb_to_linear((0.55, 0.84, 1.0))
    c1 = srgb_to_linear((0.18, 0.58, 0.98))
    c2 = srgb_to_linear((0.06, 0.34, 0.86))
    elems[0].position = 0.0
    elems[0].color = (c0[0], c0[1], c0[2], 1.0)
    elems[1].position = 0.36
    elems[1].color = (c1[0], c1[1], c1[2], 1.0)
    e_top = ramp.color_ramp.elements.new(0.82)
    e_top.color = (c2[0], c2[1], c2[2], 1.0)

    nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Warm sunny key light angled from front-left-above
    sun_data = bpy.data.lights.new("TownSun", type="SUN")
    sun_data.energy = 3.2
    sun_data.color = (1.0, 0.95, 0.86)
    sun_data.angle = math.radians(2.8)
    sun_obj = bpy.data.objects.new("TownSun", sun_data)
    sun_obj.location = (-6.0, -7.0, 10.0)
    sun_obj.rotation_euler = (math.radians(48.0), math.radians(12.0), math.radians(-30.0))
    _link(sun_obj, col)

    # Subtle cool sky fill area light so face shadows stay bright without washing colors
    fill_data = bpy.data.lights.new("TownSkyFill", type="AREA")
    fill_data.energy = 42.0
    fill_data.color = (0.80, 0.90, 1.0)
    fill_data.shape = "RECTANGLE"
    fill_data.size = 6.5
    fill_data.size_y = 4.0
    fill_obj = bpy.data.objects.new("TownSkyFill", fill_data)
    fill_obj.location = (5.0, -5.5, 4.2)
    fill_obj.rotation_euler = (math.radians(66.0), 0.0, math.radians(38.0))
    _link(fill_obj, col)

    # Subtle warm rim backlight to pop character silhouettes
    rim_data = bpy.data.lights.new("TownRim", type="AREA")
    rim_data.energy = 48.0
    rim_data.color = (1.0, 0.97, 0.88)
    rim_data.shape = "RECTANGLE"
    rim_data.size = 5.0
    rim_data.size_y = 2.0
    rim_obj = bpy.data.objects.new("TownRim", rim_data)
    rim_obj.location = (0.0, 4.2, 5.2)
    rim_obj.rotation_euler = (math.radians(-128.0), 0.0, 0.0)
    _link(rim_obj, col)


def _build_building(
    name: str,
    x: float,
    y: float,
    w: float,
    d: float,
    h: float,
    wall_rgb: Tuple[float, float, float],
    trim_rgb: Tuple[float, float, float],
    awning_rgb: Tuple[float, float, float],
    col: bpy.types.Collection,
) -> None:
    wall_mat = make_plastic_material(f"{name}_Wall", wall_rgb, roughness=0.58)
    trim_mat = make_plastic_material(f"{name}_Trim", trim_rgb, roughness=0.45)
    awning_mat = make_plastic_material(f"{name}_Awning", awning_rgb, roughness=0.42)
    win_mat = make_plastic_material(f"{name}_Glass", (0.48, 0.78, 0.98), roughness=0.12, specular=0.85)
    door_mat = make_plastic_material(f"{name}_Door", (0.45, 0.25, 0.14), roughness=0.45)
    white_mat = make_plastic_material("Town_WindowWhite", (0.95, 0.95, 0.97), roughness=0.38)

    # Main wall mass
    _box(f"{name}_Body", (w, d, h), (x, y, h * 0.5), wall_mat, col, bevel=0.05)
    # Roof cornice
    _box(f"{name}_Cornice", (w + 0.26, d + 0.24, 0.28), (x, y, h + 0.12), trim_mat, col, bevel=0.03)
    # Base plinth
    _box(f"{name}_Base", (w + 0.10, d + 0.08, 0.34), (x, y, 0.17), trim_mat, col, bevel=0.02)

    front_y = y - d * 0.5
    # Ground-floor door
    _box(f"{name}_DoorFrame", (0.92, 0.14, 1.56), (x, front_y - 0.02, 0.78), white_mat, col, bevel=0.02)
    _box(f"{name}_DoorLeaf", (0.76, 0.16, 1.44), (x, front_y - 0.04, 0.72), door_mat, col, bevel=0.02)

    # Striped awning above storefront
    stripe_count = 5
    stripe_w = (w - 0.4) / stripe_count
    for i in range(stripe_count):
        sx = x - (w - 0.4) * 0.5 + stripe_w * (i + 0.5)
        smat = awning_mat if i % 2 == 0 else white_mat
        _box(
            f"{name}_Awning_{i}",
            (stripe_w + 0.01, 0.85, 0.12),
            (sx, front_y - 0.36, 1.92),
            smat,
            col,
            bevel=0.02,
            rotation=(math.radians(22.0), 0.0, 0.0),
        )

    # Upper window bays (no Booleans — thin layered frames)
    rows = [3.15]
    if h >= 5.2:
        rows.append(4.60)
    win_xs = [x - w * 0.24, x + w * 0.24]
    for ri, wz in enumerate(rows):
        for wi, wx in enumerate(win_xs):
            _box(f"{name}_WinFrame_{ri}_{wi}", (0.78, 0.12, 0.90), (wx, front_y - 0.02, wz), white_mat, col, bevel=0.02)
            _box(f"{name}_WinGlass_{ri}_{wi}", (0.62, 0.14, 0.74), (wx, front_y - 0.04, wz), win_mat, col, bevel=0.01)
            _box(f"{name}_WinSill_{ri}_{wi}", (0.90, 0.24, 0.10), (wx, front_y - 0.08, wz - 0.48), trim_mat, col, bevel=0.02)


def _build_bench(x: float, y: float, col: bpy.types.Collection) -> None:
    wood_mat = make_plastic_material("Bench_Wood", (0.58, 0.33, 0.15), roughness=0.52)
    iron_mat = make_plastic_material("Bench_Iron", (0.14, 0.16, 0.20), roughness=0.38)

    for lx in (x - 0.74, x + 0.74):
        _box(f"Bench_LegF_{lx:.2f}", (0.09, 0.09, 0.44), (lx, y - 0.22, 0.22), iron_mat, col, bevel=0.012)
        _box(f"Bench_LegB_{lx:.2f}", (0.09, 0.09, 0.92), (lx, y + 0.24, 0.46), iron_mat, col, bevel=0.012)
        _box(f"Bench_Arm_{lx:.2f}", (0.09, 0.54, 0.07), (lx, y, 0.62), iron_mat, col, bevel=0.012)

    for sy in (-0.18, 0.0, 0.18):
        _box(f"Bench_Seat_{sy:.2f}", (1.76, 0.14, 0.065), (x, y + sy, 0.46), wood_mat, col, bevel=0.012)
    for bz in (0.68, 0.84):
        _box(
            f"Bench_Back_{bz:.2f}",
            (1.76, 0.065, 0.14),
            (x, y + 0.23, bz),
            wood_mat,
            col,
            bevel=0.012,
            rotation=(math.radians(-8.0), 0.0, 0.0),
        )


def _build_lamppost(x: float, y: float, col: bpy.types.Collection) -> None:
    iron_mat = make_plastic_material("Lamp_Iron", (0.12, 0.14, 0.18), roughness=0.34)
    glow_mat = _make_emissive_material("Lamp_Glow", (1.0, 0.90, 0.58), strength=3.2)

    _cylinder("Lamp_Base", 0.19, 0.24, (x, y, 0.12), iron_mat, col, verts=12)
    _cylinder("Lamp_Collar", 0.12, 0.22, (x, y, 0.34), iron_mat, col, verts=12)
    _cylinder("Lamp_Pole", 0.065, 2.95, (x, y, 1.80), iron_mat, col, verts=14)
    _box("Lamp_Crossbar", (0.52, 0.07, 0.07), (x, y, 2.86), iron_mat, col, bevel=0.01)
    _box("Lamp_LanternFrameBot", (0.36, 0.36, 0.07), (x, y, 3.24), iron_mat, col, bevel=0.012)
    _box("Lamp_Glass", (0.28, 0.28, 0.38), (x, y, 3.45), glow_mat, col, bevel=0.025)
    _box("Lamp_LanternCap", (0.44, 0.44, 0.10), (x, y, 3.68), iron_mat, col, bevel=0.015)
    _cylinder("Lamp_Finial", 0.08, 0.18, (x, y, 3.80), iron_mat, col, verts=10)


def _build_street_sign(x: float, y: float, sign_dir: Path, col: bpy.types.Collection) -> None:
    pole_mat = make_plastic_material("Sign_Pole", (0.62, 0.66, 0.72), roughness=0.30)
    green_mat = make_plastic_material("Sign_Green", (0.08, 0.52, 0.27), roughness=0.32)
    yellow_mat = make_plastic_material("Sign_Yellow", (0.98, 0.80, 0.12), roughness=0.32)
    sign_png = _ensure_sign_texture(sign_dir)
    face_mat = _make_sign_face_material("Sign_BloxAveFace", sign_png)

    _cylinder("Sign_Base", 0.13, 0.12, (x, y, 0.06), pole_mat, col, verts=12)
    _cylinder("Sign_Pole", 0.05, 2.65, (x, y, 1.38), pole_mat, col, verts=14)
    # Main "BLOX AVE" blade
    _box("Sign_Blade", (1.28, 0.07, 0.38), (x - 0.14, y - 0.04, 2.52), green_mat, col, bevel=0.015)
    _build_plane_quad("Sign_BladeFace", 1.24, 0.35, (x - 0.14, y - 0.082, 2.52), face_mat, col)
    # Cheerful diamond caution badge below
    _box(
        "Sign_Diamond",
        (0.46, 0.05, 0.46),
        (x, y - 0.06, 1.88),
        yellow_mat,
        col,
        bevel=0.015,
        rotation=(0.0, math.radians(45.0), 0.0),
    )


def _build_red_button_pedestal(x: float, y: float, col: bpy.types.Collection) -> None:
    ped_mat = make_plastic_material("Btn_Pedestal", (0.86, 0.88, 0.92), roughness=0.38)
    trim_mat = make_plastic_material("Btn_Trim", (0.18, 0.20, 0.24), roughness=0.36)
    red_mat = make_plastic_material("Btn_Red", (0.96, 0.12, 0.12), roughness=0.18, specular=0.85)
    yellow_mat = make_plastic_material("Btn_Hazard", (0.98, 0.80, 0.10), roughness=0.40)

    _box("Button_Base", (0.56, 0.56, 0.12), (x, y, 0.06), trim_mat, col, bevel=0.02)
    _box("Button_Stand", (0.40, 0.40, 0.72), (x, y, 0.46), ped_mat, col, bevel=0.03)
    _box("Button_Top", (0.48, 0.48, 0.10), (x, y, 0.86), yellow_mat, col, bevel=0.02)
    _cylinder("Button_Ring", 0.19, 0.08, (x, y, 0.93), trim_mat, col, verts=24)
    _cylinder("Button_Cap", 0.145, 0.11, (x, y, 0.98), red_mat, col, verts=24)


def _build_tree(name: str, x: float, y: float, scale: float, col: bpy.types.Collection) -> None:
    bark_mat = make_plastic_material("Tree_Bark", (0.44, 0.27, 0.13), roughness=0.65)
    leaf_a = make_plastic_material("Tree_LeafA", (0.20, 0.66, 0.24), roughness=0.52)
    leaf_b = make_plastic_material("Tree_LeafB", (0.30, 0.78, 0.28), roughness=0.48)

    _box(f"{name}_Trunk", (0.34 * scale, 0.34 * scale, 1.25 * scale), (x, y, 0.625 * scale), bark_mat, col, bevel=0.04)
    _box(f"{name}_Crown1", (1.35 * scale, 1.35 * scale, 1.05 * scale), (x, y, 1.65 * scale), leaf_a, col, bevel=0.14)
    _box(f"{name}_Crown2", (0.98 * scale, 0.98 * scale, 0.78 * scale), (x + 0.12 * scale, y - 0.06 * scale, 2.38 * scale), leaf_b, col, bevel=0.14)


def _build_cloud(name: str, x: float, y: float, z: float, scale: float, col: bpy.types.Collection) -> None:
    cloud_mat = make_plastic_material("Sky_Cloud", (0.97, 0.98, 1.0), roughness=0.75, specular=0.15)
    _box(f"{name}_Mid", (2.6 * scale, 1.0 * scale, 0.85 * scale), (x, y, z), cloud_mat, col, bevel=0.22)
    _box(f"{name}_Top", (1.4 * scale, 0.9 * scale, 0.75 * scale), (x - 0.25 * scale, y, z + 0.45 * scale), cloud_mat, col, bevel=0.20)
    _box(f"{name}_Side", (1.2 * scale, 0.85 * scale, 0.60 * scale), (x + 0.85 * scale, y, z + 0.18 * scale), cloud_mat, col, bevel=0.18)


def build_town_set(
    scene: bpy.types.Scene,
    assets_dir: Path,
) -> bpy.types.Collection:
    """Build the full cartoon street/town set and return its collection."""
    col = bpy.data.collections.new("TownSet")
    scene.collection.children.link(col)

    _setup_world_and_lighting(scene, col)

    # Ground surfaces: sidewalk top sits right at Z = 0.0 where characters stand.
    sidewalk_mat = make_plastic_material("Town_Sidewalk", (0.78, 0.80, 0.83), roughness=0.68)
    curb_mat = make_plastic_material("Town_Curb", (0.64, 0.67, 0.71), roughness=0.65)
    asphalt_mat = make_plastic_material("Town_Asphalt", (0.20, 0.22, 0.26), roughness=0.78)
    stripe_yellow = make_plastic_material("Town_RoadYellow", (0.98, 0.80, 0.14), roughness=0.45)
    stripe_white = make_plastic_material("Town_RoadWhite", (0.94, 0.95, 0.97), roughness=0.45)
    grass_mat = make_plastic_material("Town_Grass", (0.26, 0.70, 0.28), roughness=0.72)

    # Main sidewalk slab (-1.15 <= Y <= 3.30, top at Z = 0.0)
    _box("Sidewalk_Main", (26.0, 4.45, 0.22), (0.0, 1.075, -0.11), sidewalk_mat, col, bevel=0.025)
    # Subtle sidewalk paving seam tiles near characters
    tile_alt = make_plastic_material("Town_SidewalkAlt", (0.73, 0.75, 0.79), roughness=0.70)
    for tx in range(-6, 7):
        if tx % 2 == 0:
            _box(f"Tile_{tx}", (1.30, 1.60, 0.01), (tx * 1.32, 0.0, -0.002), tile_alt, col, bevel=0.0)

    # Curb edge separating sidewalk from street
    _box("Sidewalk_Curb", (26.0, 0.22, 0.22), (0.0, -1.20, -0.11), curb_mat, col, bevel=0.03)
    # Asphalt street below curb (Z = -0.14 top surface)
    _box("Road_Asphalt", (28.0, 10.0, 0.16), (0.0, -6.20, -0.22), asphalt_mat, col, bevel=0.0)
    for sx in range(-8, 9, 2):
        _box(f"Road_Dash_{sx}", (0.95, 0.16, 0.02), (sx * 1.25, -3.55, -0.13), stripe_yellow, col, bevel=0.0)
    for cx in (-1.2, -0.4, 0.4, 1.2):
        _box(f"Crosswalk_{cx:.1f}", (0.44, 1.45, 0.02), (cx, -2.05, -0.13), stripe_white, col, bevel=0.0)

    # Park grass strip behind sidewalk
    _box("Grass_Strip", (30.0, 9.5, 0.20), (0.0, 8.05, -0.10), grass_mat, col, bevel=0.0)

    # Foreground/midground props framed for 9:16 vertical 3-character Shots
    _build_bench(0.0, 2.05, col)
    _build_lamppost(-2.22, 1.35, col)
    _build_street_sign(2.18, 1.38, assets_dir / "signs", col)
    _build_red_button_pedestal(-1.76, 0.35, col)

    # Stylized trees behind sidewalk
    _build_tree("Tree_Left", -3.05, 4.10, 1.05, col)
    _build_tree("Tree_Mid", 0.95, 4.35, 0.88, col)
    _build_tree("Tree_Right", 4.15, 4.00, 1.12, col)

    # Colorful cartoon storefronts framing the background
    _build_building(
        "Bldg_Bakery", x=-4.4, y=8.2, w=3.1, d=2.8, h=5.6,
        wall_rgb=(0.95, 0.48, 0.46), trim_rgb=(0.98, 0.88, 0.80), awning_rgb=(0.86, 0.18, 0.20), col=col,
    )
    _build_building(
        "Bldg_ToyShop", x=-0.9, y=8.6, w=3.3, d=2.8, h=6.2,
        wall_rgb=(0.98, 0.82, 0.30), trim_rgb=(0.98, 0.96, 0.86), awning_rgb=(0.16, 0.48, 0.92), col=col,
    )
    _build_building(
        "Bldg_Cafe", x=2.7, y=8.2, w=3.2, d=2.8, h=5.4,
        wall_rgb=(0.30, 0.80, 0.74), trim_rgb=(0.90, 0.98, 0.96), awning_rgb=(0.98, 0.50, 0.14), col=col,
    )
    _build_building(
        "Bldg_TownhouseR", x=6.3, y=8.5, w=3.2, d=2.8, h=6.0,
        wall_rgb=(0.64, 0.58, 0.96), trim_rgb=(0.94, 0.92, 0.99), awning_rgb=(0.86, 0.30, 0.56), col=col,
    )
    _build_building(
        "Bldg_TownhouseL", x=-8.0, y=8.4, w=3.2, d=2.8, h=5.8,
        wall_rgb=(0.46, 0.84, 0.54), trim_rgb=(0.92, 0.98, 0.93), awning_rgb=(0.96, 0.62, 0.14), col=col,
    )

    # Puffy sky clouds high in the vertical 9:16 sky band
    _build_cloud("Cloud_A", -2.2, 13.5, 7.6, 1.0, col)
    _build_cloud("Cloud_B", 2.0, 15.0, 8.8, 1.15, col)
    _build_cloud("Cloud_C", 0.2, 16.5, 6.9, 0.78, col)

    return col
