"""Higher-detail stylized Roblox R6+ character rig builder for Blender 5.3+.

Coordinate convention:
- Character faces -Y
- +Z is up
- Feet touch Z = 0.000
- Right arm / leg at -X, Left arm / leg at +X

Blender 5.3+ safety:
- ZERO Boolean modifiers
- ZERO mesh.use_auto_smooth
- Uses Principled BSDF "Specular IOR Level" (fallback "Specular")
- Converts all sRGB inputs to scene-linear RGB via srgb_to_linear()
- Applies WEIGHTED_NORMAL on smooth-shaded beveled boxes
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

# Shared dimensional constants (matched with scene_vault.py & animate.py)
LEG_H = 0.62
LEG_W = 0.23
LEG_D = 0.25
LEG_X = 0.125

TORSO_H = 0.60
TORSO_W = 0.50
TORSO_D = 0.28
TORSO_PIVOT_Z = LEG_H  # 0.62 (hip/waist pivot)

ARM_W = 0.20
ARM_D = 0.22
ARM_LEN = 0.59
ARM_PIVOT_X = 0.36  # outer arm X edge = 0.46 (clears Leo/Max/Kevin & red button)
ARM_PIVOT_Z = 1.15  # local +0.53 above torso_pivot (shoulder)

HEAD_RADIUS = 0.235
HEAD_H = 0.48
HEAD_PIVOT_Z = 1.27  # local +0.65 above torso_pivot
HEAD_CENTER_Z = HEAD_PIVOT_Z + HEAD_H * 0.5  # 1.51

# Face decal cylindrical wrap bounds (exact 1:1 aspect on vertical head band)
DECAL_Z_LO = 0.06
DECAL_Z_HI = 0.42
DECAL_HALF_ARC = math.radians(43.0)
DECAL_OFFSET = 0.0045


@dataclass
class R6Character:
    name: str
    collection: bpy.types.Collection
    root: bpy.types.Object
    torso_pivot: bpy.types.Object
    head_pivot: bpy.types.Object
    arm_l_pivot: bpy.types.Object
    arm_r_pivot: bpy.types.Object
    leg_l_pivot: bpy.types.Object
    leg_r_pivot: bpy.types.Object
    face_decals: dict[str, bpy.types.Object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Color & material utilities
# ---------------------------------------------------------------------------

def _normalize_srgb(color: Sequence[float]) -> tuple[float, float, float]:
    rgb = [float(color[0]), float(color[1]), float(color[2])]
    if any(c > 1.0 for c in rgb):
        rgb = [c / 255.0 for c in rgb]
    return (max(0.0, min(1.0, rgb[0])), max(0.0, min(1.0, rgb[1])), max(0.0, min(1.0, rgb[2])))


def _srgb_chan_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def srgb_to_linear(color: Sequence[float]) -> tuple[float, float, float]:
    """Convert an sRGB triplet (0..1 floats or 0..255 ints) to scene-linear RGB."""
    r, g, b = _normalize_srgb(color)
    return (_srgb_chan_to_linear(r), _srgb_chan_to_linear(g), _srgb_chan_to_linear(b))


def _darken(color_srgb: Sequence[float], factor: float = 0.72) -> tuple[float, float, float]:
    r, g, b = _normalize_srgb(color_srgb)
    return (max(0.0, min(1.0, r * factor)), max(0.0, min(1.0, g * factor)), max(0.0, min(1.0, b * factor)))


def _lighten(color_srgb: Sequence[float], mix: float = 0.25) -> tuple[float, float, float]:
    r, g, b = _normalize_srgb(color_srgb)
    return (
        max(0.0, min(1.0, r + (1.0 - r) * mix)),
        max(0.0, min(1.0, g + (1.0 - g) * mix)),
        max(0.0, min(1.0, b + (1.0 - b) * mix)),
    )


def _pick_color(config: Mapping[str, object], keys: Sequence[str], default_srgb: tuple[float, float, float]) -> tuple[float, float, float]:
    for k in keys:
        val = config.get(k)
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            return _normalize_srgb(val)  # type: ignore[arg-type]
    return default_srgb


def _set_bsdf_input(bsdf: bpy.types.Node, names: Sequence[str], value) -> None:
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def make_plastic_material(
    name: str,
    color_srgb: Sequence[float],
    roughness: float = 0.34,
    specular: float = 0.52,
    metallic: float = 0.0,
    coat_weight: float = 0.08,
    emission_color: Sequence[float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    """Create a stylized Roblox plastic/fabric/metal Principled BSDF material."""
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
    out.location = (300, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    lin = srgb_to_linear(color_srgb)
    _set_bsdf_input(bsdf, ("Base Color",), (*lin, 1.0))
    _set_bsdf_input(bsdf, ("Roughness",), float(roughness))
    _set_bsdf_input(bsdf, ("Metallic",), float(metallic))
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), float(specular))
    _set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), float(coat_weight))
    _set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.16)

    if emission_color is not None and emission_strength > 0.0:
        elin = srgb_to_linear(emission_color)
        _set_bsdf_input(bsdf, ("Emission Color", "Emission"), (*elin, 1.0))
        _set_bsdf_input(bsdf, ("Emission Strength",), float(emission_strength))

    return mat


def _get_or_load_image(path: Path) -> bpy.types.Image:
    resolved = str(path.resolve())
    for img in bpy.data.images:
        if img.filepath and str(Path(bpy.path.abspath(img.filepath)).resolve()) == resolved:
            return img
    img = bpy.data.images.load(resolved, check_existing=True)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    return img


def _make_face_decal_material(name: str, image_path: Path) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    # Guard removed Blender 4.2+/5.x blend_method attribute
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
    out.location = (420, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    tex = nodes.new("ShaderNodeTexImage")
    tex.location = (-260, 0)
    tex.image = _get_or_load_image(image_path)
    tex.extension = "CLIP"
    tex.interpolation = "Linear"

    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_bsdf_input(bsdf, ("Roughness",), 0.44)
    _set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), 0.08)
    _set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)
    return mat


# ---------------------------------------------------------------------------
# Procedural bmesh helpers (ZERO Booleans, ZERO use_auto_smooth)
# ---------------------------------------------------------------------------

def _link_obj(obj: bpy.types.Object, col: bpy.types.Collection, parent: bpy.types.Object | None = None) -> bpy.types.Object:
    if obj.name not in col.objects:
        col.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def _make_empty(name: str, location: tuple[float, float, float], col: bpy.types.Collection, parent: bpy.types.Object | None = None, display_size: float = 0.08) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = display_size
    empty.location = location
    empty.rotation_mode = "XYZ"
    return _link_obj(empty, col, parent)


def _finalize_mesh(name: str, bm: bmesh.types.BMesh, mat: bpy.types.Material | None, location: tuple[float, float, float], rot_euler: tuple[float, float, float], col: bpy.types.Collection, parent: bpy.types.Object | None, smooth: bool = True, weighted_normal: bool = False) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True

    if mat is not None:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = Euler(rot_euler, "XYZ")
    _link_obj(obj, col, parent)

    if weighted_normal and smooth:
        mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        try:
            mod.weight = 50
            mod.keep_sharp = False
        except Exception:
            pass
    return obj


def _add_beveled_box(
    name: str,
    size: tuple[float, float, float],
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None,
    bevel_width: float = 0.02,
    segments: int = 3,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    weighted_normal: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    max_bev = min(size) * 0.42
    bw = min(bevel_width, max_bev)
    if bw > 1e-4 and segments > 0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bw,
            segments=segments,
            profile=0.55,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finalize_mesh(name, bm, mat, location, rot_euler, col, parent, smooth=True, weighted_normal=weighted_normal)


def _add_cylinder(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None,
    segments: int = 28,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_caps: float = 0.008,
    weighted_normal: bool = False,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    if bevel_caps > 1e-4:
        cap_edges = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        if cap_edges:
            bmesh.ops.bevel(
                bm,
                geom=cap_edges,
                offset=min(bevel_caps, min(radius1, radius2, depth) * 0.35),
                segments=2,
                profile=0.55,
                affect="EDGES",
                clamp_overlap=True,
            )
    return _finalize_mesh(name, bm, mat, location, rot_euler, col, parent, smooth=True, weighted_normal=weighted_normal)


def _add_uv_sphere(
    name: str,
    radius: float,
    location: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segments: int = 28,
    rings: int = 16,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius)
    bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    return _finalize_mesh(name, bm, mat, location, rot_euler, col, parent, smooth=True)


def _add_tube_along_points(
    name: str,
    points: Sequence[tuple[float, float, float]],
    radius: float,
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    parent: bpy.types.Object | None,
    sides: int = 14,
    closed: bool = False,
    cap_ends: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    pts = [Vector(p) for p in points]
    n = len(pts)
    rings: list[list[bmesh.types.BMVert]] = []

    for i, pt in enumerate(pts):
        if closed:
            tangent = (pts[(i + 1) % n] - pts[(i - 1) % n]).normalized()
        elif i == 0:
            tangent = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            tangent = (pts[-1] - pts[-2]).normalized()
        else:
            tangent = (pts[i + 1] - pts[i - 1]).normalized()
        ref = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        binorm = tangent.cross(ref).normalized()
        norm = binorm.cross(tangent).normalized()

        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            pos = pt + (norm * math.cos(ang) + binorm * math.sin(ang)) * radius
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    ring_count = len(rings)
    segs = ring_count if closed else ring_count - 1
    for i in range(segs):
        r0 = rings[i]
        r1 = rings[(i + 1) % ring_count]
        for s in range(sides):
            sn = (s + 1) % sides
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if cap_ends and not closed and ring_count >= 2:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])

    return _finalize_mesh(name, bm, mat, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), col, parent, smooth=True)


def _add_roblox_head(name: str, mat: bpy.types.Material, col: bpy.types.Collection, parent: bpy.types.Object) -> bpy.types.Object:
    """Build a crisp smooth-lathed classic Roblox R6 head (flat vertical face band)."""
    r = HEAD_RADIUS
    h = HEAD_H
    z_lo = DECAL_Z_LO
    z_hi = DECAL_Z_HI

    profile: list[tuple[float, float]] = []
    # Bottom dome (0 -> z_lo)
    steps_cap = 8
    for i in range(steps_cap):
        t = i / steps_cap
        ang = -math.pi * 0.5 + t * (math.pi * 0.5)
        pr = r * math.cos(ang)
        pz = z_lo + z_lo * math.sin(ang)
        profile.append((max(0.0, pr), pz))
    # Straight vertical band for decal wrap
    profile.append((r, z_lo))
    profile.append((r, (z_lo + z_hi) * 0.5))
    profile.append((r, z_hi))
    # Top dome (z_hi -> h)
    top_h = h - z_hi
    for i in range(1, steps_cap + 1):
        t = i / steps_cap
        ang = t * (math.pi * 0.5)
        pr = r * math.cos(ang)
        pz = z_hi + top_h * math.sin(ang)
        profile.append((max(0.0, pr), pz))

    bm = bmesh.new()
    segs = 44
    rings: list[list[bmesh.types.BMVert]] = []
    bot_pole = bm.verts.new((0.0, 0.0, 0.0))
    top_pole = bm.verts.new((0.0, 0.0, h))

    for pr, pz in profile[1:-1]:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            ring.append(bm.verts.new((pr * math.cos(ang), pr * math.sin(ang), pz)))
        rings.append(ring)

    # Bottom fan
    first = rings[0]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((bot_pole, first[sn], first[s]))
    # Body quads
    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    # Top fan
    last = rings[-1]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((top_pole, last[s], last[sn]))

    return _finalize_mesh(name, bm, mat, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), col, parent, smooth=True)


def _build_face_decal_mesh(name: str) -> bpy.types.Mesh:
    """Curved cylindrical decal mesh facing -Y with outward -Y normal and upright front UVs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    r = HEAD_RADIUS + DECAL_OFFSET
    u_segs = 28
    v_segs = 8
    theta_start = -math.pi * 0.5 - DECAL_HALF_ARC  # -X (viewer left / char right)
    theta_end = -math.pi * 0.5 + DECAL_HALF_ARC    # +X (viewer right / char left)

    grid: list[list[bmesh.types.BMVert]] = []
    for j in range(v_segs + 1):
        v = j / v_segs
        z = DECAL_Z_LO + (DECAL_Z_HI - DECAL_Z_LO) * v
        row = []
        for i in range(u_segs + 1):
            u = i / u_segs
            th = theta_start + (theta_end - theta_start) * u
            row.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
        grid.append(row)

    for j in range(v_segs):
        v0 = j / v_segs
        v1 = (j + 1) / v_segs
        for i in range(u_segs):
            u0 = i / u_segs
            u1 = (i + 1) / u_segs
            # Winding (v00, v10, v11, v01): at theta=-pi/2, (+X) x (+Z) = -Y outward!
            face = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            face.smooth = True
            uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(face.loops, uvs):
                loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return mesh


def _add_star_badge(name: str, location: tuple[float, float, float], mat_disc: bpy.types.Material, mat_star: bpy.types.Material, mat_ring: bpy.types.Material, col: bpy.types.Collection, parent: bpy.types.Object) -> None:
    """Chunky goofy circular badge + extruded 5-point star on Kevin's chest."""
    _add_cylinder(f"{name}_ring", 0.084, 0.084, 0.016, location, mat_ring, col, parent, segments=28, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.004)
    _add_cylinder(f"{name}_disc", 0.070, 0.070, 0.020, (location[0], location[1] - 0.003, location[2]), mat_disc, col, parent, segments=28, rot_euler=(math.pi * 0.5, 0.0, 0.0), bevel_caps=0.003)

    # Extruded 5-point star centered facing -Y
    bm = bmesh.new()
    outer_r = 0.056
    inner_r = 0.025
    depth = 0.014
    y_back = 0.0
    y_front = -depth
    front_ring = []
    back_ring = []
    for i in range(10):
        ang = math.pi * 0.5 + i * (math.pi / 5.0)
        rr = outer_r if i % 2 == 0 else inner_r
        px = rr * math.cos(ang)
        pz = rr * math.sin(ang)
        front_ring.append(bm.verts.new((px, y_front, pz)))
        back_ring.append(bm.verts.new((px, y_back, pz)))

    fc = bm.verts.new((0.0, y_front - 0.004, 0.0))
    bc = bm.verts.new((0.0, y_back, 0.0))
    for i in range(10):
        ni = (i + 1) % 10
        bm.faces.new((fc, front_ring[i], front_ring[ni]))
        bm.faces.new((bc, back_ring[ni], back_ring[i]))
        bm.faces.new((back_ring[i], back_ring[ni], front_ring[ni], front_ring[i]))

    _finalize_mesh(f"{name}_star", bm, mat_star, (location[0], location[1] - 0.008, location[2]), (0.0, 0.0, 0.0), col, parent, smooth=False)


def _add_sneaker(prefix: str, leg_pivot: bpy.types.Object, upper_mat: bpy.types.Material, accent_mat: bpy.types.Material, sole_mat: bpy.types.Material, col: bpy.types.Collection) -> None:
    """Two-tone Roblox sneaker whose flat rubber sole touches exact world Z = 0.000."""
    # leg_pivot is at world Z = LEG_H (0.62)
    z_floor = -LEG_H  # -0.62
    sole_h = 0.044
    # Sole bottom sits at exact z_floor
    _add_beveled_box(f"{prefix}_sole", (LEG_W + 0.022, LEG_D + 0.088, sole_h), (0.0, -0.036, z_floor + sole_h * 0.5), sole_mat, col, leg_pivot, bevel_width=0.012, segments=2)
    # Main upper shoe body
    upper_h = 0.112
    _add_beveled_box(f"{prefix}_upper", (LEG_W + 0.012, LEG_D + 0.024, upper_h), (0.0, -0.008, z_floor + sole_h + upper_h * 0.5 - 0.004), upper_mat, col, leg_pivot, bevel_width=0.022, segments=3)
    # Extended rounded toe cap facing -Y
    _add_beveled_box(f"{prefix}_toecap", (LEG_W + 0.010, 0.086, 0.072), (0.0, -0.145, z_floor + sole_h + 0.032), sole_mat, col, leg_pivot, bevel_width=0.024, segments=3)
    # Vamp accent panel & crisp white lace bars
    _add_beveled_box(f"{prefix}_vamp", (LEG_W * 0.62, 0.056, 0.064), (0.0, -0.105, z_floor + sole_h + 0.074), accent_mat, col, leg_pivot, bevel_width=0.012, segments=2, rot_euler=(math.radians(38), 0.0, 0.0))
    for k in range(2):
        _add_beveled_box(f"{prefix}_lace_{k}", (LEG_W * 0.52, 0.016, 0.012), (0.0, -0.112 - k * 0.024, z_floor + sole_h + 0.078 - k * 0.018), sole_mat, col, leg_pivot, bevel_width=0.004, segments=1)
    # Heel tab
    _add_beveled_box(f"{prefix}_heel", (LEG_W * 0.54, 0.024, 0.055), (0.0, 0.130, z_floor + sole_h + 0.074), accent_mat, col, leg_pivot, bevel_width=0.008, segments=2)


# ---------------------------------------------------------------------------
# Hero hairstyles & headwear (never block face decal Z 0.06..0.42 front ±43°)
# ---------------------------------------------------------------------------

def _build_leo_quiff_hair(prefix: str, hair_mat: bpy.types.Material, col: bpy.types.Collection, head_pivot: bpy.types.Object) -> None:
    dark_hair = hair_mat
    # Back & side cranial wrap (rear +Y and outer temples)
    _add_uv_sphere(f"{prefix}_hair_cap", HEAD_RADIUS + 0.016, (0.0, 0.032, 0.30), dark_hair, col, head_pivot, scale=(1.01, 1.04, 0.90))
    _add_beveled_box(f"{prefix}_hair_back", (0.43, 0.21, 0.28), (0.0, 0.155, 0.28), dark_hair, col, head_pivot, bevel_width=0.075, segments=3)
    # Snug temple sideburns safely outside ±43° decal
    for sx in (-1.0, 1.0):
        _add_beveled_box(f"{prefix}_sideburn_{'l' if sx > 0 else 'r'}", (0.065, 0.14, 0.19), (sx * 0.218, 0.018, 0.27), dark_hair, col, head_pivot, bevel_width=0.024, segments=2)
    # High swept front quiff kept cleanly above forehead Z_local >= 0.405
    _add_beveled_box(f"{prefix}_quiff_main", (0.42, 0.32, 0.13), (0.015, -0.088, 0.478), dark_hair, col, head_pivot, bevel_width=0.056, segments=3, rot_euler=(math.radians(-16), math.radians(-8), math.radians(10)))
    _add_beveled_box(f"{prefix}_quiff_wave", (0.31, 0.22, 0.105), (-0.055, -0.145, 0.506), dark_hair, col, head_pivot, bevel_width=0.048, segments=3, rot_euler=(math.radians(-22), math.radians(-12), math.radians(-12)))
    _add_beveled_box(f"{prefix}_quiff_side", (0.16, 0.24, 0.095), (0.152, -0.048, 0.452), dark_hair, col, head_pivot, bevel_width=0.042, segments=3, rot_euler=(math.radians(-10), math.radians(14), math.radians(16)))


def _build_max_sidepart_hair(prefix: str, hair_mat: bpy.types.Material, col: bpy.types.Collection, head_pivot: bpy.types.Object) -> None:
    _add_uv_sphere(f"{prefix}_hair_cap", HEAD_RADIUS + 0.015, (0.0, 0.028, 0.305), hair_mat, col, head_pivot, scale=(1.02, 1.04, 0.88))
    _add_beveled_box(f"{prefix}_hair_back", (0.435, 0.215, 0.295), (0.0, 0.152, 0.28), hair_mat, col, head_pivot, bevel_width=0.072, segments=3)
    for sx in (-1.0, 1.0):
        _add_beveled_box(f"{prefix}_sideburn_{'l' if sx > 0 else 'r'}", (0.068, 0.15, 0.20), (sx * 0.218, 0.018, 0.265), hair_mat, col, head_pivot, bevel_width=0.024, segments=2)
    # Crisp side part separating taller left sweep and neat right fringe (stays >= 0.405 front)
    _add_beveled_box(f"{prefix}_part_left", (0.29, 0.31, 0.118), (0.088, -0.075, 0.468), hair_mat, col, head_pivot, bevel_width=0.050, segments=3, rot_euler=(math.radians(-12), math.radians(8), math.radians(-14)))
    _add_beveled_box(f"{prefix}_part_right", (0.19, 0.26, 0.088), (-0.132, -0.065, 0.448), hair_mat, col, head_pivot, bevel_width=0.038, segments=3, rot_euler=(math.radians(-8), math.radians(-14), math.radians(10)))
    _add_beveled_box(f"{prefix}_part_crest", (0.24, 0.20, 0.076), (0.045, -0.145, 0.482), hair_mat, col, head_pivot, bevel_width=0.034, segments=3, rot_euler=(math.radians(-18), math.radians(5), math.radians(-18)))


def _build_kevin_cap_and_hair(prefix: str, hair_mat: bpy.types.Material, cap_mat: bpy.types.Material, cap_accent_mat: bpy.types.Material, col: bpy.types.Collection, head_pivot: bpy.types.Object) -> None:
    # Warm chestnut hair rim peeking cleanly under tilted backwards red baseball cap
    for sx in (-1.0, 1.0):
        _add_beveled_box(f"{prefix}_hair_side_{'l' if sx > 0 else 'r'}", (0.082, 0.21, 0.14), (sx * 0.212, 0.024, 0.315), hair_mat, col, head_pivot, bevel_width=0.032, segments=2)
    _add_beveled_box(f"{prefix}_hair_back_rim", (0.41, 0.12, 0.12), (0.0, 0.205, 0.275), hair_mat, col, head_pivot, bevel_width=0.044, segments=2)
    # Cute peeking front hair rim kept cleanly above brows (Z_local >= 0.402)
    _add_beveled_box(f"{prefix}_hair_bangs", (0.37, 0.14, 0.062), (-0.01, -0.178, 0.418), hair_mat, col, head_pivot, bevel_width=0.026, segments=2, rot_euler=(math.radians(8), 0.0, math.radians(-6)))

    # Tilted backwards red cap pivot parented to head_pivot
    cap_pivot = _make_empty(f"{prefix}_cap_pivot", (0.0, 0.015, 0.398), col, head_pivot, display_size=0.05)
    # Backwards slight tilt + cheeky sideways angle
    cap_pivot.rotation_euler = Euler((math.radians(-9.0), math.radians(7.5), math.radians(14.0)), "XYZ")

    # 6-panel rounded crown hemisphere
    bm = bmesh.new()
    segs = 32
    rings = 10
    r_cap = HEAD_RADIUS + 0.026
    dome_h = 0.205
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for j in range(rings):
        phi = (j / rings) * (math.pi * 0.49)
        rr = r_cap * math.cos(phi)
        zz = dome_h * math.sin(phi)
        row = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            row.append(bm.verts.new((rr * math.cos(ang), rr * math.sin(ang) * 1.04, zz)))
        ring_verts.append(row)
    top_v = bm.verts.new((0.0, 0.0, dome_h))
    for j in range(len(ring_verts) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((ring_verts[j][s], ring_verts[j][sn], ring_verts[j + 1][sn], ring_verts[j + 1][s]))
    last = ring_verts[-1]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((top_v, last[s], last[sn]))
    # Bottom inward rim cap so cap looks thick from underneath
    inner_row = [bm.verts.new((v.co.x * 0.88, v.co.y * 0.88, 0.0)) for v in ring_verts[0]]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((ring_verts[0][sn], ring_verts[0][s], inner_row[s], inner_row[sn]))
    _finalize_mesh(f"{prefix}_cap_crown", bm, cap_mat, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), col, cap_pivot, smooth=True)

    # Subtle sweatband rim stripe matching crown's 1.04 Y-ellipse
    cap_band = _add_cylinder(f"{prefix}_cap_band", r_cap + 0.005, r_cap + 0.002, 0.030, (0.0, 0.0, 0.015), cap_accent_mat, col, cap_pivot, segments=32, bevel_caps=0.004)
    cap_band.scale = (1.0, 1.04, 1.0)
    # Top button finial
    _add_uv_sphere(f"{prefix}_cap_button", 0.025, (0.0, 0.0, dome_h + 0.008), cap_accent_mat, col, cap_pivot, scale=(1.0, 1.0, 0.65), segments=16, rings=10)
    # Backwards visor pointing +Y (curved billed arc)
    bm_v = bmesh.new()
    v_u = 18
    v_v = 5
    grid: list[list[bmesh.types.BMVert]] = []
    thickness = 0.018
    for j in range(v_v + 1):
        t = j / v_v  # 0 at crown edge, 1 at visor tip
        row = []
        half_w = 0.195 - 0.045 * (t ** 1.6)
        y_base = r_cap * 0.82 + t * 0.235
        for i in range(v_u + 1):
            u = (i / v_u) * 2.0 - 1.0
            x = u * half_w
            y = y_base - (u * u) * 0.068 * (1.0 - 0.35 * t)
            z = 0.012 + (1.0 - u * u) * 0.034 - t * 0.032
            row.append(bm_v.verts.new((x, y, z)))
        grid.append(row)
    top_faces = []
    for j in range(v_v):
        for i in range(v_u):
            top_faces.append(bm_v.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])))
    geom = bmesh.ops.extrude_face_region(bm_v, geom=top_faces)
    ex_verts = [e for e in geom["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm_v, vec=Vector((0.0, 0.0, -thickness)), verts=ex_verts)
    _finalize_mesh(f"{prefix}_cap_visor", bm_v, cap_mat, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), col, cap_pivot, smooth=True)


# ---------------------------------------------------------------------------
# Public character builder
# ---------------------------------------------------------------------------

def build_r6_character(
    char_id: str,
    config: Mapping[str, object],
    expression_paths: Mapping[str, Path],
    parent_collection: bpy.types.Collection | None = None,
) -> R6Character:
    """Build a stylized Roblox R6+ hero rig with 14 curved cylindrical face decals."""
    if parent_collection is None:
        parent_collection = bpy.context.scene.collection

    display_name = str(config.get("name", char_id.title()))
    outfit = str(config.get("outfit", "tshirt")).lower()

    # Palette selection matching Leo/Max/Kevin defaults
    if outfit == "hoodie":
        def_shirt = (0.10, 0.64, 0.38)
        def_pants = (0.17, 0.21, 0.27)
        def_shoes = (0.12, 0.62, 0.39)
        def_hair = (0.31, 0.19, 0.11)
    elif outfit == "tshirt_cap":
        def_shirt = (0.98, 0.44, 0.10)
        def_pants = (0.19, 0.36, 0.62)
        def_shoes = (0.98, 0.80, 0.16)
        def_hair = (0.36, 0.22, 0.12)
    else:
        def_shirt = (0.14, 0.40, 0.88)
        def_pants = (0.18, 0.20, 0.24)
        def_shoes = (0.16, 0.44, 0.90)
        def_hair = (0.11, 0.11, 0.14)

    skin_srgb = _pick_color(config, ("skin_color", "skin"), (0.98, 0.81, 0.66))
    shirt_srgb = _pick_color(config, ("shirt_color", "torso_color", "shirt"), def_shirt)
    pants_srgb = _pick_color(config, ("pants_color", "leg_color", "pants"), def_pants)
    shoe_srgb = _pick_color(config, ("shoe_color", "shoes_color", "shoes"), def_shoes)
    hair_srgb = _pick_color(config, ("hair_color", "hair"), def_hair)
    cap_srgb = _pick_color(config, ("cap_color", "hat_color", "cap"), (0.86, 0.13, 0.15))

    # Create character collection
    col_name = f"Char_{char_id}"
    col = bpy.data.collections.new(col_name)
    parent_collection.children.link(col)

    # Materials
    m_skin = make_plastic_material(f"{char_id}_skin", skin_srgb, roughness=0.34, specular=0.45, coat_weight=0.08)
    m_shirt = make_plastic_material(f"{char_id}_shirt", shirt_srgb, roughness=0.52, specular=0.32, coat_weight=0.02)
    m_shirt_dark = make_plastic_material(f"{char_id}_shirt_dark", _darken(shirt_srgb, 0.68), roughness=0.58, specular=0.28, coat_weight=0.0)
    m_shirt_hi = make_plastic_material(f"{char_id}_shirt_hi", _lighten(shirt_srgb, 0.28), roughness=0.48, specular=0.34, coat_weight=0.02)
    m_pants = make_plastic_material(f"{char_id}_pants", pants_srgb, roughness=0.62, specular=0.24, coat_weight=0.0)
    m_cuff = make_plastic_material(f"{char_id}_cuff", _lighten(pants_srgb, 0.26), roughness=0.60, specular=0.25, coat_weight=0.0)
    m_shoe = make_plastic_material(f"{char_id}_shoe", shoe_srgb, roughness=0.28, specular=0.58, coat_weight=0.20)
    m_shoe_acc = make_plastic_material(f"{char_id}_shoe_acc", _darken(shoe_srgb, 0.52), roughness=0.35, specular=0.48, coat_weight=0.10)
    m_white = make_plastic_material(f"{char_id}_white", (0.95, 0.96, 0.98), roughness=0.28, specular=0.50, coat_weight=0.10)
    m_belt = make_plastic_material(f"{char_id}_belt", (0.14, 0.12, 0.11), roughness=0.38, specular=0.48, coat_weight=0.12)
    m_metal = make_plastic_material(f"{char_id}_metal", (0.82, 0.85, 0.89), roughness=0.22, specular=0.65, metallic=0.88, coat_weight=0.10)
    m_dark = make_plastic_material(f"{char_id}_dark", (0.11, 0.12, 0.15), roughness=0.34, specular=0.52, coat_weight=0.12)
    m_hair = make_plastic_material(f"{char_id}_hair", hair_srgb, roughness=0.40, specular=0.48, coat_weight=0.15)
    m_cap = make_plastic_material(f"{char_id}_cap", cap_srgb, roughness=0.46, specular=0.38, coat_weight=0.06)
    m_gold = make_plastic_material(f"{char_id}_gold", (0.99, 0.82, 0.18), roughness=0.24, specular=0.65, metallic=0.45, coat_weight=0.22)
    m_cyan = make_plastic_material(f"{char_id}_accent_cyan", (0.18, 0.92, 0.82), roughness=0.22, specular=0.60, emission_color=(0.18, 0.92, 0.82), emission_strength=0.9)

    # Rig pivot hierarchy
    root = _make_empty(f"{char_id}_root", (0.0, 0.0, 0.0), col, None, display_size=0.16)
    torso_pivot = _make_empty(f"{char_id}_torso_pivot", (0.0, 0.0, TORSO_PIVOT_Z), col, root, display_size=0.10)
    leg_l_pivot = _make_empty(f"{char_id}_leg_l_pivot", (LEG_X, 0.0, LEG_H), col, root, display_size=0.08)
    leg_r_pivot = _make_empty(f"{char_id}_leg_r_pivot", (-LEG_X, 0.0, LEG_H), col, root, display_size=0.08)
    arm_l_pivot = _make_empty(f"{char_id}_arm_l_pivot", (ARM_PIVOT_X, 0.0, ARM_PIVOT_Z - TORSO_PIVOT_Z), col, torso_pivot, display_size=0.08)
    arm_r_pivot = _make_empty(f"{char_id}_arm_r_pivot", (-ARM_PIVOT_X, 0.0, ARM_PIVOT_Z - TORSO_PIVOT_Z), col, torso_pivot, display_size=0.08)
    head_pivot = _make_empty(f"{char_id}_head_pivot", (0.0, 0.0, HEAD_PIVOT_Z - TORSO_PIVOT_Z), col, torso_pivot, display_size=0.09)

    # --- Legs & Two-Tone Sneakers (exact Z=0.000 ground contact) ---
    pant_top = 0.0  # relative to leg pivot at Z=0.62
    pant_bot = -LEG_H + 0.148
    pant_h = pant_top - pant_bot
    for side, lp in (("l", leg_l_pivot), ("r", leg_r_pivot)):
        _add_beveled_box(f"{char_id}_leg_{side}", (LEG_W, LEG_D, pant_h), (0.0, 0.0, pant_bot + pant_h * 0.5), m_pants, col, lp, bevel_width=0.024, segments=3)
        if outfit == "tshirt_cap":
            # Crisp folded denim cuff trim on Kevin's jeans
            _add_beveled_box(f"{char_id}_leg_{side}_cuff", (LEG_W + 0.018, LEG_D + 0.018, 0.052), (0.0, 0.0, pant_bot + 0.022), m_cuff, col, lp, bevel_width=0.012, segments=2)
        _add_sneaker(f"{char_id}_shoe_{side}", lp, m_shoe, m_shoe_acc, m_white, col)

    # --- Torso Base + Belt + Neck ---
    _add_beveled_box(f"{char_id}_torso", (TORSO_W, TORSO_D, TORSO_H), (0.0, 0.0, TORSO_H * 0.5), m_shirt, col, torso_pivot, bevel_width=0.032, segments=3)
    # Waist belt & brushed metal buckle
    _add_beveled_box(f"{char_id}_belt", (TORSO_W + 0.018, TORSO_D + 0.018, 0.048), (0.0, 0.0, 0.020), m_belt, col, torso_pivot, bevel_width=0.010, segments=2)
    _add_beveled_box(f"{char_id}_buckle", (0.092, 0.024, 0.062), (0.0, -TORSO_D * 0.5 - 0.012, 0.020), m_metal, col, torso_pivot, bevel_width=0.008, segments=2)
    _add_beveled_box(f"{char_id}_buckle_in", (0.052, 0.026, 0.032), (0.0, -TORSO_D * 0.5 - 0.013, 0.020), m_belt, col, torso_pivot, bevel_width=0.005, segments=1)
    # Neck cylinder
    _add_cylinder(f"{char_id}_neck", 0.092, 0.090, 0.115, (0.0, 0.0, TORSO_H + 0.045), m_skin, col, torso_pivot, segments=24, bevel_caps=0.006)

    # --- Outfit-specific Torso & Arm details ---
    if outfit == "hoodie":
        # Ribbed bottom hem trim
        _add_beveled_box(f"{char_id}_hoodie_hem", (TORSO_W + 0.016, TORSO_D + 0.016, 0.058), (0.0, 0.0, 0.072), m_shirt_dark, col, torso_pivot, bevel_width=0.014, segments=2)
        # Front kangaroo pocket
        _add_beveled_box(f"{char_id}_pocket", (0.335, 0.046, 0.185), (0.0, -TORSO_D * 0.5 - 0.014, 0.185), m_shirt_dark, col, torso_pivot, bevel_width=0.022, segments=3)
        _add_beveled_box(f"{char_id}_pocket_top", (0.255, 0.048, 0.040), (0.0, -TORSO_D * 0.5 - 0.016, 0.270), m_shirt_hi, col, torso_pivot, bevel_width=0.012, segments=2)
        # Snug low collar (sits at world Z 1.21..1.255, safely below head chin at 1.27!)
        _add_cylinder(f"{char_id}_collar", 0.158, 0.148, 0.046, (0.0, 0.0, TORSO_H + 0.012), m_shirt_dark, col, torso_pivot, segments=32, bevel_caps=0.014)
        # Folded hood behind neck (kept strictly behind +Y so head tilts back cleanly)
        _add_beveled_box(f"{char_id}_hood_back", (0.34, 0.135, 0.13), (0.0, 0.175, TORSO_H + 0.032), m_shirt_dark, col, torso_pivot, bevel_width=0.052, segments=3, rot_euler=(math.radians(18), 0.0, 0.0))
        # White drawstrings with tiny silver aglets
        for sx in (-1.0, 1.0):
            dx = sx * 0.068
            pts = [(dx, -0.138, TORSO_H - 0.010), (dx + sx * 0.008, -0.156, TORSO_H - 0.085), (dx + sx * 0.004, -0.158, TORSO_H - 0.225)]
            _add_tube_along_points(f"{char_id}_drawstring_{'l' if sx > 0 else 'r'}", pts, 0.009, m_white, col, torso_pivot, sides=10)
            _add_cylinder(f"{char_id}_aglet_{'l' if sx > 0 else 'r'}", 0.012, 0.012, 0.030, (dx + sx * 0.004, -0.158, TORSO_H - 0.238), m_metal, col, torso_pivot, segments=14, bevel_caps=0.003)
        # Stylish headphones resting around neck
        arc_pts = []
        for i in range(15):
            ang = math.radians(-20.0 + i * (220.0 / 14.0))
            arc_pts.append((0.172 * math.cos(ang), 0.145 * math.sin(ang) + 0.020, TORSO_H + 0.020 - 0.010 * math.sin(ang)))
        _add_tube_along_points(f"{char_id}_hp_band", arc_pts, 0.018, m_dark, col, torso_pivot, sides=14)
        for sx in (-1.0, 1.0):
            tag = "l" if sx > 0 else "r"
            _add_cylinder(f"{char_id}_hp_cup_{tag}", 0.062, 0.056, 0.048, (sx * 0.155, -0.095, TORSO_H - 0.008), m_dark, col, torso_pivot, segments=24, rot_euler=(math.radians(78), 0.0, sx * math.radians(22)), bevel_caps=0.014)
            _add_cylinder(f"{char_id}_hp_glow_{tag}", 0.042, 0.042, 0.052, (sx * 0.156, -0.097, TORSO_H - 0.008), m_cyan, col, torso_pivot, segments=22, rot_euler=(math.radians(78), 0.0, sx * math.radians(22)), bevel_caps=0.006)
        # Long hoodie sleeves + ribbed wrist cuffs + chunky skin hands
        for side, ap in (("l", arm_l_pivot), ("r", arm_r_pivot)):
            _add_uv_sphere(f"{char_id}_shoulder_{side}", ARM_W * 0.50, (0.0, 0.0, 0.01), m_shirt, col, ap, scale=(1.02, 1.08, 0.85))
            _add_beveled_box(f"{char_id}_arm_{side}_sleeve", (ARM_W, ARM_D, 0.415), (0.0, 0.0, -0.205), m_shirt, col, ap, bevel_width=0.026, segments=3)
            _add_beveled_box(f"{char_id}_arm_{side}_cuff", (ARM_W + 0.014, ARM_D + 0.014, 0.050), (0.0, 0.0, -0.422), m_shirt_dark, col, ap, bevel_width=0.014, segments=2)
            _add_beveled_box(f"{char_id}_arm_{side}_hand", (ARM_W * 0.90, ARM_D * 0.88, 0.112), (0.0, 0.0, -0.492), m_skin, col, ap, bevel_width=0.026, segments=3)

    elif outfit == "tshirt_cap":
        # Snug ribbed orange crew collar
        _add_cylinder(f"{char_id}_collar", 0.145, 0.138, 0.042, (0.0, 0.0, TORSO_H + 0.010), m_shirt_dark, col, torso_pivot, segments=28, bevel_caps=0.012)
        # Goofy chunky star badge decal on chest
        _add_star_badge(f"{char_id}_badge", (0.0, -TORSO_D * 0.5 - 0.008, 0.365), m_gold, m_white, m_shirt_dark, col, torso_pivot)
        # Short sleeves + bare skin forearms
        for side, ap in (("l", arm_l_pivot), ("r", arm_r_pivot)):
            _add_uv_sphere(f"{char_id}_shoulder_{side}", ARM_W * 0.50, (0.0, 0.0, 0.01), m_shirt, col, ap, scale=(1.02, 1.08, 0.85))
            _add_beveled_box(f"{char_id}_arm_{side}_sleeve", (ARM_W + 0.010, ARM_D + 0.010, 0.215), (0.0, 0.0, -0.105), m_shirt, col, ap, bevel_width=0.024, segments=3)
            _add_beveled_box(f"{char_id}_arm_{side}_cuff", (ARM_W + 0.018, ARM_D + 0.018, 0.026), (0.0, 0.0, -0.210), m_shirt_dark, col, ap, bevel_width=0.008, segments=2)
            _add_beveled_box(f"{char_id}_arm_{side}_forearm", (ARM_W * 0.90, ARM_D * 0.88, 0.340), (0.0, 0.0, -0.376), m_skin, col, ap, bevel_width=0.026, segments=3)

    else:
        # Max ("tshirt"): royal blue jacket-style short-sleeve tee with dark collar, center zipper stripe, chest pocket
        _add_cylinder(f"{char_id}_collar", 0.150, 0.142, 0.044, (0.0, 0.0, TORSO_H + 0.012), m_dark, col, torso_pivot, segments=28, bevel_caps=0.012)
        # Center zipper placket & metallic zipper stripe
        _add_beveled_box(f"{char_id}_placket", (0.042, 0.020, TORSO_H - 0.065), (0.0, -TORSO_D * 0.5 - 0.006, TORSO_H * 0.5 + 0.010), m_dark, col, torso_pivot, bevel_width=0.005, segments=1)
        _add_beveled_box(f"{char_id}_zipper", (0.014, 0.024, TORSO_H - 0.072), (0.0, -TORSO_D * 0.5 - 0.009, TORSO_H * 0.5 + 0.010), m_metal, col, torso_pivot, bevel_width=0.003, segments=1)
        _add_beveled_box(f"{char_id}_zip_pull", (0.022, 0.028, 0.036), (0.0, -TORSO_D * 0.5 - 0.014, TORSO_H - 0.088), m_metal, col, torso_pivot, bevel_width=0.004, segments=1)
        # Subtle jacket shoulder accent bars
        for sx in (-1.0, 1.0):
            _add_beveled_box(f"{char_id}_seam_{'l' if sx > 0 else 'r'}", (0.016, TORSO_D + 0.010, 0.018), (sx * 0.165, 0.0, TORSO_H - 0.002), m_shirt_hi, col, torso_pivot, bevel_width=0.004, segments=1)
        # Left chest pocket with crisp trim accent
        _add_beveled_box(f"{char_id}_chest_pkt", (0.118, 0.024, 0.112), (0.132, -TORSO_D * 0.5 - 0.009, 0.402), m_shirt_dark, col, torso_pivot, bevel_width=0.008, segments=2)
        _add_beveled_box(f"{char_id}_chest_pkt_trim", (0.122, 0.028, 0.022), (0.132, -TORSO_D * 0.5 - 0.011, 0.452), m_white, col, torso_pivot, bevel_width=0.005, segments=1)
        # Short sleeves + bare forearms
        for side, ap in (("l", arm_l_pivot), ("r", arm_r_pivot)):
            _add_uv_sphere(f"{char_id}_shoulder_{side}", ARM_W * 0.50, (0.0, 0.0, 0.01), m_shirt, col, ap, scale=(1.02, 1.08, 0.85))
            _add_beveled_box(f"{char_id}_arm_{side}_sleeve", (ARM_W + 0.010, ARM_D + 0.010, 0.225), (0.0, 0.0, -0.110), m_shirt, col, ap, bevel_width=0.024, segments=3)
            _add_beveled_box(f"{char_id}_arm_{side}_cuff", (ARM_W + 0.018, ARM_D + 0.018, 0.026), (0.0, 0.0, -0.220), m_dark, col, ap, bevel_width=0.008, segments=2)
            _add_beveled_box(f"{char_id}_arm_{side}_forearm", (ARM_W * 0.90, ARM_D * 0.88, 0.330), (0.0, 0.0, -0.381), m_skin, col, ap, bevel_width=0.026, segments=3)

    # --- Head + Hair / Backwards Cap ---
    _add_roblox_head(f"{char_id}_head", m_skin, col, head_pivot)
    if outfit == "hoodie":
        _build_leo_quiff_hair(char_id, m_hair, col, head_pivot)
    elif outfit == "tshirt_cap":
        _build_kevin_cap_and_hair(char_id, m_hair, m_cap, m_white, col, head_pivot)
    else:
        _build_max_sidepart_hair(char_id, m_hair, col, head_pivot)

    # --- Curved cylindrical face decals facing -Y ---
    decal_mesh_template = _build_face_decal_mesh(f"{char_id}_face_decal_mesh")
    face_decals: dict[str, bpy.types.Object] = {}
    for expr_name, png_path in expression_paths.items():
        mesh_copy = decal_mesh_template.copy()
        mesh_copy.name = f"{char_id}_face_{expr_name}_mesh"
        mat = _make_face_decal_material(f"{char_id}_face_{expr_name}_mat", Path(png_path))
        mesh_copy.materials.clear()
        mesh_copy.materials.append(mat)
        obj = bpy.data.objects.new(f"{char_id}_face_{expr_name}", mesh_copy)
        obj.visible_shadow = False
        _link_obj(obj, col, head_pivot)
        is_default = expr_name == "neutral"
        obj.hide_render = not is_default
        obj.hide_viewport = not is_default
        face_decals[expr_name] = obj

    # Remove unused template mesh datablock
    if decal_mesh_template.users == 0:
        bpy.data.meshes.remove(decal_mesh_template)

    return R6Character(
        name=display_name,
        collection=col,
        root=root,
        torso_pivot=torso_pivot,
        head_pivot=head_pivot,
        arm_l_pivot=arm_l_pivot,
        arm_r_pivot=arm_r_pivot,
        leg_l_pivot=leg_l_pivot,
        leg_r_pivot=leg_r_pivot,
        face_decals=face_decals,
    )
