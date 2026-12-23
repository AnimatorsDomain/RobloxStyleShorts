"""Blocky Roblox-style R6 character rig builder for Blender 5.3+.

Constructs a clean hierarchical pivot rig (root -> torso_pivot -> head_pivot,
arm_l_pivot, arm_r_pivot, leg_l_pivot, leg_r_pivot) using only beveled boxes
and cylinders (zero Booleans, zero legacy use_auto_smooth). Face expressions
are curved decals wrapped just in front of the head with constant-keyframe
visibility toggling (`hide_render` and `hide_viewport`).

Coordinate convention (character rest pose):
  - Character faces -Y (toward default camera positioned at negative Y).
  - Up is +Z; feet touch Z = 0.0.
  - Character's RIGHT arm/leg are at -X (viewer's left).
  - Character's LEFT arm/leg are at +X (viewer's right).
  - Rotating an arm pivot negatively around X swings the arm FORWARD (-Y) and UP.
  - Rotating arm_r_pivot positively around Y flares the right arm outward (-X).
  - Rotating arm_l_pivot negatively around Y flares the left arm outward (+X).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import bmesh
import bpy


@dataclass
class R6Character:
    """Handle to an instantiated R6 character rig."""

    name: str
    collection: bpy.types.Collection
    root: bpy.types.Object
    torso_pivot: bpy.types.Object
    head_pivot: bpy.types.Object
    arm_l_pivot: bpy.types.Object
    arm_r_pivot: bpy.types.Object
    leg_l_pivot: bpy.types.Object
    leg_r_pivot: bpy.types.Object
    face_decals: Dict[str, bpy.types.Object] = field(default_factory=dict)


def srgb_to_linear(rgb: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Convert an sRGB 0..1 RGB tuple to Blender scene-linear RGB."""

    def _c(x: float) -> float:
        x = max(0.0, min(1.0, float(x)))
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    return (_c(rgb[0]), _c(rgb[1]), _c(rgb[2]))


def make_plastic_material(
    name: str,
    color_rgb: Tuple[float, float, float],
    roughness: float = 0.30,
    specular: float = 0.45,
) -> bpy.types.Material:
    """Create a glossy stylized toy-plastic Principled BSDF material (accepts sRGB)."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    lin = srgb_to_linear(color_rgb)
    bsdf.inputs["Base Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = specular

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_face_decal_material(name: str, image_path: Path) -> bpy.types.Material:
    """Create a transparent alpha-masked Principled BSDF decal material."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    bsdf.inputs["Roughness"].default_value = 0.24
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = (-220, 0)
    tex.extension = "CLIP"
    tex.interpolation = "Linear"

    abs_path = str(Path(image_path).resolve())
    img = bpy.data.images.load(abs_path, check_existing=True)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    tex.image = img

    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat


def _link(obj: bpy.types.Object, collection: bpy.types.Collection) -> bpy.types.Object:
    collection.objects.link(obj)
    return obj


def _create_empty(
    name: str,
    location: Tuple[float, float, float],
    parent: Optional[bpy.types.Object],
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = "PLAIN_AXES"
    empty.empty_display_size = 0.12
    empty.location = location
    empty.rotation_mode = "XYZ"
    if parent is not None:
        empty.parent = parent
    return _link(empty, collection)


def _apply_smooth_with_weighted_normals(obj: bpy.types.Object) -> None:
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    try:
        mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        mod.mode = "FACE_AREA"
        mod.keep_sharp = False
    except Exception:
        pass


def _create_beveled_box(
    name: str,
    size: Tuple[float, float, float],
    offset: Tuple[float, float, float],
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    collection: bpy.types.Collection,
    bevel: float = 0.03,
    segments: int = 3,
    rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel > 0.0:
        max_bevel = min(size) * 0.42
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, max_bevel),
            segments=segments,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    if offset != (0.0, 0.0, 0.0):
        bmesh.ops.translate(bm, vec=offset, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = rotation
    _apply_smooth_with_weighted_normals(obj)
    return _link(obj, collection)


def _create_cylinder_part(
    name: str,
    radius: float,
    depth: float,
    offset: Tuple[float, float, float],
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    collection: bpy.types.Collection,
    verts: int = 32,
    bevel: float = 0.02,
    bevel_segments: int = 5,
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
    if bevel > 0.0:
        cap_edges = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        if cap_edges:
            bmesh.ops.bevel(
                bm,
                geom=cap_edges,
                offset=min(bevel, radius * 0.4, depth * 0.4),
                segments=bevel_segments,
                profile=0.5,
                affect="EDGES",
                clamp_overlap=True,
            )
    if offset != (0.0, 0.0, 0.0):
        bmesh.ops.translate(bm, vec=offset, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = rotation
    _apply_smooth_with_weighted_normals(obj)
    return _link(obj, collection)


def _create_face_decal_patch(
    name: str,
    head_radius: float,
    head_height: float,
    mat: bpy.types.Material,
    head_pivot: bpy.types.Object,
    collection: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a cylindrical decal patch facing -Y wrapped onto the R6 head."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    arc_r = head_radius + 0.0045
    arc_half = math.radians(46.0)
    z0 = head_height * 0.14
    z1 = head_height * 0.86
    cols = 20

    bottom_verts = []
    top_verts = []
    for i in range(cols + 1):
        u = i / cols
        phi = -arc_half + (2.0 * arc_half) * u
        x = arc_r * math.sin(phi)
        y = -arc_r * math.cos(phi)
        bottom_verts.append(bm.verts.new((x, y, z0)))
        top_verts.append(bm.verts.new((x, y, z1)))

    for i in range(cols):
        u0 = i / cols
        u1 = (i + 1) / cols
        # Winding (v00, v10, v11, v01): (+X) x (+Z) = (-Y) outward normal toward camera.
        face = bm.faces.new((bottom_verts[i], bottom_verts[i + 1], top_verts[i + 1], top_verts[i]))
        face.smooth = True
        uvs = ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))
        for loop, uv in zip(face.loops, uvs):
            loop[uv_layer].uv = uv

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = head_pivot
    obj.rotation_mode = "XYZ"
    # Prevent transparent decal rectangle from casting a box shadow onto the head.
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    return _link(obj, collection)


def _add_stylized_hair(
    prefix: str,
    outfit: str,
    head_radius: float,
    head_height: float,
    hair_mat: bpy.types.Material,
    head_pivot: bpy.types.Object,
    collection: bpy.types.Collection,
    cap_mat: Optional[bpy.types.Material] = None,
) -> None:
    """Build simple blocky Roblox-inspired hair caps and optional goofy cap from beveled boxes."""
    top_z = head_height - 0.06
    if outfit == "hoodie":
        # Neat swept-up quiff silhouette for Leo (the normal straight man)
        _create_beveled_box(
            f"{prefix}_HairCap",
            size=(head_radius * 2.12, head_radius * 2.08, 0.16),
            offset=(0.0, 0.02, top_z + 0.04),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.04,
            segments=3,
        )
        _create_beveled_box(
            f"{prefix}_HairBack",
            size=(head_radius * 2.06, 0.16, 0.30),
            offset=(0.0, head_radius * 0.88, head_height * 0.58),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.035,
            segments=2,
        )
        _create_beveled_box(
            f"{prefix}_HairQuiff",
            size=(0.38, 0.24, 0.14),
            offset=(0.04, -0.14, top_z + 0.11),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.04,
            segments=3,
            rotation=(math.radians(-16.0), math.radians(-10.0), 0.0),
        )
    elif outfit == "tshirt_cap" and cap_mat is not None:
        # Goofy tufts peeking out + slightly tilted backwards baseball cap for Kevin (the dimwit)
        _create_beveled_box(
            f"{prefix}_HairRim",
            size=(head_radius * 2.08, head_radius * 2.02, 0.13),
            offset=(0.0, 0.03, top_z + 0.01),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.035,
            segments=2,
        )
        _create_beveled_box(
            f"{prefix}_CapCrown",
            size=(head_radius * 2.22, head_radius * 2.20, 0.20),
            offset=(0.0, 0.01, top_z + 0.09),
            mat=cap_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.06,
            segments=3,
            rotation=(math.radians(-6.0), math.radians(5.0), 0.0),
        )
        # Sideways/backwards visor brim sticking out playfully to the right/back
        _create_beveled_box(
            f"{prefix}_CapVisor",
            size=(0.38, 0.28, 0.055),
            offset=(0.24, 0.18, top_z + 0.04),
            mat=cap_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.02,
            segments=2,
            rotation=(math.radians(-8.0), math.radians(10.0), math.radians(-42.0)),
        )
        _create_cylinder_part(
            f"{prefix}_CapButton",
            radius=0.045,
            depth=0.04,
            offset=(0.0, 0.01, top_z + 0.20),
            mat=cap_mat,
            parent=head_pivot,
            collection=collection,
            verts=14,
            bevel=0.01,
            bevel_segments=2,
        )
    else:
        # Neat side-parted blocky hair silhouette for Max (a little bit dumb)
        _create_beveled_box(
            f"{prefix}_HairCap",
            size=(head_radius * 2.14, head_radius * 2.08, 0.15),
            offset=(0.0, 0.02, top_z + 0.03),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.04,
            segments=3,
        )
        _create_beveled_box(
            f"{prefix}_HairBack",
            size=(head_radius * 2.06, 0.15, 0.32),
            offset=(0.0, head_radius * 0.90, head_height * 0.56),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.035,
            segments=2,
        )
        _create_beveled_box(
            f"{prefix}_HairSwoosh",
            size=(0.45, 0.18, 0.11),
            offset=(-0.05, -0.18, top_z + 0.05),
            mat=hair_mat,
            parent=head_pivot,
            collection=collection,
            bevel=0.035,
            segments=3,
            rotation=(math.radians(10.0), math.radians(12.0), 0.0),
        )


def build_r6_character(
    char_id: str,
    config: Mapping[str, object],
    expression_paths: Mapping[str, Path],
    parent_collection: bpy.types.Collection,
) -> R6Character:
    """Instantiate one blocky R6 character rig and return pivot handles."""
    display = str(config.get("display_name", char_id.title()))
    outfit = str(config.get("outfit", "tshirt")).lower()
    shirt_rgb = tuple(config.get("shirt_color", (0.85, 0.15, 0.18)))
    accent_rgb = tuple(config.get("shirt_accent_color", (0.65, 0.09, 0.11)))
    pants_rgb = tuple(config.get("pants_color", (0.16, 0.22, 0.34)))
    skin_rgb = tuple(config.get("skin_color", (0.97, 0.80, 0.55)))
    hair_rgb = tuple(config.get("hair_color", (0.20, 0.12, 0.06)))
    shoe_rgb = tuple(config.get("shoe_color", (0.92, 0.92, 0.95)))
    cap_rgb = tuple(config.get("cap_color", (0.92, 0.16, 0.16)))

    col = bpy.data.collections.new(f"Char_{display}")
    parent_collection.children.link(col)

    shirt_mat = make_plastic_material(f"{char_id}_ShirtMat", shirt_rgb, roughness=0.40)
    accent_mat = make_plastic_material(f"{char_id}_AccentMat", accent_rgb, roughness=0.45)
    pants_mat = make_plastic_material(f"{char_id}_PantsMat", pants_rgb, roughness=0.46)
    skin_mat = make_plastic_material(f"{char_id}_SkinMat", skin_rgb, roughness=0.30)
    hair_mat = make_plastic_material(f"{char_id}_HairMat", hair_rgb, roughness=0.36)
    shoe_mat = make_plastic_material(f"{char_id}_ShoeMat", shoe_rgb, roughness=0.35)
    cap_mat = make_plastic_material(f"{char_id}_CapMat", cap_rgb, roughness=0.32) if outfit == "tshirt_cap" else None
    string_mat = make_plastic_material(f"{char_id}_StringMat", (0.96, 0.96, 0.98), roughness=0.50)

    # Classic R6 proportions scaled at 1 stud = 0.40m (character ~2.08m tall)
    leg_w, leg_d, leg_h = 0.38, 0.39, 0.80
    torso_w, torso_d, torso_h = 0.80, 0.40, 0.80
    arm_w, arm_d, arm_h = 0.38, 0.38, 0.80
    head_r, head_h = 0.25, 0.48

    root = _create_empty(f"{char_id}_Root", (0.0, 0.0, 0.0), None, col)
    torso_pivot = _create_empty(f"{char_id}_TorsoPivot", (0.0, 0.0, leg_h), root, col)

    # Legs (hip pivots at Z = 0.80 so feet touch Z = 0.0)
    leg_r_pivot = _create_empty(f"{char_id}_LegRPivot", (-0.20, 0.0, leg_h), root, col)
    leg_l_pivot = _create_empty(f"{char_id}_LegLPivot", (0.20, 0.0, leg_h), root, col)

    for tag, leg_pivot in (("R", leg_r_pivot), ("L", leg_l_pivot)):
        _create_beveled_box(
            f"{char_id}_Leg{tag}",
            size=(leg_w, leg_d, leg_h - 0.08),
            offset=(0.0, 0.0, -(leg_h - 0.08) * 0.5),
            mat=pants_mat,
            parent=leg_pivot,
            collection=col,
            bevel=0.028,
            segments=3,
        )
        _create_beveled_box(
            f"{char_id}_Shoe{tag}",
            size=(leg_w + 0.015, leg_d + 0.06, 0.11),
            offset=(0.0, -0.025, -leg_h + 0.055),
            mat=shoe_mat,
            parent=leg_pivot,
            collection=col,
            bevel=0.024,
            segments=2,
        )

    # Torso
    _create_beveled_box(
        f"{char_id}_Torso",
        size=(torso_w, torso_d, torso_h),
        offset=(0.0, 0.0, torso_h * 0.5),
        mat=shirt_mat,
        parent=torso_pivot,
        collection=col,
        bevel=0.032,
        segments=3,
    )

    if outfit == "hoodie":
        # Kangaroo pocket + hood collar + folded hood + drawstrings
        _create_beveled_box(
            f"{char_id}_Pocket",
            size=(0.54, 0.07, 0.24),
            offset=(0.0, -torso_d * 0.5 - 0.012, 0.22),
            mat=accent_mat,
            parent=torso_pivot,
            collection=col,
            bevel=0.02,
            segments=2,
        )
        _create_beveled_box(
            f"{char_id}_HoodBack",
            size=(0.54, 0.16, 0.18),
            offset=(0.0, torso_d * 0.58, torso_h - 0.02),
            mat=accent_mat,
            parent=torso_pivot,
            collection=col,
            bevel=0.045,
            segments=3,
            rotation=(math.radians(24.0), 0.0, 0.0),
        )
        _create_cylinder_part(
            f"{char_id}_HoodCollar",
            radius=0.22,
            depth=0.048,
            offset=(0.0, 0.02, torso_h + 0.005),
            mat=accent_mat,
            parent=torso_pivot,
            collection=col,
            verts=24,
            bevel=0.015,
            bevel_segments=3,
        )
        for sx in (-0.075, 0.075):
            _create_cylinder_part(
                f"{char_id}_Drawstring_{'L' if sx > 0 else 'R'}",
                radius=0.013,
                depth=0.20,
                offset=(sx, -torso_d * 0.5 - 0.008, torso_h - 0.14),
                mat=string_mat,
                parent=torso_pivot,
                collection=col,
                verts=10,
                bevel=0.004,
                bevel_segments=1,
            )
    else:
        _create_cylinder_part(
            f"{char_id}_Collar",
            radius=0.23,
            depth=0.05,
            offset=(0.0, 0.0, torso_h + 0.005),
            mat=accent_mat,
            parent=torso_pivot,
            collection=col,
            verts=24,
            bevel=0.015,
            bevel_segments=2,
        )

    # Shoulder pivots at upper side of torso so raised arms stay cleanly attached
    shoulder_x = torso_w * 0.5 + arm_w * 0.5 + 0.01
    shoulder_z = torso_h - 0.16
    arm_r_pivot = _create_empty(f"{char_id}_ArmRPivot", (-shoulder_x, 0.0, shoulder_z), torso_pivot, col)
    arm_l_pivot = _create_empty(f"{char_id}_ArmLPivot", (shoulder_x, 0.0, shoulder_z), torso_pivot, col)

    for tag, arm_pivot in (("R", arm_r_pivot), ("L", arm_l_pivot)):
        if outfit == "hoodie":
            # Long red sleeve with skin-tone blocky hand tip
            _create_beveled_box(
                f"{char_id}_ArmSleeve{tag}",
                size=(arm_w, arm_d, arm_h - 0.18),
                offset=(0.0, 0.0, 0.16 - (arm_h - 0.18) * 0.5),
                mat=shirt_mat,
                parent=arm_pivot,
                collection=col,
                bevel=0.03,
                segments=3,
            )
            _create_beveled_box(
                f"{char_id}_Hand{tag}",
                size=(arm_w - 0.03, arm_d - 0.03, 0.21),
                offset=(0.0, 0.0, 0.16 - (arm_h - 0.10)),
                mat=skin_mat,
                parent=arm_pivot,
                collection=col,
                bevel=0.03,
                segments=3,
            )
        else:
            # Short-sleeve blue cuff + bare skin forearm/hand
            _create_beveled_box(
                f"{char_id}_ArmSleeve{tag}",
                size=(arm_w + 0.012, arm_d + 0.012, 0.30),
                offset=(0.0, 0.0, 0.16 - 0.15),
                mat=shirt_mat,
                parent=arm_pivot,
                collection=col,
                bevel=0.03,
                segments=3,
            )
            _create_beveled_box(
                f"{char_id}_ArmSkin{tag}",
                size=(arm_w - 0.02, arm_d - 0.02, 0.54),
                offset=(0.0, 0.0, 0.16 - 0.27 - 0.26),
                mat=skin_mat,
                parent=arm_pivot,
                collection=col,
                bevel=0.03,
                segments=3,
            )

    # Neck pivot & iconic beveled cylindrical R6 head
    head_pivot = _create_empty(f"{char_id}_HeadPivot", (0.0, 0.0, torso_h), torso_pivot, col)
    _create_cylinder_part(
        f"{char_id}_Head",
        radius=head_r,
        depth=head_h,
        offset=(0.0, 0.0, head_h * 0.5 + 0.01),
        mat=skin_mat,
        parent=head_pivot,
        collection=col,
        verts=36,
        bevel=0.085,
        bevel_segments=6,
    )
    _add_stylized_hair(char_id, outfit, head_r, head_h + 0.01, hair_mat, head_pivot, col, cap_mat=cap_mat)

    # Swappable transparent face decals wrapped cleanly onto front (-Y) of head
    face_decals: Dict[str, bpy.types.Object] = {}
    for expr_name, png_path in sorted(expression_paths.items()):
        mat = make_face_decal_material(f"{char_id}_Face_{expr_name}", png_path)
        decal = _create_face_decal_patch(
            f"{char_id}_Face_{expr_name}",
            head_radius=head_r,
            head_height=head_h + 0.02,
            mat=mat,
            head_pivot=head_pivot,
            collection=col,
        )
        face_decals[expr_name] = decal

    return R6Character(
        name=char_id,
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
