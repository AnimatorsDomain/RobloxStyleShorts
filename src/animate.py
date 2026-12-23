"""Animation, camera cuts, preview contact-sheet, and Cycles render pipeline.

Reads shot_list.json, builds the stylized town set and R6 characters, applies
pose presets, breathing bounce, expression swaps, action cues, and snappy
stepped camera cuts (plus smooth dramatic zooms). Compatible with Blender
5.3+ Slotted Actions API (`anim_utils` channelbags) with safe fallbacks.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import bpy
from mathutils import Vector

from .expressions import DEFAULT_EXPRESSIONS, ensure_expressions
from .rig_r6 import R6Character, build_r6_character
from .scene_town import build_town_set

try:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    HAS_PIL = True
except ImportError:  # pragma: no cover - exercised inside vanilla Blender Python
    HAS_PIL = False


# ---------------------------------------------------------------------------
# Pose presets (degrees in XYZ Euler; see rig_r6.py coordinate docstring)
# ---------------------------------------------------------------------------

POSE_PRESETS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "idle": {
        "torso": (0.0, 0.0, 0.0),
        "head": (0.0, 0.0, 0.0),
        "arm_r": (-5.0, 9.0, 0.0),
        "arm_l": (-5.0, -9.0, 0.0),
        "leg_r": (0.0, 0.0, 0.0),
        "leg_l": (0.0, 0.0, 0.0),
    },
    "wave": {
        "torso": (2.0, -4.0, 0.0),
        "head": (4.0, -5.0, 0.0),
        # With Rx=-142 (arm above horizontal, local Z flips +), negative Ry flares right arm OUTWARD (-X).
        "arm_r": (-142.0, -28.0, 0.0),
        "arm_l": (-6.0, -14.0, 0.0),
        "leg_r": (-2.0, 0.0, 0.0),
        "leg_l": (2.0, 0.0, 0.0),
    },
    "point": {
        "torso": (-6.0, 0.0, 0.0),
        "head": (3.0, 0.0, 0.0),
        "arm_r": (-88.0, 8.0, 0.0),
        "arm_l": (-8.0, -14.0, 0.0),
        "leg_r": (-4.0, 0.0, 0.0),
        "leg_l": (4.0, 0.0, 0.0),
    },
    "shock_arms_up": {
        "torso": (8.0, 0.0, 0.0),
        "head": (6.0, 0.0, 0.0),
        # Raised arms flip local Z upward, so arm_r uses negative Ry (-X out) and arm_l uses positive Ry (+X out).
        "arm_r": (-154.0, -26.0, 0.0),
        "arm_l": (-154.0, 26.0, 0.0),
        "leg_r": (-5.0, 4.0, 0.0),
        "leg_l": (-5.0, -4.0, 0.0),
    },
    "facepalm": {
        "torso": (-8.0, 3.0, 0.0),
        "head": (-10.0, -4.0, 0.0),
        # Raised arm (Rx=-124) with positive Ry swings hand cleanly INWARD (+X) over the forehead/eyes.
        "arm_r": (-124.0, 38.0, 0.0),
        "arm_l": (-8.0, -14.0, 0.0),
        "leg_r": (0.0, 0.0, 0.0),
        "leg_l": (0.0, 0.0, 0.0),
    },
    "shrug": {
        "torso": (0.0, 0.0, 0.0),
        "head": (5.0, 11.0, 0.0),
        "arm_r": (-40.0, 44.0, 0.0),
        "arm_l": (-40.0, -44.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
    "think": {
        "torso": (-4.0, -3.0, 0.0),
        "head": (6.0, -10.0, 0.0),
        # Right hand raised up and inward under chin; left arm hangs relaxed.
        "arm_r": (-108.0, 32.0, 0.0),
        "arm_l": (-10.0, -14.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
    "hands_on_head": {
        "torso": (4.0, 0.0, 0.0),
        "head": (-6.0, 0.0, 0.0),
        # Raised arms (Rx < -90 flips Z+) angled inward to clutch temples in disbelief.
        "arm_r": (-146.0, 24.0, 0.0),
        "arm_l": (-146.0, -24.0, 0.0),
        "leg_r": (-4.0, 4.0, 0.0),
        "leg_l": (-4.0, -4.0, 0.0),
    },
    "celebrate": {
        "torso": (6.0, 0.0, 0.0),
        "head": (10.0, 0.0, 0.0),
        # Both arms flung high & wide outward in goofy triumph.
        "arm_r": (-162.0, -32.0, 0.0),
        "arm_l": (-162.0, 32.0, 0.0),
        "leg_r": (-8.0, 6.0, 0.0),
        "leg_l": (6.0, -6.0, 0.0),
    },
}

BASE_TORSO_Z = 0.80


# ---------------------------------------------------------------------------
# Blender 5.x Slotted Actions F-Curve helpers
# ---------------------------------------------------------------------------


def _get_fcurves(id_data: bpy.types.ID) -> List[Any]:
    """Return F-Curves for an ID datablock across Blender 4.4+/5.3 and legacy APIs."""
    ad = getattr(id_data, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    action = ad.action

    try:
        from bpy_extras import anim_utils  # type: ignore

        if hasattr(anim_utils, "animdata_get_channelbag_for_assigned_slot"):
            bag = anim_utils.animdata_get_channelbag_for_assigned_slot(ad)
            if bag is not None:
                return list(bag.fcurves)
        slot = getattr(ad, "action_slot", None)
        if slot is not None and hasattr(anim_utils, "action_get_channelbag_for_slot"):
            bag = anim_utils.action_get_channelbag_for_slot(action, slot)
            if bag is not None:
                return list(bag.fcurves)
    except Exception:
        pass

    if hasattr(action, "layers") and action.layers:
        slot = getattr(ad, "action_slot", None)
        if slot is not None:
            for layer in action.layers:
                for strip in layer.strips:
                    if hasattr(strip, "channelbag"):
                        bag = strip.channelbag(slot)
                        if bag is not None:
                            return list(bag.fcurves)

    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def _set_key_interpolation(
    id_data: bpy.types.ID,
    frame: int,
    interpolation: str,
    data_paths: Optional[Sequence[str]] = None,
) -> None:
    """Set interpolation on keyframes at the given frame without legacy API breakage."""
    for fcurve in _get_fcurves(id_data):
        if data_paths is not None and fcurve.data_path not in data_paths:
            continue
        for kp in fcurve.keyframe_points:
            if int(round(kp.co.x)) == int(frame):
                kp.interpolation = interpolation


# ---------------------------------------------------------------------------
# Camera presets & framing (9:16 vertical, sensor_fit='VERTICAL', height=36mm)
# ---------------------------------------------------------------------------


def _look_at_euler(cam_pos: Tuple[float, float, float], target_pos: Tuple[float, float, float]):
    direction = Vector(target_pos) - Vector(cam_pos)
    return direction.to_track_quat("-Z", "Y").to_euler("XYZ")


def _get_shot_camera_keys(
    shot: Mapping[str, Any],
    char_positions: Mapping[str, Tuple[float, float, float]],
) -> Tuple[
    Tuple[Tuple[float, float, float], Tuple[float, float, float], float],
    Tuple[Tuple[float, float, float], Tuple[float, float, float], float],
    bool,
]:
    """Return ((start_pos, start_target, start_lens), (end_pos, end_target, end_lens), is_smooth)."""
    preset = str(shot.get("camera", "wide")).lower()
    target_char = str(shot.get("camera_target") or shot.get("speaker") or "leo").lower()

    if preset in ("wide", "trio_wide"):
        # Frame all 3 characters (-1.18..+1.18) plus the red button pedestal (-1.76) in 9:16 vertical.
        xs = [p[0] for p in char_positions.values()] or [0.0]
        span = max(xs) - min(xs)
        if span >= 1.9:
            start = ((0.0, -7.70, 1.95), (-0.08, 0.35, 1.98), 26.0)
        else:
            start = ((0.0, -6.55, 1.88), (0.0, 0.35, 1.98), 31.0)
        return start, start, False

    if preset == "shock_freeze":
        start = ((0.0, -6.45, 1.80), (0.0, 0.15, 1.84), 28.0)
        end = ((0.0, -6.10, 1.84), (0.0, 0.15, 1.86), 30.0)
        return start, end, True

    if preset.startswith("closeup_"):
        cid = preset.split("closeup_", 1)[1]
        cx, cy, cz = char_positions.get(cid, (0.0, 0.0, 0.0))
        side_nudge = 0.28 if cx < -0.15 else (-0.28 if cx > 0.15 else 0.14)
        start = ((cx + side_nudge, cy - 3.08, cz + 1.56), (cx, cy, cz + 1.58), 47.0)
        return start, start, False

    if preset == "dramatic_zoom":
        tx, ty, tz = char_positions.get(target_char, (0.0, 0.0, 0.0))
        side_offset = 0.22 if tx < -0.1 else (-0.22 if tx > 0.1 else 0.10)
        start = ((tx + side_offset, ty - 3.35, tz + 1.58), (tx, ty, tz + 1.58), 42.0)
        end = ((tx + side_offset * 0.30, ty - 2.48, tz + 1.76), (tx, ty, tz + 1.78), 58.0)
        return start, end, True

    # Default fallback matches trio wide preset
    start = ((0.0, -7.70, 1.95), (-0.08, 0.35, 1.98), 26.0)
    return start, start, False


def _create_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("ShortsCamera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36.0
    cam_data.lens = 32.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new("ShortsCamera", cam_data)
    cam_obj.rotation_mode = "XYZ"
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


# ---------------------------------------------------------------------------
# Character animation builders
# ---------------------------------------------------------------------------


def _deg_tuple(angles: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (math.radians(angles[0]), math.radians(angles[1]), math.radians(angles[2]))


def _key_pose_snapshot(
    rig: R6Character,
    frame: int,
    pose_name: str,
    root_pos: Tuple[float, float, float],
    rot_z_deg: float,
    breath_z: float = 0.0,
    wave_swing_deg: float = 0.0,
    torso_extra_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    head_extra_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    arm_r_extra_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    arm_l_extra_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    interp: str = "BEZIER",
) -> None:
    pose = POSE_PRESETS.get(pose_name.lower(), POSE_PRESETS["idle"])

    rig.root.location = root_pos
    rig.root.rotation_euler = (0.0, 0.0, math.radians(rot_z_deg))
    rig.root.keyframe_insert(data_path="location", frame=frame)
    rig.root.keyframe_insert(data_path="rotation_euler", frame=frame)

    rig.torso_pivot.location = (0.0, 0.0, BASE_TORSO_Z + breath_z)
    rig.torso_pivot.rotation_euler = _deg_tuple(
        tuple(pose["torso"][i] + torso_extra_deg[i] for i in range(3))  # type: ignore[arg-type]
    )
    rig.torso_pivot.keyframe_insert(data_path="location", frame=frame)
    rig.torso_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)

    rig.head_pivot.rotation_euler = _deg_tuple(
        tuple(pose["head"][i] + head_extra_deg[i] for i in range(3))  # type: ignore[arg-type]
    )
    rig.head_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)

    ar = tuple(pose["arm_r"][i] + arm_r_extra_deg[i] for i in range(3))
    al = tuple(pose["arm_l"][i] + arm_l_extra_deg[i] for i in range(3))
    if pose_name.lower() == "wave":
        ar = (ar[0], ar[1] + wave_swing_deg, ar[2])

    rig.arm_r_pivot.rotation_euler = _deg_tuple(ar)  # type: ignore[arg-type]
    rig.arm_l_pivot.rotation_euler = _deg_tuple(al)  # type: ignore[arg-type]
    rig.arm_r_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)
    rig.arm_l_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)

    rig.leg_r_pivot.rotation_euler = _deg_tuple(pose["leg_r"])
    rig.leg_l_pivot.rotation_euler = _deg_tuple(pose["leg_l"])
    rig.leg_r_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)
    rig.leg_l_pivot.keyframe_insert(data_path="rotation_euler", frame=frame)

    if interp != "BEZIER":
        for obj in (
            rig.root,
            rig.torso_pivot,
            rig.head_pivot,
            rig.arm_r_pivot,
            rig.arm_l_pivot,
            rig.leg_r_pivot,
            rig.leg_l_pivot,
        ):
            _set_key_interpolation(obj, frame, interp)


def _key_expression(rig: R6Character, frame: int, expression_name: str) -> None:
    target = expression_name.lower()
    if target not in rig.face_decals:
        target = "neutral" if "neutral" in rig.face_decals else next(iter(rig.face_decals))
    for expr, decal_obj in rig.face_decals.items():
        hidden = expr != target
        decal_obj.hide_render = hidden
        decal_obj.hide_viewport = hidden
        decal_obj.keyframe_insert(data_path="hide_render", frame=frame)
        decal_obj.keyframe_insert(data_path="hide_viewport", frame=frame)
        _set_key_interpolation(decal_obj, frame, "CONSTANT", data_paths=("hide_render", "hide_viewport"))


def _animate_shots(
    scene: bpy.types.Scene,
    shot_list: Mapping[str, Any],
    rigs: Mapping[str, R6Character],
    camera_obj: bpy.types.Object,
) -> List[Dict[str, Any]]:
    """Populate timeline keyframes from shot_list.json and return preview metadata."""
    fps = int(shot_list.get("fps", 24))
    scene.render.fps = fps
    shots = list(shot_list.get("shots", []))
    total_frames = int(shot_list.get("total_frames") or max((int(s["end_frame"]) for s in shots), default=24))
    scene.frame_start = 1
    scene.frame_end = total_frames

    preview_entries: List[Dict[str, Any]] = []
    cam_data = camera_obj.data

    for char_idx, (char_id, rig) in enumerate(rigs.items()):
        _ = char_idx  # used for subtle phase offset below

    char_phases = {cid: idx * 1.4 for idx, cid in enumerate(rigs)}

    for shot in shots:
        shot_id = int(shot.get("id", len(preview_entries) + 1))
        s_frame = int(shot["start_frame"])
        e_frame = int(shot["end_frame"])
        cam_preset = str(shot.get("camera", "wide"))
        speaker = str(shot.get("speaker", ""))
        subtitle = str(shot.get("subtitle", ""))
        char_states = dict(shot.get("characters", {}))
        action_cues = list(shot.get("action_cues", []))

        # Gather world positions for camera presets
        char_positions: Dict[str, Tuple[float, float, float]] = {}
        for cid, state in char_states.items():
            pos = state.get("position", [0.0, 0.0, 0.0])
            char_positions[cid] = (float(pos[0]), float(pos[1]), float(pos[2]))

        # Camera cut / zoom keyframes
        (sp, st, sl), (ep, et, el), is_smooth = _get_shot_camera_keys(shot, char_positions)

        camera_obj.location = sp
        camera_obj.rotation_euler = _look_at_euler(sp, st)
        cam_data.lens = sl
        camera_obj.keyframe_insert(data_path="location", frame=s_frame)
        camera_obj.keyframe_insert(data_path="rotation_euler", frame=s_frame)
        cam_data.keyframe_insert(data_path="lens", frame=s_frame)
        start_interp = "BEZIER" if is_smooth else "CONSTANT"
        _set_key_interpolation(camera_obj, s_frame, start_interp)
        _set_key_interpolation(cam_data, s_frame, start_interp)

        if e_frame > s_frame:
            camera_obj.location = ep
            camera_obj.rotation_euler = _look_at_euler(ep, et)
            cam_data.lens = el
            camera_obj.keyframe_insert(data_path="location", frame=e_frame)
            camera_obj.keyframe_insert(data_path="rotation_euler", frame=e_frame)
            cam_data.keyframe_insert(data_path="lens", frame=e_frame)
            # CONSTANT on shot end ensures the cut into next shot's start_frame snaps cleanly.
            _set_key_interpolation(camera_obj, e_frame, "CONSTANT")
            _set_key_interpolation(cam_data, e_frame, "CONSTANT")

        # Organize per-character cues by absolute frame
        cues_by_char: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in rigs}
        for cue in action_cues:
            cid = str(cue.get("character", "")).lower()
            if cid in cues_by_char:
                cues_by_char[cid].append(cue)

        # Animate each character inside this shot
        for cid, rig in rigs.items():
            state = char_states.get(cid, {})
            base_pos = state.get("position", [0.0, 0.0, 0.0])
            bx, by, bz = float(base_pos[0]), float(base_pos[1]), float(base_pos[2])
            base_rot_z = float(state.get("rotation_z", 0.0))
            base_pose = str(state.get("pose", "idle"))
            base_expr = str(state.get("expression", "neutral"))
            phase = char_phases[cid]

            # Build per-frame expression and pose transitions from cues
            pose_events: Dict[int, str] = {s_frame: base_pose}
            expr_events: Dict[int, str] = {s_frame: base_expr}
            jump_frames: List[int] = []
            shake_frames: List[int] = []

            for cue in cues_by_char[cid]:
                cf = max(s_frame, min(e_frame, s_frame + int(cue.get("frame_offset", 0))))
                if "pose" in cue:
                    pose_events[cf] = str(cue["pose"])
                if "expression" in cue:
                    expr_events[cf] = str(cue["expression"])
                cue_kind = str(cue.get("cue", "")).lower()
                if cue_kind == "pop_jump":
                    jump_frames.append(cf)
                elif cue_kind == "shake":
                    shake_frames.append(cf)

            for ef, expr_name in sorted(expr_events.items()):
                _key_expression(rig, ef, expr_name)

            # Determine active pose at any frame f
            sorted_pose_events = sorted(pose_events.items())

            def pose_at(f: int) -> str:
                current = base_pose
                for pf, pn in sorted_pose_events:
                    if f >= pf:
                        current = pn
                return current

            # Sample densely on animated cues/waves, otherwise every 6 frames for smooth breathing
            key_frames = {s_frame, e_frame}
            for pf in pose_events:
                key_frames.add(pf)
                if pf > s_frame:
                    key_frames.add(max(s_frame, pf - 1))
            for f in range(s_frame, e_frame + 1, 4):
                key_frames.add(f)
            for jf in jump_frames:
                for offset in range(0, 11):
                    if s_frame <= jf + offset <= e_frame:
                        key_frames.add(jf + offset)
            for sf in shake_frames:
                for offset in range(0, 15, 2):
                    if s_frame <= sf + offset <= e_frame:
                        key_frames.add(sf + offset)

            for f in sorted(key_frames):
                active_pose = pose_at(f)
                t = f / max(1, fps)
                breath_z = 0.018 * math.sin(2.0 * math.pi * (t / 1.8) + phase)
                head_bob_x = 1.6 * math.sin(2.0 * math.pi * (t / 1.8) + phase + 0.5)
                arm_sway = 2.0 * math.sin(2.0 * math.pi * (t / 1.8) + phase)
                wave_swing = 15.0 * math.sin(2.0 * math.pi * (f - s_frame) / 8.0)

                dx, dz = 0.0, 0.0
                for jf in jump_frames:
                    rel = f - jf
                    if 0 <= rel <= 10:
                        u = rel / 10.0
                        dz = max(dz, 0.30 * math.sin(math.pi * u))
                for sf in shake_frames:
                    rel = f - sf
                    if 0 <= rel <= 14:
                        decay = 1.0 - (rel / 14.0)
                        dx += (0.042 * decay) * (1.0 if (rel // 2) % 2 == 0 else -1.0)

                # Snap pose transitions cleanly right before the next shot cut
                interp = "CONSTANT" if f == e_frame else "BEZIER"
                _key_pose_snapshot(
                    rig=rig,
                    frame=f,
                    pose_name=active_pose,
                    root_pos=(bx + dx, by, bz + dz),
                    rot_z_deg=base_rot_z,
                    breath_z=breath_z,
                    wave_swing_deg=wave_swing,
                    head_extra_deg=(head_bob_x, 0.0, 0.0),
                    arm_r_extra_deg=(0.0, arm_sway, 0.0),
                    arm_l_extra_deg=(0.0, -arm_sway, 0.0),
                    interp=interp,
                )

        # Pick a representative key frame for the preview contact sheet
        if cam_preset == "dramatic_zoom":
            key_frame = s_frame + int(round((e_frame - s_frame) * 0.72))
        elif action_cues:
            latest_cue = max(int(c.get("frame_offset", 0)) for c in action_cues)
            key_frame = min(e_frame, max(s_frame, s_frame + latest_cue + 4))
        else:
            key_frame = (s_frame + e_frame) // 2

        preview_entries.append(
            {
                "id": shot_id,
                "frame": key_frame,
                "camera": cam_preset,
                "speaker": speaker,
                "subtitle": subtitle,
            }
        )

    return preview_entries


# ---------------------------------------------------------------------------
# Cycles render & safe denoising configuration
# ---------------------------------------------------------------------------


def _configure_color_management(scene: bpy.types.Scene) -> None:
    try:
        scene.display_settings.display_device = "sRGB"
    except Exception:
        pass
    for candidate in ("AgX", "Filmic", "Standard"):
        try:
            scene.view_settings.view_transform = candidate
            break
        except (TypeError, ValueError):
            continue
    for candidate in ("AgX - Punchy", "AgX - Medium High Contrast", "None"):
        try:
            scene.view_settings.look = candidate
            break
        except (TypeError, ValueError):
            continue
    scene.view_settings.exposure = 0.05


def _try_enable_gpu(scene: bpy.types.Scene) -> str:
    """Enable GPU compute device if present in headless Blender; fallback to CPU."""
    try:
        prefs = bpy.context.preferences
        cycles_addon = prefs.addons.get("cycles")
        if cycles_addon is None:
            scene.cycles.device = "CPU"
            return "CPU"
        cprefs = cycles_addon.preferences
        for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cprefs.compute_device_type = backend
                cprefs.get_devices()
                gpu_devices = [d for d in cprefs.devices if getattr(d, "type", "CPU") != "CPU"]
                if gpu_devices:
                    for dev in cprefs.devices:
                        dev.use = getattr(dev, "type", "CPU") != "CPU"
                    scene.cycles.device = "GPU"
                    return f"GPU ({backend})"
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.device = "CPU"
    return "CPU"


def _configure_cycles_denoising(scene: bpy.types.Scene, is_gpu: bool) -> str:
    """Safely enable Cycles denoising with graceful fallback if unavailable."""
    cycles = scene.cycles
    try:
        cycles.use_denoising = True
    except Exception as exc:
        print(f"[warn] Could not set use_denoising=True: {exc}")
        return "disabled"

    # Blender 5.x Cycles RNA enum_items can report [] before engine init, so test assignment directly.
    preferred = ("OPTIX", "OPENIMAGEDENOISE") if is_gpu else ("OPENIMAGEDENOISE",)
    chosen = None
    for cand in preferred:
        try:
            cycles.denoiser = cand
            chosen = cand
            break
        except (TypeError, ValueError, AttributeError):
            continue

    if chosen is None:
        denoiser_prop = cycles.bl_rna.properties.get("denoiser")
        available = [item.identifier for item in denoiser_prop.enum_items] if denoiser_prop else []
        for cand in available:
            try:
                cycles.denoiser = cand
                chosen = cand
                break
            except (TypeError, ValueError, AttributeError):
                continue

    if chosen is None:
        # Keep Blender's currently assigned denoiser if it's already non-empty, else disable safely.
        current = str(getattr(cycles, "denoiser", "") or "")
        if current:
            chosen = current
        else:
            cycles.use_denoising = False
            print("[warn] No Cycles denoiser available in this build; rendering without denoising.")
            return "disabled"

    try:
        cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    try:
        if hasattr(cycles, "denoising_prefilter"):
            cycles.denoising_prefilter = "ACCURATE"
    except Exception:
        pass
    return chosen


def configure_render(
    scene: bpy.types.Scene,
    width: int,
    height: int,
    samples: int,
    fps: int = 24,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Configure Cycles CPU/GPU rendering for crisp low-sample cartoon frames."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.use_file_extension = True
    scene.render.use_overwrite = True
    scene.render.film_transparent = False

    img_settings = scene.render.image_settings
    if hasattr(img_settings, "media_type"):
        try:
            img_settings.media_type = "IMAGE"
        except Exception:
            pass
    img_settings.file_format = "PNG"
    img_settings.color_mode = "RGB"
    img_settings.compression = 15

    device_label = _try_enable_gpu(scene) if prefer_gpu else "CPU"
    if not prefer_gpu:
        scene.cycles.device = "CPU"

    cycles = scene.cycles
    cycles.samples = int(samples)
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.03
    cycles.max_bounces = 6
    cycles.diffuse_bounces = 3
    cycles.glossy_bounces = 3
    cycles.transmission_bounces = 2
    cycles.volume_bounces = 0
    cycles.transparent_max_bounces = 8
    cycles.sample_clamp_indirect = 8.0

    denoiser_label = _configure_cycles_denoising(scene, is_gpu=device_label.startswith("GPU"))
    _configure_color_management(scene)

    return {"device": device_label, "denoiser": denoiser_label, "samples": int(samples)}


# ---------------------------------------------------------------------------
# Contact-sheet stitching (Pillow primary, pure-Python Blender fallback)
# ---------------------------------------------------------------------------


def _wrap_text(text: str, max_chars: int = 34) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _stitch_contact_sheet_pil(
    tile_paths: Sequence[Tuple[Path, Mapping[str, Any]]],
    output_path: Path,
    tile_w: int = 540,
    tile_h: int = 960,
    cols: int = 5,
) -> Path:
    n = len(tile_paths)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / cols))
    pad = 16
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * tile_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 28, 36))
    draw = ImageDraw.Draw(sheet)

    font_title = None
    font_sub = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            font_title = ImageFont.truetype(candidate, 24)
            font_sub = ImageFont.truetype(candidate, 18)
            break
    if font_title is None:
        font_title = ImageFont.load_default()
        font_sub = font_title

    for idx, (img_path, meta) in enumerate(tile_paths):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + pad)
        tile = Image.open(img_path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0))

        # Top & bottom caption banners for fast shot review
        draw.rectangle((x0, y0, x0 + tile_w, y0 + 44), fill=(15, 18, 24))
        label = f"S{int(meta['id']):02d}  f{int(meta['frame']):03d}  |  {meta['camera']}"
        draw.text((x0 + 14, y0 + 9), label, fill=(255, 224, 110), font=font_title)

        sub = _wrap_text(f"{str(meta.get('speaker', '')).upper()}: {meta.get('subtitle', '')}", 42)
        draw.rectangle((x0, y0 + tile_h - 42, x0 + tile_w, y0 + tile_h), fill=(15, 18, 24))
        draw.text((x0 + 14, y0 + tile_h - 31), sub, fill=(242, 246, 255), font=font_sub)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="PNG")
    return output_path


def _stamp_bitmap_text_float(
    canvas: Any,
    text: str,
    x: int,
    y_top: int,
    scale: int,
    color: Tuple[float, float, float, float],
) -> None:
    """Stamp crisp 5x7 uppercase bitmap text into a bottom-up float32 RGBA canvas."""
    from .scene_town import _FONT_5X7

    h, w, _ = canvas.shape
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit != "1":
                    continue
                py_top = y_top + gy * scale
                # Convert top-down row offset to bottom-up numpy index
                y_end = h - py_top
                y_start = y_end - scale
                x_start = cx + gx * scale
                x_end = x_start + scale
                if y_start < 0 or y_end > h or x_start < 0 or x_end > w:
                    continue
                canvas[y_start:y_end, x_start:x_end, :] = color
        cx += 6 * scale


def _stitch_contact_sheet_bpy(
    tile_paths: Sequence[Tuple[Path, Mapping[str, Any]]],
    output_path: Path,
    tile_w: int = 540,
    tile_h: int = 960,
    cols: int = 5,
) -> Path:
    """Stitch tiles into a contact-sheet PNG using Blender's built-in Image API."""
    n = len(tile_paths)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / cols))
    pad = 16
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * tile_h + (rows + 1) * pad

    sheet = bpy.data.images.new("PreviewContactSheet", width=sheet_w, height=sheet_h, alpha=False)
    bg = [0.09, 0.11, 0.14, 1.0] * (sheet_w * sheet_h)
    try:
        import numpy as np  # type: ignore

        canvas = np.full((sheet_h, sheet_w, 4), (0.09, 0.11, 0.14, 1.0), dtype=np.float32)
        for idx, (img_path, meta) in enumerate(tile_paths):
            r, c = divmod(idx, cols)
            # Blender image origin is bottom-left
            x0 = pad + c * (tile_w + pad)
            y0 = sheet_h - (r + 1) * (tile_h + pad)
            y_tile_top = r * (tile_h + pad) + pad
            tile_img = bpy.data.images.load(str(img_path.resolve()), check_existing=False)
            tw, th = tile_img.size[0], tile_img.size[1]
            arr = np.empty(tw * th * 4, dtype=np.float32)
            tile_img.pixels.foreach_get(arr)
            arr = arr.reshape((th, tw, 4))
            if (tw, th) != (tile_w, tile_h):
                tile_img.scale(tile_w, tile_h)
                arr = np.empty(tile_w * tile_h * 4, dtype=np.float32)
                tile_img.pixels.foreach_get(arr)
                arr = arr.reshape((tile_h, tile_w, 4))
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w, :] = arr
            bpy.data.images.remove(tile_img)

            # Dark header/footer banners + bitmap labels
            canvas[y0 + tile_h - 46 : y0 + tile_h, x0 : x0 + tile_w, :] = (0.06, 0.07, 0.10, 1.0)
            label = f"S{int(meta['id']):02d} F{int(meta['frame']):03d} | {meta['camera']}"
            _stamp_bitmap_text_float(canvas, label[:28], x0 + 14, y_tile_top + 12, 3, (1.0, 0.88, 0.40, 1.0))

            canvas[y0 : y0 + 44, x0 : x0 + tile_w, :] = (0.06, 0.07, 0.10, 1.0)
            sub = _wrap_text(f"{str(meta.get('speaker', '')).upper()}: {meta.get('subtitle', '')}", 42)
            _stamp_bitmap_text_float(canvas, sub, x0 + 12, y_tile_top + tile_h - 29, 2, (0.95, 0.97, 1.0, 1.0))

        sheet.pixels.foreach_set(canvas.ravel())
    except ImportError:
        sheet.pixels.foreach_set(bg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.filepath_raw = str(output_path.resolve())
    sheet.file_format = "PNG"
    sheet.save()
    bpy.data.images.remove(sheet)
    return output_path


def _write_contact_sheet(
    tile_paths: Sequence[Tuple[Path, Mapping[str, Any]]],
    output_path: Path,
    tile_w: int = 540,
    tile_h: int = 960,
    cols: int = 5,
) -> Path:
    if HAS_PIL:
        return _stitch_contact_sheet_pil(tile_paths, output_path, tile_w=tile_w, tile_h=tile_h, cols=cols)
    return _stitch_contact_sheet_bpy(tile_paths, output_path, tile_w=tile_w, tile_h=tile_h, cols=cols)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def _render_reaction_cutouts(
    scene: bpy.types.Scene,
    rigs: Mapping[str, R6Character],
    effect: Mapping[str, Any],
    town_col: bpy.types.Collection,
    reactions_dir: Path,
    samples: int = 12,
) -> Dict[str, Path]:
    """Render transparent RGBA portrait cutouts for each reaction card in ending_effect."""
    cards = list(effect.get("reaction_cards", []))
    if not cards:
        return {}

    reactions_dir.mkdir(parents=True, exist_ok=True)
    orig_cam = scene.camera
    orig_rx, orig_ry = scene.render.resolution_x, scene.render.resolution_y
    orig_fmt = scene.render.image_settings.file_format
    orig_mode = scene.render.image_settings.color_mode
    orig_transp = scene.render.film_transparent
    orig_samples = scene.cycles.samples
    orig_frame = scene.frame_current

    # Snapshot non-light town objects before mutating hide_render (avoids RNA iteration quirks in Blender 5.x).
    town_non_lights = [obj for obj in town_col.all_objects if obj is not None and obj.type != "LIGHT"]
    orig_town_mesh_hides = {obj.name: obj.hide_render for obj in town_non_lights}
    orig_col_hides = {cid: rig.collection.hide_render for cid, rig in rigs.items()}
    orig_decal_hides = {
        (cid, ename): dec.hide_render
        for cid, rig in rigs.items()
        for ename, dec in rig.face_decals.items()
    }

    start_f = int(effect.get("start_frame", orig_frame))
    scene.frame_set(start_f)
    bpy.context.view_layer.update()

    # Dedicated square portrait camera
    rc_data = bpy.data.cameras.new("ReactionCam")
    rc_data.sensor_fit = "VERTICAL"
    rc_data.sensor_height = 36.0
    rc_data.lens = 58.0
    rc_obj = bpy.data.objects.new("ReactionCam", rc_data)
    scene.collection.objects.link(rc_obj)

    scene.camera = rc_obj
    scene.render.resolution_x = 480
    scene.render.resolution_y = 480
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = max(8, min(16, int(samples)))

    for obj in town_non_lights:
        obj.hide_render = True
    reaction_map: Dict[str, Path] = {}

    for card in cards:
        cid = str(card.get("character", "")).lower()
        expr = str(card.get("expression", "shock")).lower()
        key = f"{cid}_{expr}"
        if cid not in rigs or key in reaction_map:
            continue
        rig = rigs[cid]

        for other_id, other_rig in rigs.items():
            other_rig.collection.hide_render = other_id != cid

        # Temporarily force requested expression without modifying timeline keyframes
        target_expr = expr if expr in rig.face_decals else next(iter(rig.face_decals))
        for ename, dec in rig.face_decals.items():
            dec.hide_render = ename != target_expr

        # Aim straight toward the character's head along their facing direction (-Y rotated by root Z)
        head_world = rig.head_pivot.matrix_world.translation
        root_rot_z = rig.root.rotation_euler.z
        fwd = Vector((math.sin(root_rot_z), -math.cos(root_rot_z), 0.0))
        target_pt = Vector((head_world.x, head_world.y, head_world.z + 0.16))
        cam_pt = target_pt + fwd * 1.92
        rc_obj.location = cam_pt
        rc_obj.rotation_euler = _look_at_euler(tuple(cam_pt), tuple(target_pt))

        out_png = reactions_dir / f"{key}.png"
        scene.render.filepath = str(out_png.resolve())
        bpy.ops.render.render(write_still=True)
        reaction_map[key] = out_png
        print(f"[reaction] Rendered cutout {key} -> {out_png}")

    # Restore scene state cleanly
    for obj in town_non_lights:
        if obj.name in orig_town_mesh_hides:
            obj.hide_render = orig_town_mesh_hides[obj.name]
    for cid, h in orig_col_hides.items():
        rigs[cid].collection.hide_render = h
    for (cid, ename), h in orig_decal_hides.items():
        rigs[cid].face_decals[ename].hide_render = h

    scene.camera = orig_cam
    bpy.data.objects.remove(rc_obj, do_unlink=True)
    bpy.data.cameras.remove(rc_data, do_unlink=True)
    scene.render.resolution_x = orig_rx
    scene.render.resolution_y = orig_ry
    scene.render.image_settings.file_format = orig_fmt
    scene.render.image_settings.color_mode = orig_mode
    scene.render.film_transparent = orig_transp
    scene.cycles.samples = orig_samples
    scene.frame_set(orig_frame)
    return reaction_map


def run_pipeline(
    repo_root: Path,
    shot_list_path: Path,
    mode: str = "preview",
    samples: Optional[int] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    save_blend: Optional[Path] = None,
    prefer_gpu: bool = True,
    apply_post: bool = True,
) -> None:
    """Build scene, animate from shot_list.json, and execute preview or render."""
    shot_list = json.loads(Path(shot_list_path).read_text(encoding="utf-8"))
    fps = int(shot_list.get("fps", 24))
    res_x, res_y = shot_list.get("resolution", [1080, 1920])
    ending_effect = shot_list.get("ending_effect")

    # Reset cleanly to an empty Blender scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # Collect expression decals referenced in shot_list (+ all 12 built-ins)
    needed_exprs = set(DEFAULT_EXPRESSIONS)
    for shot in shot_list.get("shots", []):
        for state in shot.get("characters", {}).values():
            if "expression" in state:
                needed_exprs.add(str(state["expression"]).lower())
        for cue in shot.get("action_cues", []):
            if "expression" in cue:
                needed_exprs.add(str(cue["expression"]).lower())
    if ending_effect:
        for card in ending_effect.get("reaction_cards", []):
            if "expression" in card:
                needed_exprs.add(str(card["expression"]).lower())

    assets_dir = repo_root / "assets"
    expr_paths = ensure_expressions(assets_dir / "expressions", names=sorted(needed_exprs))

    # Build town set & characters
    town_col = build_town_set(scene, assets_dir=assets_dir)
    chars_col = bpy.data.collections.new("Characters")
    scene.collection.children.link(chars_col)

    rigs: Dict[str, R6Character] = {}
    for char_id, char_cfg in shot_list.get("characters", {}).items():
        rigs[char_id.lower()] = build_r6_character(char_id.lower(), char_cfg, expr_paths, chars_col)

    camera_obj = _create_camera(scene)
    preview_entries = _animate_shots(scene, shot_list, rigs, camera_obj)

    if save_blend is not None:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend.resolve()))
        print(f"[info] Saved scene blend file: {save_blend}")

    outputs_dir = repo_root / "outputs"
    mode_key = mode.lower()

    if mode_key == "preview":
        preview_samples = 16 if samples is None else int(samples)
        info = configure_render(scene, width=540, height=960, samples=preview_samples, fps=fps, prefer_gpu=prefer_gpu)
        print(f"[info] Preview mode: Cycles {info['device']} | denoiser={info['denoiser']} | {info['samples']} spp")

        reaction_map: Dict[str, Path] = {}
        if ending_effect and ending_effect.get("type") == "grayscale_shock_collage":
            reaction_map = _render_reaction_cutouts(
                scene, rigs, ending_effect, town_col, outputs_dir / "reactions", samples=min(12, preview_samples)
            )

        tile_dir = outputs_dir / "preview_frames"
        tile_dir.mkdir(parents=True, exist_ok=True)
        tile_paths: List[Tuple[Path, Mapping[str, Any]]] = []

        eff_start = int(ending_effect.get("start_frame", 10**9)) if ending_effect else 10**9
        eff_end = int(ending_effect.get("end_frame", -1)) if ending_effect else -1

        for entry in preview_entries:
            shot_id = int(entry["id"])
            frame = int(entry["frame"])
            out_png = tile_dir / f"shot_{shot_id:02d}_f{frame:03d}.png"
            scene.frame_set(frame)
            scene.render.filepath = str(out_png.resolve())
            bpy.ops.render.render(write_still=True)

            if apply_post and ending_effect and eff_start <= frame <= eff_end:
                from .post_effects import apply_ending_effect_to_frame

                total_rel = max(1, eff_end - eff_start + 1)
                apply_ending_effect_to_frame(
                    frame_path=out_png,
                    output_path=out_png,
                    effect=ending_effect,
                    reaction_map=reaction_map,
                    rel_frame=max(0, total_rel // 2),
                    total_rel_frames=total_rel,
                )

            tile_paths.append((out_png, entry))
            print(f"[preview] Rendered shot {shot_id:02d} (frame {frame}) -> {out_png}")

        cols = 4 if len(tile_paths) >= 12 else 5
        sheet_path = outputs_dir / "preview_contact_sheet.png"
        _write_contact_sheet(tile_paths, sheet_path, tile_w=540, tile_h=960, cols=cols)
        print(f"[done] Contact sheet saved: {sheet_path}")
        return

    if mode_key == "render":
        render_samples = 28 if samples is None else int(samples)
        info = configure_render(scene, width=int(res_x), height=int(res_y), samples=render_samples, fps=fps, prefer_gpu=prefer_gpu)
        print(f"[info] Render mode: Cycles {info['device']} | denoiser={info['denoiser']} | {info['samples']} spp | {res_x}x{res_y} @ {fps}fps")

        reaction_map = {}
        if ending_effect and ending_effect.get("type") == "grayscale_shock_collage":
            reaction_map = _render_reaction_cutouts(
                scene, rigs, ending_effect, town_col, outputs_dir / "reactions", samples=16
            )

        frames_dir = outputs_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.frame_start = 1 if start_frame is None else int(start_frame)
        scene.frame_end = int(shot_list.get("total_frames", scene.frame_end)) if end_frame is None else int(end_frame)
        scene.render.filepath = str((frames_dir / "frame_").resolve())
        bpy.ops.render.render(animation=True)
        print(f"[done] Rendered frames {scene.frame_start}..{scene.frame_end} -> {frames_dir}")

        if apply_post and ending_effect and ending_effect.get("type") == "grayscale_shock_collage":
            from .post_effects import apply_ending_to_sequence

            applied = apply_ending_to_sequence(frames_dir, ending_effect, reaction_map)
            print(f"[post] Applied grayscale shock collage to {applied} ending frames.")
        return

    raise ValueError(f"Unsupported mode '{mode}'. Choose 'preview' or 'render'.")
