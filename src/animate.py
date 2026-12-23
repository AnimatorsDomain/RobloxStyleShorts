"""Time-based Blender 5.3+ animation and rendering engine for RobloxStyleShorts.

Drives R6+ rigs, lip-flap/talk-bounce animation from audio manifest envelopes,
dynamic 9:16 cameras, transparent reaction cutouts, contact-sheet previews,
and full PNG sequence renders while staying compatible with Blender 4.4-5.3+
layered actions and Cycles/EEVEE render settings.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

try:
    import bpy
    from mathutils import Euler, Quaternion, Vector

    from .expressions import DEFAULT_EXPRESSIONS, ensure_expressions
    from .rig_r6 import R6Character, build_r6_character
    from .scene_vault import build_vault_set
except ImportError:  # Allows syntax inspection or helper imports outside Blender.
    bpy = None  # type: ignore[assignment]
    Euler = Quaternion = Vector = None  # type: ignore[assignment]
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
        "talk_open",
        "talk_mid",
    )
    ensure_expressions = None  # type: ignore[assignment]
    R6Character = Any  # type: ignore[misc,assignment]
    build_r6_character = None  # type: ignore[assignment]
    build_vault_set = None  # type: ignore[assignment]


# Verified XYZ Euler degree presets for stylized R6+ rigs facing -Y (+Z up,
# right arm/leg at -X, left arm/leg at +X).
# Remember: when Rx < -90 deg, local Z flips upward, so Ry sign reverses:
#   - arm_r (-X): Ry < 0 flares OUTWARD (-X), Ry > 0 angles INWARD (+X).
#   - arm_l (+X): Ry > 0 flares OUTWARD (+X), Ry < 0 angles INWARD (-X).
# When Rx > -90 deg (hanging down), the sign is opposite:
#   - arm_r (-X): Ry > 0 flares OUTWARD (-X), Ry < 0 angles INWARD (+X).
#   - arm_l (+X): Ry < 0 flares OUTWARD (+X), Ry > 0 angles INWARD (-X).
POSE_PRESETS: dict[str, dict[str, Any]] = {
    "idle": {
        "torso": (0.0, 0.0, 0.0),
        "head": (0.0, 0.0, 0.0),
        "arm_r": (-4.0, 5.0, 0.0),
        "arm_l": (-4.0, -5.0, 0.0),
        "leg_r": (0.0, 1.5, 0.0),
        "leg_l": (0.0, -1.5, 0.0),
    },
    "wave": {
        "torso": (0.0, -4.0, -6.0),
        "head": (-4.0, 4.0, 4.0),
        "arm_r": (-142.0, -28.0, 0.0),
        "arm_l": (-6.0, -6.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
    "point": {
        "torso": (4.0, 0.0, -8.0),
        "head": (-2.0, 0.0, 8.0),
        "arm_r": (-90.0, 0.0, -8.0),
        "arm_l": (10.0, -8.0, 0.0),
        "leg_r": (-4.0, 2.0, 0.0),
        "leg_l": (4.0, -2.0, 0.0),
    },
    "shock_arms_up": {
        "torso": (-8.0, 0.0, 0.0),
        "head": (-10.0, 0.0, 0.0),
        "arm_r": (-154.0, -26.0, 0.0),
        "arm_l": (-154.0, 26.0, 0.0),
        "leg_r": (-6.0, 5.0, 0.0),
        "leg_l": (-6.0, -5.0, 0.0),
    },
    "facepalm": {
        "torso": (10.0, -4.0, 4.0),
        "head": (16.0, -6.0, -4.0),
        "arm_r": (-124.0, 38.0, 0.0),
        "arm_l": (6.0, -6.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
    "shrug": {
        "torso": (0.0, 0.0, 0.0),
        "head": (-2.0, 8.0, -4.0),
        "arm_r": (-34.0, 26.0, -12.0),
        "arm_l": (-34.0, -26.0, 12.0),
        "leg_r": (0.0, 3.0, 0.0),
        "leg_l": (0.0, -3.0, 0.0),
        "torso_loc_offset": (0.0, 0.0, -0.015),
    },
    "think": {
        "torso": (4.0, 0.0, 5.0),
        "head": (6.0, -8.0, -4.0),
        "arm_r": (-108.0, 32.0, 0.0),
        "arm_l": (-22.0, 16.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
    "hands_on_head": {
        "torso": (-6.0, 0.0, 0.0),
        "head": (-6.0, 0.0, 0.0),
        # Rx < -90 flips local Z upward, so negative Ry on arm_r (-X) and positive Ry on arm_l (+X)
        # frame the sides of the head cleanly without blocking eyes, tears, or sparkles.
        "arm_r": (-158.0, -10.0, 0.0),
        "arm_l": (-158.0, 10.0, 0.0),
        "leg_r": (-4.0, 4.0, 0.0),
        "leg_l": (-4.0, -4.0, 0.0),
    },
    "celebrate": {
        "torso": (-5.0, 0.0, 0.0),
        "head": (-8.0, 0.0, 0.0),
        "arm_r": (-162.0, -32.0, 0.0),
        "arm_l": (-162.0, 32.0, 0.0),
        "leg_r": (4.0, 5.0, 0.0),
        "leg_l": (-4.0, -5.0, 0.0),
    },
    "hold_cash": {
        "torso": (3.0, 0.0, 0.0),
        "head": (2.0, 0.0, 0.0),
        "arm_r": (-68.0, -22.0, 0.0),
        "arm_l": (-68.0, 22.0, 0.0),
        "leg_r": (0.0, 2.0, 0.0),
        "leg_l": (0.0, -2.0, 0.0),
    },
}

# Expressions that should not be overridden by talk_mid / talk_open lip-flaps.
NO_LIPFLAP_EXPRESSIONS = {"mindblown", "cry", "shock"}

# Poses paired with reaction card cutouts for transparent 480x480 polaroids.
REACTION_POSE_MAP: dict[str, str] = {
    "shock": "shock_arms_up",
    "mindblown": "hands_on_head",
    "cry": "hands_on_head",
    "angry": "point",
    "laugh": "celebrate",
    "smug": "think",
    "evil_grin": "think",
    "confused": "shrug",
    "dumb": "shrug",
    "deadpan": "idle",
    "wink": "wave",
    "neutral": "idle",
    "talk_open": "shock_arms_up",
    "talk_mid": "wave",
}

# 5x7 uppercase bitmap font for Pillow-free contact sheet banners.
_FONT_5X7: dict[str, list[str]] = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "!": ["00100", "00100", "00100", "00100", "00100", "00000", "00100"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "11100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
}


def _deg3(val: tuple[float, float, float]) -> tuple[float, float, float]:
    return (math.radians(val[0]), math.radians(val[1]), math.radians(val[2]))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _get_fcurves(id_block: Any) -> list[Any]:
    """Fetch fcurves for any Blender 4.4-5.3+ slotted/layered action or legacy action."""
    ad = getattr(id_block, "animation_data", None)
    if ad is None:
        return []
    action = getattr(ad, "action", None)
    if action is None:
        return []

    try:
        from bpy_extras import anim_utils

        cb = anim_utils.animdata_get_channelbag_for_assigned_slot(ad)
        if cb is not None and hasattr(cb, "fcurves"):
            return list(cb.fcurves)
    except Exception:
        pass

    try:
        from bpy_extras import anim_utils

        slot = getattr(ad, "action_slot", None)
        if slot is not None:
            cb = anim_utils.action_get_channelbag_for_slot(action, slot)
            if cb is not None and hasattr(cb, "fcurves"):
                return list(cb.fcurves)
    except Exception:
        pass

    layers = getattr(action, "layers", None)
    if layers is not None:
        collected: list[Any] = []
        slot = getattr(ad, "action_slot", None)
        for layer in layers:
            for strip in getattr(layer, "strips", []):
                if slot is not None and hasattr(strip, "channelbag"):
                    try:
                        cb = strip.channelbag(slot)
                        if cb is not None and hasattr(cb, "fcurves"):
                            collected.extend(cb.fcurves)
                            continue
                    except Exception:
                        pass
                for cb in getattr(strip, "channelbags", []):
                    if hasattr(cb, "fcurves"):
                        collected.extend(cb.fcurves)
        if collected:
            return collected

    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves is not None:
        try:
            return list(legacy_fcurves)
        except Exception:
            return []
    return []


def _set_key_interp(
    id_block: Any,
    data_path: str,
    frame: float,
    interp: str = "CONSTANT",
) -> None:
    for fc in _get_fcurves(id_block):
        if fc.data_path != data_path:
            continue
        changed = False
        for kp in fc.keyframe_points:
            if abs(kp.co[0] - frame) < 0.05:
                kp.interpolation = interp
                changed = True
        if changed:
            fc.update()


def _set_all_keys_interp(id_block: Any, data_path: str, interp: str = "CONSTANT") -> None:
    for fc in _get_fcurves(id_block):
        if fc.data_path != data_path:
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = interp
        fc.update()


def _clear_scene() -> Any:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    return scene


def _configure_render_engine(
    scene: Any,
    engine: str = "CYCLES",
    samples: int = 32,
    prefer_gpu: bool = True,
    adaptive_threshold: float = 0.02,
) -> str:
    """Configure Cycles (GPU auto-detect + CPU fallback) or EEVEE safely for Blender 5.x."""
    eng_upper = engine.upper()
    active_engine = "CYCLES"

    if eng_upper == "EEVEE":
        for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = candidate
                active_engine = candidate
                break
            except (TypeError, ValueError):
                continue
        else:
            print("[animate] WARNING: EEVEE unavailable, falling back to CYCLES.")
            scene.render.engine = "CYCLES"
            active_engine = "CYCLES"
        if active_engine != "CYCLES":
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = max(1, int(samples))
    else:
        scene.render.engine = "CYCLES"
        active_engine = "CYCLES"

    if active_engine == "CYCLES":
        cycles = scene.cycles
        cycles.samples = max(1, int(samples))
        cycles.use_adaptive_sampling = True
        cycles.adaptive_threshold = adaptive_threshold
        cycles.max_bounces = 6
        cycles.diffuse_bounces = 3
        cycles.glossy_bounces = 3
        cycles.transmission_bounces = 4
        cycles.transparent_max_bounces = 8

        selected_backend = "CPU"
        if prefer_gpu:
            try:
                prefs = bpy.context.preferences.addons["cycles"].preferences
                for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
                    try:
                        prefs.compute_device_type = backend
                    except (TypeError, ValueError):
                        continue
                    if hasattr(prefs, "refresh_devices"):
                        try:
                            prefs.refresh_devices()
                        except Exception:
                            pass
                    if hasattr(prefs, "get_devices"):
                        try:
                            prefs.get_devices()
                        except Exception:
                            pass
                    matched = [d for d in getattr(prefs, "devices", []) if d.type == backend]
                    if matched:
                        for d in prefs.devices:
                            d.use = d.type == backend
                        selected_backend = backend
                        break
            except Exception as exc:
                print(f"[animate] WARNING: GPU detection failed ({exc}); using CPU.")

        cycles.device = "GPU" if selected_backend != "CPU" else "CPU"
        print(f"[animate] Cycles device={cycles.device} backend={selected_backend} samples={cycles.samples}")

        # Blender 5.x RNA enum_items can be empty prior to init; assign directly inside try/except.
        denoiser_order = ("OPTIX", "OPENIMAGEDENOISE") if selected_backend == "OPTIX" else ("OPENIMAGEDENOISE", "OPTIX")
        cycles.use_denoising = True
        denoiser_ok = False
        for den in denoiser_order:
            try:
                cycles.denoiser = den
                denoiser_ok = True
                print(f"[animate] Cycles denoiser={den}")
                break
            except (TypeError, ValueError, AttributeError):
                continue
        if not denoiser_ok:
            cycles.use_denoising = False
            print("[animate] WARNING: No Cycles denoiser available; continuing with use_denoising=False.")

    # Color management: AgX - Punchy with safe fallbacks.
    vs = scene.view_settings
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            vs.view_transform = vt
            break
        except (TypeError, ValueError):
            continue
    for look in ("AgX - Punchy", "Punchy", "None"):
        try:
            vs.look = look
            break
        except (TypeError, ValueError):
            continue
    vs.exposure = 0.0
    vs.gamma = 1.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False
    return active_engine


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_shots_timing(
    story: dict[str, Any],
    manifest: dict[str, Any] | None,
    fps: int,
) -> tuple[list[dict[str, Any]], int]:
    """Merge story shots with optional manifest timing and quantize to 1-indexed frames."""
    manifest_by_id: dict[str, dict[str, Any]] = {}
    if manifest is not None:
        for ms in manifest.get("shots", []):
            if "id" in ms:
                manifest_by_id[str(ms["id"])] = ms

    resolved: list[dict[str, Any]] = []
    cur_sec = 0.0
    cur_frame = 1

    for idx, shot in enumerate(story.get("shots", [])):
        sid = str(shot.get("id", f"shot_{idx + 1:02d}"))
        ms = manifest_by_id.get(sid)
        if ms is not None:
            start_sec = float(ms.get("start_sec", cur_sec))
            duration_sec = max(0.05, float(ms.get("duration_sec", shot.get("duration_sec", 1.5))))
            end_sec = float(ms.get("end_sec", start_sec + duration_sec))
            mouth_env = [float(v) for v in ms.get("mouth_envelope", [])]
        else:
            start_sec = cur_sec
            duration_sec = max(0.05, float(shot.get("duration_sec", 1.5)))
            end_sec = start_sec + duration_sec
            mouth_env = []

        start_frame = cur_frame
        end_frame = max(start_frame, int(round(end_sec * fps)))
        cur_sec = end_sec
        cur_frame = end_frame + 1

        entry = dict(shot)
        entry["id"] = sid
        entry["start_sec"] = round(start_sec, 6)
        entry["end_sec"] = round(end_sec, 6)
        entry["duration_sec"] = round(end_sec - start_sec, 6)
        entry["start_frame"] = start_frame
        entry["end_frame"] = end_frame
        entry["mouth_envelope"] = mouth_env
        resolved.append(entry)

    total_frames = resolved[-1]["end_frame"] if resolved else 1
    return resolved, total_frames


def _sample_envelope(envelope: list[float], t_sec: float, hz: float = 20.0) -> float:
    if not envelope or t_sec < 0.0:
        return 0.0
    idx_f = t_sec * hz
    i0 = int(math.floor(idx_f))
    if i0 >= len(envelope):
        return 0.0
    i1 = min(len(envelope) - 1, i0 + 1)
    frac = idx_f - i0
    val = envelope[i0] * (1.0 - frac) + envelope[i1] * frac
    return max(0.0, min(1.0, val))


def _camera_look_euler(cam_pos: Vector, target: Vector, roll_deg: float = 0.0) -> Euler:
    direction = target - cam_pos
    if direction.length < 1e-6:
        direction = Vector((0.0, 1.0, 0.0))
    quat = direction.to_track_quat("-Z", "Y")
    if abs(roll_deg) > 1e-4:
        quat = quat @ Quaternion((0.0, 0.0, 1.0), math.radians(roll_deg))
    return quat.to_euler("XYZ")


def _capture_rest_state(chars: dict[str, Any]) -> dict[str, dict[str, Vector]]:
    rest: dict[str, dict[str, Vector]] = {}
    bpy.context.view_layer.update()
    for cid, ch in chars.items():
        rest[cid] = {
            "root_loc": ch.root.location.copy(),
            "torso_loc": ch.torso_pivot.location.copy(),
            "head_loc": ch.head_pivot.location.copy(),
            "arm_l_loc": ch.arm_l_pivot.location.copy(),
            "arm_r_loc": ch.arm_r_pivot.location.copy(),
            "leg_l_loc": ch.leg_l_pivot.location.copy(),
            "leg_r_loc": ch.leg_r_pivot.location.copy(),
        }
        # Compute head center height offset relative to root origin (head_pivot=1.27, head_center=1.51).
        head_pivot_z = ch.head_pivot.matrix_world.translation.z - ch.root.matrix_world.translation.z
        torso_world_z = ch.torso_pivot.matrix_world.translation.z - ch.root.matrix_world.translation.z
        rest[cid]["head_height"] = Vector((0.0, 0.0, (head_pivot_z + 0.24) if head_pivot_z > 0.2 else 1.51))
        rest[cid]["torso_height"] = Vector((0.0, 0.0, torso_world_z if torso_world_z > 0.1 else 0.62))
    return rest


def _apply_decal_visibility(char: Any, active_expr: str) -> str:
    decals = getattr(char, "face_decals", {}) or {}
    if not decals:
        return active_expr
    chosen = active_expr if active_expr in decals else ("neutral" if "neutral" in decals else next(iter(decals)))
    for name, obj in decals.items():
        if obj is None:
            continue
        is_vis = name == chosen
        obj.hide_render = not is_vis
        obj.hide_viewport = not is_vis
    return chosen


def _key_decal_expression(char: Any, active_expr: str, frame: int) -> str:
    chosen = _apply_decal_visibility(char, active_expr)
    decals = getattr(char, "face_decals", {}) or {}
    for obj in decals.values():
        if obj is None:
            continue
        obj.keyframe_insert(data_path="hide_render", frame=frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=frame)
    return chosen


def _render_reaction_cutouts(
    scene: Any,
    set_col: Any,
    chars: dict[str, Any],
    rest: dict[str, dict[str, Vector]],
    story: dict[str, Any],
    reactions_dir: Path,
    base_samples: int,
) -> list[Path]:
    """Render transparent 480x480 RGBA reaction cutouts with vault lights ON.

    Called BEFORE timeline keyframes are added so depsgraph evaluation during render
    cannot override manual cutout poses or face decals.
    """
    cards = story.get("ending_effect", {}).get("reaction_cards", [])
    if not cards:
        return []

    unique_pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for card in cards:
        cid = str(card.get("character", ""))
        expr = str(card.get("expression", "shock"))
        if cid in chars and (cid, expr) not in seen:
            seen.add((cid, expr))
            unique_pairs.append((cid, expr))

    if not unique_pairs:
        return []

    reactions_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot non-light vault objects BEFORE mutating hide_render (Blender 5.3 RNA safety).
    town_non_lights = [o for o in set_col.all_objects if o is not None and o.type != "LIGHT"]
    orig_set_hide = {o: o.hide_render for o in town_non_lights}

    char_objs: dict[str, list[Any]] = {
        cid: [o for o in ch.collection.all_objects if o is not None]
        for cid, ch in chars.items()
    }
    orig_char_hide = {
        cid: {o: o.hide_render for o in objs}
        for cid, objs in char_objs.items()
    }

    orig_cam = scene.camera
    orig_res_x = scene.render.resolution_x
    orig_res_y = scene.render.resolution_y
    orig_res_pct = scene.render.resolution_percentage
    orig_film_trans = scene.render.film_transparent
    orig_filepath = scene.render.filepath
    orig_color_mode = scene.render.image_settings.color_mode
    orig_samples = scene.cycles.samples if scene.render.engine == "CYCLES" else None

    for o in town_non_lights:
        o.hide_render = True

    cam_data = bpy.data.cameras.new("ReactionCamData")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 46.0
    cam_obj = bpy.data.objects.new("ReactionCam", cam_data)
    scene.collection.objects.link(cam_obj)

    scene.camera = cam_obj
    scene.render.resolution_x = 480
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    if orig_samples is not None:
        scene.cycles.samples = max(8, min(int(base_samples), 24))

    rendered_paths: list[Path] = []

    try:
        for cid, expr in unique_pairs:
            for other_cid, objs in char_objs.items():
                hide_val = other_cid != cid
                for o in objs:
                    o.hide_render = hide_val

            ch = chars[cid]
            rinfo = rest[cid]
            pose_name = REACTION_POSE_MAP.get(expr, "shock_arms_up")
            pose = POSE_PRESETS.get(pose_name, POSE_PRESETS["shock_arms_up"])

            ch.root.location = Vector((0.0, 0.0, 0.0))
            ch.root.rotation_euler = Euler((0.0, 0.0, math.radians(-8.0)), "XYZ")
            ch.torso_pivot.location = rinfo["torso_loc"] + Vector(pose.get("torso_loc_offset", (0.0, 0.0, 0.0)))
            ch.torso_pivot.rotation_euler = Euler(_deg3(pose.get("torso", (0.0, 0.0, 0.0))), "XYZ")
            ch.head_pivot.rotation_euler = Euler(_deg3(pose.get("head", (0.0, 0.0, 0.0))), "XYZ")
            ch.arm_r_pivot.rotation_euler = Euler(_deg3(pose.get("arm_r", (0.0, 0.0, 0.0))), "XYZ")
            ch.arm_l_pivot.rotation_euler = Euler(_deg3(pose.get("arm_l", (0.0, 0.0, 0.0))), "XYZ")
            ch.leg_r_pivot.rotation_euler = Euler(_deg3(pose.get("leg_r", (0.0, 0.0, 0.0))), "XYZ")
            ch.leg_l_pivot.rotation_euler = Euler(_deg3(pose.get("leg_l", (0.0, 0.0, 0.0))), "XYZ")
            _apply_decal_visibility(ch, expr)

            bpy.context.view_layer.update()
            head_z = rinfo["head_height"].z  # ~1.51m center of head
            target = Vector((0.0, 0.0, head_z - 0.14))
            cam_pos = Vector((0.14, -1.92, head_z - 0.04))
            cam_obj.location = cam_pos
            cam_obj.rotation_euler = _camera_look_euler(cam_pos, target)

            out_path = reactions_dir / f"{cid}_{expr}.png"
            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            rendered_paths.append(out_path)
            print(f"[animate] Rendered reaction cutout: {out_path.name}")
    finally:
        for o in town_non_lights:
            if o is not None:
                o.hide_render = orig_set_hide.get(o, False)
        for cid, mapping in orig_char_hide.items():
            for o, val in mapping.items():
                if o is not None:
                    o.hide_render = val
        scene.camera = orig_cam
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        scene.render.resolution_percentage = orig_res_pct
        scene.render.film_transparent = orig_film_trans
        scene.render.filepath = orig_filepath
        scene.render.image_settings.color_mode = orig_color_mode
        if orig_samples is not None:
            scene.cycles.samples = orig_samples
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data, do_unlink=True)

    return rendered_paths


def _resolve_camera_span(
    shot: dict[str, Any],
    rest: dict[str, dict[str, Vector]],
    story_chars: dict[str, Any],
    default_positions: dict[str, tuple[float, float, float]],
    shot_index: int,
) -> tuple[Vector, Vector, float, float, Vector, Vector, float, float, bool]:
    """Compute (start_pos, start_target, start_lens, start_roll, end_pos, end_target, end_lens, end_roll, is_moving)."""
    preset = str(shot.get("camera", "wide"))
    speaker = str(shot.get("speaker", "leo"))
    shot_chars = shot.get("characters", {})

    def char_pos(cid: str) -> Vector:
        if cid in shot_chars and "position" in shot_chars[cid]:
            p = shot_chars[cid]["position"]
            return Vector((float(p[0]), float(p[1]), float(p[2])))
        if cid in default_positions:
            return Vector(default_positions[cid])
        return Vector((0.0, 0.0, 0.0))

    def head_z(cid: str) -> float:
        return rest[cid]["head_height"].z if cid in rest else 1.51

    if preset == "wide":
        # Frame red button (-1.78), all 3 chars (-1.22..+1.22), vault door (Z=0.22..4.58), and marquee (Z=4.86).
        pos = Vector((-0.12, -6.55, 1.38))
        tgt = Vector((-0.12, 0.25, 1.62))
        return pos, tgt, 30.0, 0.0, pos.copy(), tgt.copy(), 30.0, 0.0, False

    if preset == "shock_freeze":
        # Slight push-in on the trio with arms raised.
        p0 = Vector((-0.02, -5.85, 1.30))
        t0 = Vector((-0.02, 0.15, 1.30))
        p1 = Vector((-0.02, -5.42, 1.28))
        t1 = Vector((-0.02, 0.15, 1.28))
        return p0, t0, 31.0, 0.0, p1, t1, 31.5, 0.0, True

    if preset.startswith("closeup_"):
        cid = preset.split("closeup_", 1)[1]
        if cid not in story_chars:
            cid = str(shot.get("camera_target", speaker))
        if cid not in story_chars:
            cid = next(iter(story_chars.keys()), "leo")
        cp = char_pos(cid)
        hz = cp.z + head_z(cid)  # ~1.51m
        rz = float(shot_chars.get(cid, {}).get("rotation_z", 0.0))
        pose_name = str(shot_chars.get(cid, {}).get("pose", "idle"))
        # Slightly bias camera toward the side the character is facing (or +X on facepalm so eyes stay readable).
        if pose_name == "facepalm":
            offset_x = 0.26
        else:
            offset_x = max(-0.34, min(0.34, math.sin(rz) * 0.45))
            if abs(offset_x) < 0.12:
                offset_x = 0.18 if cp.x <= 0.0 else -0.18
        # Knees-to-above-cap framing: face ~Y=36%, captions at Y=74% fall cleanly over lower torso/thighs.
        pos = Vector((cp.x + offset_x, cp.y - 2.85, hz - 0.17))
        tgt = Vector((cp.x, cp.y + 0.04, hz - 0.31))
        return pos, tgt, 45.0, 0.0, pos.copy(), tgt.copy(), 45.0, 0.0, False

    if preset == "two_shot":
        cid_a = "leo" if "leo" in story_chars else next(iter(story_chars.keys()), "leo")
        cam_target = str(shot.get("camera_target", ""))
        if cam_target in story_chars and cam_target != cid_a:
            cid_b = cam_target
        elif speaker in story_chars and speaker != cid_a:
            cid_b = speaker
        elif "kevin" in story_chars and "kevin" != cid_a:
            cid_b = "kevin"
        else:
            cid_b = next((c for c in story_chars if c != cid_a), cid_a)
        pa = char_pos(cid_a)
        pb = char_pos(cid_b)
        mid = (pa + pb) * 0.5
        span_x = abs(pa.x - pb.x) + 1.18
        half_w = max(1.24, span_x * 0.54)
        lens = 38.0
        dist = half_w * lens / 10.125
        hz = (head_z(cid_a) + head_z(cid_b)) * 0.5
        pos = Vector((mid.x, mid.y - dist, hz - 0.22))
        tgt = Vector((mid.x, mid.y + 0.05, hz - 0.26))
        return pos, tgt, lens, 0.0, pos.copy(), tgt.copy(), lens, 0.0, False

    if preset == "dramatic_zoom":
        cid = str(shot.get("camera_target", speaker))
        if cid not in story_chars:
            cid = "leo" if "leo" in story_chars else next(iter(story_chars.keys()), "leo")
        cp = char_pos(cid)
        hz = cp.z + head_z(cid)
        p0 = Vector((cp.x * 0.85, cp.y - 3.60, hz - 0.20))
        t0 = Vector((cp.x * 0.90, cp.y + 0.06, hz - 0.29))
        p1 = Vector((cp.x + (0.12 if cp.x <= 0.0 else -0.12), cp.y - 2.30, hz - 0.06))
        t1 = Vector((cp.x, cp.y + 0.04, hz - 0.12))
        return p0, t0, 38.0, 0.0, p1, t1, 48.0, 0.0, True

    if preset == "dutch_panic":
        target_id = str(shot.get("camera_target", speaker))
        roll = -8.5 if shot_index % 2 == 0 else 8.5
        bias_x = char_pos(target_id).x * 0.20 if target_id in story_chars else -0.06
        # Frame all three panicking characters with chaotic tilted roll & push-in.
        p0 = Vector((bias_x, -5.50, 1.32))
        t0 = Vector((bias_x, 0.20, 1.26))
        p1 = Vector((bias_x * 1.15, -4.65, 1.30))
        t1 = Vector((bias_x * 1.15, 0.20, 1.24))
        return p0, t0, 30.0, roll, p1, t1, 33.0, roll * 1.15, True

    # Fallback wide framing.
    pos = Vector((-0.12, -6.55, 1.38))
    tgt = Vector((-0.12, 0.25, 1.62))
    return pos, tgt, 30.0, 0.0, pos.copy(), tgt.copy(), 30.0, 0.0, False


def _animate_scene(
    scene: Any,
    story: dict[str, Any],
    shots: list[dict[str, Any]],
    chars: dict[str, Any],
    rest: dict[str, dict[str, Vector]],
    fps: int,
) -> dict[str, Any]:
    """Key all camera cuts, poses, lip-flaps, talk-bounce, and action cues."""
    story_chars = story.get("characters", {})
    ending_shot_id = str(story.get("ending_effect", {}).get("shot_id", ""))
    default_positions: dict[str, tuple[float, float, float]] = {
        "kevin": (-1.22, 0.18, 0.0),
        "leo": (0.0, -0.12, 0.0),
        "max": (1.22, 0.18, 0.0),
    }

    cam_data = bpy.data.cameras.new("MainCameraData")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 150.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    prev_cam_euler: Euler | None = None
    char_last_expr: dict[str, str] = {}
    cam_cut_end_frames: list[int] = []
    cam_static_start_frames: list[int] = []

    for shot_idx, shot in enumerate(shots):
        sid = shot["id"]
        start_f = int(shot["start_frame"])
        end_f = int(shot["end_frame"])
        speaker = str(shot.get("speaker", ""))
        cam_preset = str(shot.get("camera", "wide"))
        is_ending = bool(ending_shot_id and sid == ending_shot_id)
        is_frozen = is_ending or cam_preset == "shock_freeze"

        # --- Camera keying ---
        p0, t0, l0, r0, p1, t1, l1, r1, is_moving = _resolve_camera_span(
            shot, rest, story_chars, default_positions, shot_idx
        )
        e0 = _camera_look_euler(p0, t0, r0)
        if prev_cam_euler is not None:
            e0.make_compatible(prev_cam_euler)
        e1 = _camera_look_euler(p1, t1, r1)
        e1.make_compatible(e0)
        prev_cam_euler = e1.copy()

        cam_obj.location = p0
        cam_obj.rotation_euler = e0
        cam_data.lens = l0
        cam_obj.keyframe_insert(data_path="location", frame=start_f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=start_f)
        cam_data.keyframe_insert(data_path="lens", frame=start_f)

        cam_obj.location = p1
        cam_obj.rotation_euler = e1
        cam_data.lens = l1
        cam_obj.keyframe_insert(data_path="location", frame=end_f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=end_f)
        cam_data.keyframe_insert(data_path="lens", frame=end_f)

        cam_cut_end_frames.append(end_f)
        if not is_moving:
            cam_static_start_frames.append(start_f)

        # --- Character keying for this shot ---
        shot_char_cfg = shot.get("characters", {})
        cues_by_char: dict[str, list[dict[str, Any]]] = {cid: [] for cid in chars}
        for cue in shot.get("action_cues", []):
            ccid = str(cue.get("character", ""))
            if ccid in cues_by_char:
                cues_by_char[ccid].append(cue)
        for clist in cues_by_char.values():
            clist.sort(key=lambda c: float(c.get("time_offset", 0.0)))

        mouth_env: list[float] = shot.get("mouth_envelope", [])

        for cid, ch in chars.items():
            cfg = shot_char_cfg.get(cid, {})
            rinfo = rest[cid]
            base_pos = Vector(cfg.get("position", default_positions.get(cid, (0.0, 0.0, 0.0))))
            base_rz = float(cfg.get("rotation_z", 0.0))
            base_pose_name = str(cfg.get("pose", "idle"))
            base_expr = str(cfg.get("expression", "neutral"))
            cues = cues_by_char[cid]

            forward_vec = Vector((math.sin(base_rz), -math.cos(base_rz), 0.0))
            is_speaker = cid == speaker

            # Precompute active pose/expression segments and motion cues.
            pose_events: list[tuple[float, str]] = [(0.0, base_pose_name)]
            expr_events: list[tuple[float, str]] = [(0.0, base_expr)]
            motion_cues: list[tuple[float, str]] = []
            for cue in cues:
                to = max(0.0, float(cue.get("time_offset", 0.0)))
                if "pose" in cue and cue["pose"]:
                    pose_events.append((to, str(cue["pose"])))
                if "expression" in cue and cue["expression"]:
                    expr_events.append((to, str(cue["expression"])))
                if "cue" in cue and cue["cue"]:
                    motion_cues.append((to, str(cue["cue"])))

            def _pose_at_time(t_sec: float) -> dict[str, Any]:
                cur_name = pose_events[0][1]
                prev_name = cur_name
                trans_start = -999.0
                for to, pname in pose_events[1:]:
                    if to <= t_sec:
                        prev_name = cur_name
                        cur_name = pname
                        trans_start = to
                p_cur = POSE_PRESETS.get(cur_name, POSE_PRESETS["idle"])
                blend_dur = 0.12
                if prev_name != cur_name and 0.0 <= (t_sec - trans_start) < blend_dur:
                    p_prev = POSE_PRESETS.get(prev_name, POSE_PRESETS["idle"])
                    w = _smoothstep((t_sec - trans_start) / blend_dur)
                    blended: dict[str, Any] = {}
                    for part in ("torso", "head", "arm_r", "arm_l", "leg_r", "leg_l"):
                        va = p_prev.get(part, (0.0, 0.0, 0.0))
                        vb = p_cur.get(part, (0.0, 0.0, 0.0))
                        blended[part] = (
                            _lerp(va[0], vb[0], w),
                            _lerp(va[1], vb[1], w),
                            _lerp(va[2], vb[2], w),
                        )
                    oa = p_prev.get("torso_loc_offset", (0.0, 0.0, 0.0))
                    ob = p_cur.get("torso_loc_offset", (0.0, 0.0, 0.0))
                    blended["torso_loc_offset"] = (
                        _lerp(oa[0], ob[0], w),
                        _lerp(oa[1], ob[1], w),
                        _lerp(oa[2], ob[2], w),
                    )
                    return blended
                return p_cur

            def _expr_at_time(t_sec: float) -> str:
                cur_e = expr_events[0][1]
                for to, ename in expr_events[1:]:
                    if to <= t_sec:
                        cur_e = ename
                return cur_e

            # Phase offset per character so idle breathing is never robotic/synchronized.
            phase = {"leo": 0.0, "max": 1.9, "kevin": 3.7}.get(cid, hash(cid) % 7 * 0.9)

            for f in range(start_f, end_f + 1):
                t_local = (f - start_f) / float(fps)
                t_global = (f - 1) / float(fps)
                pose = _pose_at_time(t_local)
                cur_base_expr = _expr_at_time(t_local)

                root_loc = base_pos.copy()
                torso_loc = rinfo["torso_loc"] + Vector(pose.get("torso_loc_offset", (0.0, 0.0, 0.0)))
                torso_deg = list(pose.get("torso", (0.0, 0.0, 0.0)))
                head_deg = list(pose.get("head", (0.0, 0.0, 0.0)))
                arm_r_deg = list(pose.get("arm_r", (0.0, 0.0, 0.0)))
                arm_l_deg = list(pose.get("arm_l", (0.0, 0.0, 0.0)))
                leg_r_deg = list(pose.get("leg_r", (0.0, 0.0, 0.0)))
                leg_l_deg = list(pose.get("leg_l", (0.0, 0.0, 0.0)))

                env_val = _sample_envelope(mouth_env, t_local, hz=20.0) if (is_speaker and not is_frozen) else 0.0

                # Subtle living idle breathing + speaker talk-bounce (disabled on shock_freeze / ending_effect).
                if not is_frozen:
                    breath = math.sin(2.0 * math.pi * 0.55 * t_global + phase)
                    torso_loc.z += 0.008 * breath
                    head_deg[0] += 1.2 * breath
                    arm_r_deg[0] += 1.4 * breath
                    arm_l_deg[0] += 1.4 * breath

                    if is_speaker and env_val > 0.05:
                        torso_loc.z += 0.022 * env_val
                        head_deg[0] -= 3.2 * env_val
                        torso_deg[0] += 2.0 * env_val

                # Time-based action cues (scale identically at 30 or 60 FPS).
                for to, cname in motion_cues:
                    dt = t_local - to
                    if dt < 0.0:
                        continue
                    if cname == "pop_jump" and dt <= 0.30:
                        u = dt / 0.30
                        root_loc.z += math.sin(math.pi * u) * 0.24
                        torso_deg[0] -= math.sin(math.pi * u) * 5.0
                        arm_r_deg[0] -= math.sin(math.pi * u) * 10.0
                        arm_l_deg[0] -= math.sin(math.pi * u) * 10.0
                    elif cname == "shake" and dt <= 0.34:
                        decay = math.exp(-5.0 * dt)
                        root_loc.x += math.sin(2.0 * math.pi * 22.0 * dt) * 0.055 * decay
                        head_deg[1] += math.sin(2.0 * math.pi * 18.0 * dt) * 5.0 * decay
                    elif cname == "lean_in":
                        w = _smoothstep(dt / 0.22)
                        root_loc += forward_vec * (0.11 * w)
                        torso_deg[0] += 9.5 * w
                        head_deg[0] -= 6.5 * w

                # Face decal expression + lip-flap swap.
                target_expr = cur_base_expr
                if (
                    is_speaker
                    and not is_frozen
                    and mouth_env
                    and cur_base_expr not in NO_LIPFLAP_EXPRESSIONS
                ):
                    if env_val >= 0.56:
                        target_expr = "talk_open"
                    elif env_val >= 0.24:
                        target_expr = "talk_mid"

                if f == start_f or char_last_expr.get(cid) != target_expr:
                    chosen = _key_decal_expression(ch, target_expr, f)
                    char_last_expr[cid] = chosen

                # Only key transform every frame when needed (or always on shot boundaries & dynamic motion).
                ch.root.location = root_loc
                ch.root.rotation_euler = Euler((0.0, 0.0, base_rz), "XYZ")
                ch.torso_pivot.location = torso_loc
                ch.torso_pivot.rotation_euler = Euler(_deg3(tuple(torso_deg)), "XYZ")
                ch.head_pivot.rotation_euler = Euler(_deg3(tuple(head_deg)), "XYZ")
                ch.arm_r_pivot.rotation_euler = Euler(_deg3(tuple(arm_r_deg)), "XYZ")
                ch.arm_l_pivot.rotation_euler = Euler(_deg3(tuple(arm_l_deg)), "XYZ")
                ch.leg_r_pivot.rotation_euler = Euler(_deg3(tuple(leg_r_deg)), "XYZ")
                ch.leg_l_pivot.rotation_euler = Euler(_deg3(tuple(leg_l_deg)), "XYZ")

                should_key = (
                    f == start_f
                    or f == end_f
                    or (not is_frozen and (f - start_f) % max(1, fps // 30) == 0)
                    or (is_speaker and not is_frozen and env_val > 0.04)
                    or any(0.0 <= (t_local - to) <= 0.36 for to, _ in motion_cues)
                )
                if should_key:
                    ch.root.keyframe_insert(data_path="location", frame=f)
                    ch.root.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.torso_pivot.keyframe_insert(data_path="location", frame=f)
                    ch.torso_pivot.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.head_pivot.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.arm_r_pivot.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.arm_l_pivot.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.leg_r_pivot.keyframe_insert(data_path="rotation_euler", frame=f)
                    ch.leg_l_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

        # Force CONSTANT at cut end on all character transforms so no sliding happens between cuts.
        for ch in chars.values():
            for obj in (
                ch.root,
                ch.torso_pivot,
                ch.head_pivot,
                ch.arm_r_pivot,
                ch.arm_l_pivot,
                ch.leg_r_pivot,
                ch.leg_l_pivot,
            ):
                _set_key_interp(obj, "location", end_f, "CONSTANT")
                _set_key_interp(obj, "rotation_euler", end_f, "CONSTANT")

    # Enforce CONSTANT interpolation on all camera cut end frames (and static starts)
    # and on all face decal visibility keys.
    for f in cam_static_start_frames:
        _set_key_interp(cam_obj, "location", f, "CONSTANT")
        _set_key_interp(cam_obj, "rotation_euler", f, "CONSTANT")
        _set_key_interp(cam_data, "lens", f, "CONSTANT")
    for f in cam_cut_end_frames:
        _set_key_interp(cam_obj, "location", f, "CONSTANT")
        _set_key_interp(cam_obj, "rotation_euler", f, "CONSTANT")
        _set_key_interp(cam_data, "lens", f, "CONSTANT")

    for ch in chars.values():
        for decal in (getattr(ch, "face_decals", {}) or {}).values():
            if decal is not None:
                _set_all_keys_interp(decal, "hide_render", "CONSTANT")
                _set_all_keys_interp(decal, "hide_viewport", "CONSTANT")

    return {"camera": cam_obj.name}


def _choose_representative_frame(shot: dict[str, Any], fps: int) -> int:
    sf = int(shot["start_frame"])
    ef = int(shot["end_frame"])
    if ef <= sf:
        return sf
    cues = shot.get("action_cues", [])
    if cues:
        first_to = float(cues[0].get("time_offset", 0.0))
        target = sf + int(round((first_to + 0.14) * fps))
        return max(sf, min(ef, target))
    return max(sf, min(ef, sf + int(round((ef - sf) * 0.45))))


def _write_png_rgb(path: Path, width: int, height: int, rgb_bytes: bytes) -> None:
    """Write an 8-bit RGB PNG using pure Python stdlib."""
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        raw.extend(rgb_bytes[y * stride : (y + 1) * stride])

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _blit_text_5x7(
    canvas: bytearray,
    cw: int,
    ch: int,
    text: str,
    x0: int,
    y0: int,
    scale: int = 2,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    cx = x0
    r, g, b = color
    for char in text.upper():
        glyph = _FONT_5X7.get(char, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y0 + gy * scale + sy
                    if py < 0 or py >= ch:
                        continue
                    row_off = py * cw * 3
                    for sx in range(scale):
                        px = cx + gx * scale + sx
                        if 0 <= px < cw:
                            idx = row_off + px * 3
                            canvas[idx] = r
                            canvas[idx + 1] = g
                            canvas[idx + 2] = b
        cx += 6 * scale


def _stitch_contact_sheet(
    items: list[tuple[Path, str]],
    out_path: Path,
    cols: int = 4,
) -> Path:
    """Stitch preview PNGs into a grid contact sheet (Pillow or Blender+5x7 bitmap fallback)."""
    if not items:
        return out_path

    cols = max(1, min(cols, len(items)))
    rows = math.ceil(len(items) / cols)
    tile_w, tile_h = 360, 640
    banner_h = 34
    pad = 10
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * (tile_h + banner_h) + (rows + 1) * pad

    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found]

        sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 22, 30))
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        except Exception:
            font = ImageFont.load_default()

        for i, (img_path, label) in enumerate(items):
            r = i // cols
            c = i % cols
            x = pad + c * (tile_w + pad)
            y = pad + r * (tile_h + banner_h + pad)
            draw.rectangle([x, y, x + tile_w, y + banner_h], fill=(32, 40, 56))
            draw.text((x + 6, y + 9), label, fill=(240, 245, 255), font=font)
            if img_path.exists():
                im = Image.open(img_path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                sheet.paste(im, (x, y + banner_h))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="PNG")
        print(f"[animate] Wrote preview contact sheet (Pillow): {out_path}")
        return out_path
    except Exception:
        pass

    # Pure Blender + NumPy/stdlib fallback with 5x7 bitmap banners.
    try:
        import numpy as np  # type: ignore[import-not-found]

        canvas_np = np.empty((sheet_h, sheet_w, 3), dtype=np.uint8)
        canvas_np[:, :] = (18, 22, 30)
        for i, (img_path, label) in enumerate(items):
            r = i // cols
            c = i % cols
            x0 = pad + c * (tile_w + pad)
            y0 = pad + r * (tile_h + banner_h + pad)
            canvas_np[y0 : min(sheet_h, y0 + banner_h), x0 : min(sheet_w, x0 + tile_w)] = (32, 40, 56)
            if img_path.exists():
                img = bpy.data.images.load(str(img_path), check_existing=False)
                try:
                    img.colorspace_settings.name = "Non-Color"
                except Exception:
                    pass
                iw, ih = img.size[0], img.size[1]
                arr = np.empty(iw * ih * 4, dtype=np.float32)
                img.pixels.foreach_get(arr)
                bpy.data.images.remove(img)
                arr = arr.reshape((ih, iw, 4))[::-1, :, :3]
                ys = np.clip((np.arange(tile_h) * ih) // tile_h, 0, ih - 1)
                xs = np.clip((np.arange(tile_w) * iw) // tile_w, 0, iw - 1)
                tile = np.clip(np.rint(arr[np.ix_(ys, xs)] * 255.0), 0, 255).astype(np.uint8)
                canvas_np[y0 + banner_h : y0 + banner_h + tile_h, x0 : x0 + tile_w] = tile
        canvas = bytearray(canvas_np.tobytes())
        for i, (_, label) in enumerate(items):
            r = i // cols
            c = i % cols
            x0 = pad + c * (tile_w + pad)
            y0 = pad + r * (tile_h + banner_h + pad)
            _blit_text_5x7(canvas, sheet_w, sheet_h, label[:29], x0 + 6, y0 + 10, scale=2, color=(240, 245, 255))
        _write_png_rgb(out_path, sheet_w, sheet_h, bytes(canvas))
        print(f"[animate] Wrote preview contact sheet (NumPy+bitmap fallback): {out_path}")
        return out_path
    except Exception:
        pass

    canvas = bytearray([18, 22, 30] * (sheet_w * sheet_h))
    for i, (img_path, label) in enumerate(items):
        r = i // cols
        c = i % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + banner_h + pad)

        for by in range(y0, min(sheet_h, y0 + banner_h)):
            row_off = by * sheet_w * 3
            for bx in range(x0, min(sheet_w, x0 + tile_w)):
                idx = row_off + bx * 3
                canvas[idx] = 32
                canvas[idx + 1] = 40
                canvas[idx + 2] = 56
        _blit_text_5x7(canvas, sheet_w, sheet_h, label[:29], x0 + 6, y0 + 10, scale=2, color=(240, 245, 255))

        if img_path.exists():
            img = bpy.data.images.load(str(img_path), check_existing=False)
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
            iw, ih = img.size[0], img.size[1]
            px_flat = list(img.pixels[:])
            bpy.data.images.remove(img)
            for ty in range(tile_h):
                sy = ih - 1 - int(ty * ih / tile_h)
                sy = max(0, min(ih - 1, sy))
                dst_row = (y0 + banner_h + ty) * sheet_w * 3
                src_row = sy * iw * 4
                for tx in range(tile_w):
                    sx = int(tx * iw / tile_w)
                    sx = max(0, min(iw - 1, sx))
                    sidx = src_row + sx * 4
                    didx = dst_row + (x0 + tx) * 3
                    canvas[didx] = max(0, min(255, int(round(px_flat[sidx] * 255.0))))
                    canvas[didx + 1] = max(0, min(255, int(round(px_flat[sidx + 1] * 255.0))))
                    canvas[didx + 2] = max(0, min(255, int(round(px_flat[sidx + 2] * 255.0))))

    _write_png_rgb(out_path, sheet_w, sheet_h, bytes(canvas))
    print(f"[animate] Wrote preview contact sheet (bitmap fallback): {out_path}")
    return out_path


def _write_timeline_json(
    timeline_path: Path,
    fps: int,
    total_frames: int,
    width: int,
    height: int,
    shots: list[dict[str, Any]],
    ending_shot_id: str,
) -> dict[str, Any]:
    tl_shots = [
        {
            "id": s["id"],
            "speaker": s.get("speaker", ""),
            "line": s.get("line", ""),
            "start_frame": int(s["start_frame"]),
            "end_frame": int(s["end_frame"]),
            "start_sec": float(s["start_sec"]),
            "end_sec": float(s["end_sec"]),
            "camera": s.get("camera", "wide"),
        }
        for s in shots
    ]

    ending_frames = {"start_frame": tl_shots[-1]["start_frame"], "end_frame": tl_shots[-1]["end_frame"]} if tl_shots else {"start_frame": 1, "end_frame": 1}
    if ending_shot_id:
        for s in tl_shots:
            if s["id"] == ending_shot_id:
                ending_frames = {"start_frame": s["start_frame"], "end_frame": s["end_frame"]}
                break

    payload = {
        "fps": int(fps),
        "total_frames": int(total_frames),
        "width": int(width),
        "height": int(height),
        "shots": tl_shots,
        "ending_effect_frames": ending_frames,
    }
    timeline_path.parent.mkdir(parents=True, exist_ok=True)
    with timeline_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[animate] Wrote timeline: {timeline_path} ({total_frames} frames @ {fps} fps)")
    return payload


def run_pipeline(
    repo_root: str | Path,
    story_path: str | Path,
    manifest_path: str | Path | None = None,
    mode: str = "preview",
    fps: int = 30,
    samples: int | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    save_blend: str | Path | None = None,
    prefer_gpu: bool = True,
    engine: str = "CYCLES",
    render_reactions: bool = True,
) -> dict[str, Any]:
    """Build the vault scene, R6+ rigs, reaction cutouts, timeline, and render outputs."""
    if bpy is None:
        raise RuntimeError("run_pipeline() must be executed inside Blender's Python environment.")

    repo_root = Path(repo_root).resolve()
    story_path = Path(story_path).resolve()
    outputs_dir = repo_root / "outputs"
    assets_dir = repo_root / "assets"
    expr_dir = assets_dir / "expressions"
    reactions_dir = outputs_dir / "reactions"
    frames_dir = outputs_dir / "frames"
    preview_dir = outputs_dir / "preview_frames"
    timeline_path = outputs_dir / "timeline.json"

    story = _load_json(story_path)
    fps = max(1, int(fps))
    res = story.get("resolution", [1080, 1920])
    target_w, target_h = int(res[0]), int(res[1])

    resolved_manifest: dict[str, Any] | None = None
    if manifest_path is not None:
        mp = Path(manifest_path).resolve()
        if mp.exists():
            resolved_manifest = _load_json(mp)
    else:
        default_mp = outputs_dir / "audio" / "manifest.json"
        if default_mp.exists():
            resolved_manifest = _load_json(default_mp)

    shots, total_frames = _resolve_shots_timing(story, resolved_manifest, fps)
    ending_shot_id = str(story.get("ending_effect", {}).get("shot_id", ""))

    # Ensure all expression PNG decals exist.
    expr_paths = ensure_expressions(expr_dir, names=DEFAULT_EXPRESSIONS, force=False)

    # Clear & configure Blender scene.
    scene = _clear_scene()
    default_samples = 16 if mode == "preview" else 48
    render_samples = int(samples) if samples is not None else default_samples
    active_engine = _configure_render_engine(
        scene,
        engine=engine,
        samples=render_samples,
        prefer_gpu=prefer_gpu,
        adaptive_threshold=0.03 if mode == "preview" else 0.02,
    )

    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = total_frames

    # Build vault environment & R6+ heroes.
    set_col = build_vault_set(scene, assets_dir)
    chars_root_col = bpy.data.collections.new("Characters")
    scene.collection.children.link(chars_root_col)

    chars: dict[str, Any] = {}
    default_positions = {
        "kevin": (-1.22, 0.18, 0.0),
        "leo": (0.0, -0.12, 0.0),
        "max": (1.22, 0.18, 0.0),
    }
    for cid, ccfg in story.get("characters", {}).items():
        ch = build_r6_character(cid, ccfg, expr_paths, chars_root_col)
        pos = default_positions.get(cid, (0.0, 0.0, 0.0))
        ch.root.location = Vector(pos)
        chars[cid] = ch

    rest = _capture_rest_state(chars)

    # Render transparent reaction cutouts BEFORE timeline animation keys exist.
    reaction_paths: list[Path] = []
    if render_reactions:
        reaction_paths = _render_reaction_cutouts(
            scene=scene,
            set_col=set_col,
            chars=chars,
            rest=rest,
            story=story,
            reactions_dir=reactions_dir,
            base_samples=render_samples,
        )

    # Key cameras, character poses, lip-flaps, talk-bounce, and cues.
    _animate_scene(scene, story, shots, chars, rest, fps)

    timeline = _write_timeline_json(
        timeline_path=timeline_path,
        fps=fps,
        total_frames=total_frames,
        width=target_w,
        height=target_h,
        shots=shots,
        ending_shot_id=ending_shot_id,
    )

    if save_blend is not None:
        blend_path = Path(save_blend).resolve()
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
        print(f"[animate] Saved .blend: {blend_path}")

    result: dict[str, Any] = {
        "mode": mode,
        "engine": active_engine,
        "fps": fps,
        "total_frames": total_frames,
        "timeline_path": str(timeline_path),
        "reactions": [str(p) for p in reaction_paths],
    }

    if mode == "preview":
        preview_dir.mkdir(parents=True, exist_ok=True)
        scene.render.resolution_x = target_w // 2
        scene.render.resolution_y = target_h // 2
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"

        items: list[tuple[Path, str]] = []
        for idx, shot in enumerate(shots):
            rf = _choose_representative_frame(shot, fps)
            scene.frame_set(rf)
            out_img = preview_dir / f"{shot['id']}.png"
            scene.render.filepath = str(out_img)
            bpy.ops.render.render(write_still=True)
            label = f"{idx + 1:02d} {shot.get('speaker', '').upper()} {shot.get('camera', '')} F{rf}"
            items.append((out_img, label))
            print(f"[animate] Preview shot {idx + 1}/{len(shots)} frame {rf} -> {out_img.name}")

        sheet_path = outputs_dir / "preview_contact_sheet.png"
        _stitch_contact_sheet(items, sheet_path, cols=4)
        result["contact_sheet"] = str(sheet_path)
        result["preview_frames"] = [str(p) for p, _ in items]
    elif mode == "render":
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.resolution_x = target_w
        scene.render.resolution_y = target_h
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.image_settings.color_mode = "RGB"

        sf = max(1, int(start_frame)) if start_frame is not None else 1
        ef = min(total_frames, int(end_frame)) if end_frame is not None else total_frames
        if sf > ef:
            raise ValueError(f"Invalid frame range: start_frame={sf} > end_frame={ef}")

        scene.frame_start = sf
        scene.frame_end = ef
        scene.render.filepath = str(frames_dir / "frame_####")
        scene.render.use_file_extension = True
        bpy.ops.render.render(animation=True)
        result["frames_dir"] = str(frames_dir)
        result["rendered_range"] = [sf, ef]
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'preview' or 'render')")

    return result
