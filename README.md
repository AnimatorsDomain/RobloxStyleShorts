# RobloxStyleShorts — Blender 5.3 Headless Animation Pipeline

Reusable Python pipeline for generating vertical **9:16 (1080×1920, 24 fps)** YouTube Shorts comedy skits inspired by fast-paced Roblox animated shorts — blocky R6 rigs, snappy dialogue cuts, procedural expressive face decals, and a bright stylized cartoon street set.

Runs **100% headless** with **zero external assets** and **zero paid tools**.

---

## Project Layout

| Path | Purpose |
| --- | --- |
| `shot_list.json` | Data-driven skit definition (sample 18s / 432-frame comedy skit: *"Free Robux?"*) |
| `render_short.py` | CLI entry point invoked by headless Blender |
| `src/expressions.py` | Generates crisp 512×512 transparent RGBA face decals (`neutral`, `shock`, `angry`, `smug`, `laugh`) |
| `src/rig_r6.py` | Builds beveled blocky R6 character rigs with shoulder/hip/neck pivots and curved swappable face decals |
| `src/scene_town.py` | Builds the stylized cartoon town set (sidewalk, street, crosswalk, buildings, bench, lamppost, `"BLOX AVE"` sign, clouds, lighting) |
| `src/animate.py` | Reads `shot_list.json`, keys poses/expressions/breathing/camera cuts, builds preview contact sheets, and configures Cycles rendering |

> **Zero-dependency fallbacks:** Pillow is used automatically when installed (2× supersampled decals & TrueType labels). Inside vanilla Blender Python without Pillow, built-in anti-aliased stdlib/NumPy fallbacks handle face decals, the `"BLOX AVE"` street sign, and contact-sheet caption banners automatically.

---

## Quick Start

### 1. Fast Framing Preview (Contact Sheet)
Renders one representative **540×960** key frame from every camera cut and stitches them into `outputs/preview_contact_sheet.png`:

```bash
blender --background --python render_short.py -- --mode preview
```

### 2. Full 1080×1920 Render
Configures Cycles (auto-detects GPU `OPTIX`/`CUDA`/`HIP`/`ONEAPI`/`METAL` with CPU fallback), **28 samples** (configurable in 24–32 range) with adaptive sampling and safe denoising, and writes PNG frames to `outputs/frames/frame_0001.png` .. `frame_0432.png`:

```bash
blender --background --python render_short.py -- --mode render
```

### Optional CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--shot-list PATH` | `shot_list.json` | Path to a custom skit JSON file |
| `--samples N` | `16` (preview) / `28` (render) | Override Cycles sample count |
| `--start-frame N` | `1` | First frame for `--mode render` |
| `--end-frame N` | `total_frames` | Last frame for `--mode render` |
| `--save-blend PATH` | *(none)* | Save generated `.blend` file before rendering |
| `--cpu` | off | Force Cycles CPU rendering |

### Assemble Frames into an MP4 Short (Optional)

```bash
ffmpeg -framerate 24 -i outputs/frames/frame_%04d.png \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
  outputs/short.mp4
```

### Regenerate Face Decals Standalone (Optional)

```bash
python3 src/expressions.py
```

---

## Editing `shot_list.json` for New Skits

### Top-Level Fields

```json
{
  "title": "My New Skit",
  "fps": 24,
  "resolution": [1080, 1920],
  "total_frames": 432,
  "duration_seconds": 18.0,
  "characters": { ... },
  "shots": [ ... ]
}
```

### Customizing Characters

Each entry under `"characters"` defines an R6 rig instantiated automatically. Colors are standard **sRGB** (`0.0–1.0`) and are converted to scene-linear RGB internally:

```json
"jake": {
  "display_name": "Jake",
  "outfit": "hoodie",
  "shirt_color": [0.88, 0.14, 0.16],
  "shirt_accent_color": [0.68, 0.08, 0.10],
  "pants_color": [0.16, 0.22, 0.34],
  "skin_color": [0.98, 0.80, 0.56],
  "hair_color": [0.22, 0.13, 0.07],
  "shoe_color": [0.92, 0.92, 0.95]
}
```

- `"outfit"`: `"hoodie"` (long sleeves, kangaroo pocket, hood, drawstrings, spiky hair) or `"tshirt"` (short sleeves, bare forearms, collar, side-parted hair).

### Shot Fields

Each object in `"shots"` describes one camera cut:

```json
{
  "id": 6,
  "start_frame": 205,
  "end_frame": 240,
  "start_time": 8.5,
  "end_time": 10.0,
  "camera": "dramatic_zoom",
  "camera_target": "jake",
  "speaker": "jake",
  "subtitle": "...Wait. Why am I logged in as NoobLover99?!",
  "characters": {
    "jake": {
      "position": [-0.86, 0.0, 0.0],
      "rotation_z": 4.0,
      "pose": "idle",
      "expression": "neutral"
    }
  },
  "action_cues": [
    {
      "frame_offset": 10,
      "character": "jake",
      "expression": "shock",
      "pose": "shock_arms_up",
      "cue": "pop_jump"
    }
  ]
}
```

> **Rotation convention:** Characters face `-Y` toward the camera. Positive `rotation_z` (degrees) turns a character toward `+X` (right, e.g. Jake facing Sam), and negative `rotation_z` turns them toward `-X` (left, e.g. Sam facing Jake).

### Built-In Presets

| Category | Valid Values |
| --- | --- |
| **`camera`** | `wide`, `closeup_jake`, `closeup_sam`, `dramatic_zoom` (uses `camera_target` or `speaker`) |
| **`pose`** | `idle`, `wave`, `point`, `shock_arms_up`, `facepalm`, `shrug` |
| **`expression`** | `neutral`, `shock`, `angry`, `smug`, `laugh` |
| **`action_cues[].cue`** | `pop_jump` (snappy comedic hop), `shake` (angry horizontal jitter) |

---

## Blender 5.3 Compatibility Notes

- Uses Blender 4.4+/5.x **Slotted Actions API** (`bpy_extras.anim_utils` channelbags) to set `CONSTANT` stepped camera/expression cuts and `BEZIER` dramatic zooms — with safe fallback for older versions.
- Uses **zero Booleans** and avoids removed APIs (`use_auto_smooth`, `action.fcurves`, legacy `Specular` socket).
- Safely probes Cycles denoising by testing `OPENIMAGEDENOISE` / `OPTIX` assignment directly (handles dynamic RNA `enum_items` in Blender 5.x) and falls back cleanly with a warning if a build has no denoiser compiled.
