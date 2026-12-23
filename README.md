# RobloxStyleShorts — Blender 5.3 Headless Animation Pipeline

Reusable Python pipeline for generating vertical **9:16 (1080×1920, 24 fps)** YouTube Shorts comedy skits inspired by fast-paced Roblox animated shorts — permanent 3-character comedy trio, 12 procedural cartoon expressions, snappy dialogue cuts, bright stylized town set, **automatic grayscale shock-collage endings**, and one-click **Google Colab GPU rendering**.

Runs **100% headless** with **zero external assets** and **zero paid tools**.

---

## Project Layout

| Path | Purpose |
| --- | --- |
| `shot_list.json` | Data-driven skit definition (sample 21s / 504-frame trio skit: *"Do Not Press the Red Button"*) |
| `render_short.py` | CLI entry point invoked by headless Blender |
| `render_colab.ipynb` | Ready-to-run Google Colab T4/L4 GPU notebook with optional Google Drive saving |
| `src/expressions.py` | Generates 12 crisp 512×512 transparent RGBA face decals |
| `src/rig_r6.py` | Builds beveled blocky R6 character rigs (`hoodie`, `tshirt`, `tshirt_cap` with backwards cap) and curved swappable face decals |
| `src/scene_town.py` | Builds the stylized cartoon street set (sidewalk, street, crosswalk, buildings, bench, lamppost, `"BLOX AVE"` sign, red button pedestal, trees, clouds, sunny lighting) |
| `src/animate.py` | Drives poses, breathing, expression swaps, stepped cuts, dramatic zooms, reaction cutouts, contact-sheet stitching, and Cycles CPU/GPU rendering |
| `src/post_effects.py` | Applies high-contrast grayscale + vignette + tilted white-bordered shocked reaction cutouts to ending frames |

> **Zero-dependency fallbacks:** Pillow is used automatically when installed (2× supersampled face decals, TrueType banners, and rotated sticker borders). Inside vanilla Blender Python without Pillow, built-in stdlib/NumPy fallbacks handle decals, the `"BLOX AVE"` sign, contact-sheet labels, and grayscale ending overlays automatically.

---

## Quick Start — Option A: Google Colab (Recommended, Free GPU)

1. Open [render_colab.ipynb](render_colab.ipynb) in Google Colab (`File → Upload notebook`, or open from GitHub).
2. Switch runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run cells 1–5 in order:
   - Mounts Google Drive (toggle `SAVE_TO_DRIVE = True`) so `short.mp4` and the preview sheet save safely to `MyDrive/RobloxStyleShorts_Outputs/`.
   - Clones or `git pull`s the latest `shot_list.json` and installs headless Blender 5.3.1, `ffmpeg`, and Pillow.
   - Renders a fast contact-sheet preview, then full **1080×1920** GPU frames (`--no-post`), applies crisp rotated grayscale shock cutouts via `python3 src/post_effects.py`, and stitches `outputs/short.mp4`.

## Quick Start — Option B: Local Headless Blender

### 1. Fast Framing Preview (Contact Sheet)
Renders one representative **540×960** key frame from every cut into `outputs/preview_contact_sheet.png`:
```bash
blender --background --python render_short.py -- --mode preview
```

### 2. Full 1080×1920 Render
Configures Cycles (auto-detects GPU `OPTIX`/`CUDA`/`HIP`/`ONEAPI`/`METAL` with CPU fallback), **28 samples** with adaptive sampling and safe denoising, writes `outputs/frames/frame_0001.png` .. `frame_0504.png`, and applies `ending_effect` automatically:
```bash
blender --background --python render_short.py -- --mode render
```

### 3. Assemble MP4 with `ffmpeg`
```bash
ffmpeg -y -framerate 24 -i outputs/frames/frame_%04d.png \
  -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \
  outputs/short.mp4
```

### Optional CLI Flags (`render_short.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--shot-list PATH` | `shot_list.json` | Path to a custom skit JSON file |
| `--samples N` | `16` (preview) / `28` (render) | Override Cycles sample count |
| `--start-frame N` | `1` | First frame for `--mode render` |
| `--end-frame N` | `total_frames` | Last frame for `--mode render` |
| `--save-blend PATH` | *(none)* | Save generated `.blend` file before rendering |
| `--cpu` | off | Force Cycles CPU rendering |
| `--no-post` | off | Skip grayscale ending overlay in Blender (used in Colab before running `python3 src/post_effects.py` with Pillow) |

---

## Permanent Main Cast

| Character | Role | Look |
| --- | --- | --- |
| **Leo** (`leo`) | Normal straight man | Emerald green hoodie, dark slate jeans, neat brown quiff |
| **Max** (`max`) | Slightly dumb wingman | Royal blue short-sleeve tee, charcoal pants, side-parted dark hair |
| **Kevin** (`kevin`) | Absolute dimwit | Sunny orange tee, backwards tilted red cap, denim pants, yellow sneakers |

---

## Editing `shot_list.json` for New Skits

### Presets

| Category | Valid Values |
| --- | --- |
| **`camera`** | `wide` (`trio_wide`), `shock_freeze`, `closeup_<char_id>` (e.g. `closeup_leo`, `closeup_max`, `closeup_kevin`), `dramatic_zoom` (uses `camera_target` or `speaker`) |
| **`pose`** | `idle`, `wave`, `point`, `shock_arms_up`, `facepalm`, `shrug`, `think`, `hands_on_head`, `celebrate` |
| **`expression`** | `neutral`, `shock`, `angry`, `smug`, `laugh`, `dumb`, `confused`, `deadpan`, `cry`, `evil_grin`, `mindblown`, `wink` |
| **`action_cues[].cue`** | `pop_jump`, `shake` (plus optional `pose` / `expression` mid-shot swaps at `frame_offset`) |
| **`outfit`** | `hoodie`, `tshirt`, `tshirt_cap` (supports `cap_color`) |

### Grayscale Shock-Collage Ending (`ending_effect`)

Add an `"ending_effect"` block to automatically render transparent 3D shocked-character portrait cutouts, convert ending frames to high-contrast grayscale with vignette, and pop tilted bordered reaction cards in on the beat:

```json
"ending_effect": {
  "type": "grayscale_shock_collage",
  "start_frame": 457,
  "end_frame": 504,
  "contrast": 1.34,
  "vignette": 0.65,
  "reaction_cards": [
    {
      "character": "leo",
      "expression": "mindblown",
      "position": "top_left",
      "scale": 0.33,
      "tilt_deg": -9.0,
      "appear_offset": 0
    }
  ]
}
```

Valid named positions: `top_left`, `top_right`, `bottom_left`, `bottom_right`, `mid_left`, `mid_right`, `center_top` (or `[x, y]` normalized `0..1` coordinates). You can re-run `python3 src/post_effects.py` anytime to tweak borders/timing without re-rendering Blender frames.

---

## After Rendering (Turning `short.mp4` into a Upload-Ready Short)

1. **Voiceover / TTS** — Generate snappy character voices matching the shot timestamps in `shot_list.json` (`start_time` → `end_time`) using distinct pitches/voices for Leo, Max, and Kevin.
2. **Sound Effects (SFX)** — Drop classic cartoon pops/boings on `pop_jump` cues, record-scratch / vine-boom / bass-drop right at `ending_effect.start_frame`, and subtle upbeat background music ducked under dialogue.
3. **Auto-Captions** — Burn bold high-contrast pop-in subtitles (CapCut / DaVinci / `ffmpeg` SRT) in the lower third.
4. **Next Episode Loop** — Replace `shot_list.json`, `git push`, run `!git pull` in Colab, and render the next Short!

---

## Blender 5.3 Compatibility Notes

- Uses Blender 4.4+/5.x **Slotted Actions API** (`bpy_extras.anim_utils` channelbags) with safe fallback for older versions.
- Uses **zero Booleans** and avoids removed APIs (`use_auto_smooth`, `action.fcurves`, legacy `Specular` socket).
- Safely probes Cycles denoising by testing `OPENIMAGEDENOISE` / `OPTIX` assignment directly (handles dynamic RNA `enum_items` in Blender 5.x).
