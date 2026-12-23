#!/usr/bin/env python3
"""Host CLI orchestrator for the RobloxStyleShorts automated pipeline.

Stages:
  audio   -> Synthesize dialogue WAVs (ElevenLabs or offline stubs), SFX WAVs,
             and outputs/audio/manifest.json.
  preview -> Headless Blender contact sheet (540x960 per shot) + reaction cutouts
             + outputs/timeline.json.
  render  -> Headless Blender full PNG sequence (1080x1920) + reaction cutouts
             + outputs/timeline.json.
  compose -> Grayscale shock-collage ending, bold word-by-word animated captions,
             ffmpeg dialogue+SFX mix, and H.264/AAC MP4 export.
  all     -> audio -> render -> compose (prints path to final MP4).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_blender(blender_arg: str) -> str:
    candidate = Path(blender_arg).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(blender_arg)
    if found:
        return found
    raise FileNotFoundError(
        f"Blender executable not found: '{blender_arg}'. "
        "Pass --blender /path/to/blender (Blender 5.3.1 recommended)."
    )


def _run_audio(story_path: Path, audio_dir: Path, fps: int, offline: bool) -> Path:
    from src.tts import build_audio_manifest

    print(f"[pipeline] Building audio manifest (fps={fps}, offline={offline})...")
    manifest_path = build_audio_manifest(
        story_path=story_path,
        out_dir=audio_dir,
        fps=fps,
        offline=offline,
    )
    print(f"[pipeline] Audio manifest ready: {manifest_path}")
    return manifest_path


def _run_blender(
    blender_arg: str,
    repo_root: Path,
    story_path: Path,
    manifest_path: Path | None,
    mode: str,
    fps: int,
    engine: str,
    samples: int | None,
    start_frame: int | None,
    end_frame: int | None,
    save_blend: Path | None,
    cpu: bool,
    skip_reactions: bool = False,
) -> None:
    blender_bin = _resolve_blender(blender_arg)
    script_path = repo_root / "src" / "render_blender.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Blender wrapper script not found: {script_path}")

    cmd: list[str] = [
        blender_bin,
        "--background",
        "--python",
        str(script_path),
        "--",
        "--repo-root",
        str(repo_root),
        "--story",
        str(story_path),
        "--mode",
        mode,
        "--fps",
        str(fps),
        "--engine",
        engine,
    ]
    if manifest_path is not None and manifest_path.is_file():
        cmd.extend(["--manifest", str(manifest_path)])
    if samples is not None:
        cmd.extend(["--samples", str(samples)])
    if start_frame is not None:
        cmd.extend(["--start-frame", str(start_frame)])
    if end_frame is not None:
        cmd.extend(["--end-frame", str(end_frame)])
    if save_blend is not None:
        cmd.extend(["--save-blend", str(save_blend.resolve())])
    if cpu:
        cmd.append("--cpu")
    if skip_reactions:
        cmd.append("--skip-reactions")

    print(
        f"[pipeline] Running Blender ({mode}, engine={engine}, fps={fps}"
        f"{f', samples={samples}' if samples is not None else ''})..."
    )
    proc = subprocess.run(cmd, cwd=str(repo_root), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender exited with non-zero status {proc.returncode}.")


def _run_compose(
    repo_root: Path,
    story_path: Path,
    manifest_path: Path,
    timeline_path: Path,
    frames_dir: Path,
    output_mp4: Path,
    fps: int,
    skip_captions: bool,
    skip_ending: bool,
) -> Path:
    from src.compose import compose_short

    print(f"[pipeline] Composing final video (fps={fps}) -> {output_mp4}")
    return compose_short(
        repo_root=repo_root,
        story_path=story_path,
        manifest_path=manifest_path,
        timeline_path=timeline_path,
        frames_dir=frames_dir,
        output_mp4=output_mp4,
        fps=fps,
        skip_captions=skip_captions,
        skip_ending=skip_ending,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orchestrate audio, Blender 3D rendering, and MP4 composition for RobloxStyleShorts."
    )
    parser.add_argument(
        "--mode",
        choices=("audio", "preview", "render", "compose", "all"),
        default="preview",
        help="Pipeline stage to run (default: preview).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        choices=(30, 60),
        default=30,
        help="Target frame rate: 30 or 60 (default: 30).",
    )
    parser.add_argument(
        "--story",
        type=Path,
        default=Path("story.json"),
        help="Path to story.json (default: story.json).",
    )
    parser.add_argument(
        "--blender",
        type=str,
        default="blender",
        help="Blender binary name or absolute path (default: blender).",
    )
    parser.add_argument(
        "--engine",
        choices=("CYCLES", "EEVEE"),
        default="CYCLES",
        help="Blender render engine: CYCLES or EEVEE (default: CYCLES).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional Blender sample count override.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Optional inclusive start frame for partial render.",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional inclusive end frame for partial render.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use offline stub dialogue audio instead of calling ElevenLabs API.",
    )
    parser.add_argument(
        "--save-blend",
        type=Path,
        default=None,
        help="Optional path to save the generated Blender .blend file.",
    )
    parser.add_argument(
        "--skip-captions",
        action="store_true",
        help="Disable word-by-word captions during compose.",
    )
    parser.add_argument(
        "--skip-ending",
        action="store_true",
        help="Disable grayscale shock-collage ending during compose.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/short.mp4"),
        help="Final MP4 output path (default: outputs/short.mp4).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU rendering in Blender instead of auto-detecting GPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = REPO_ROOT
    story_path = (args.story if args.story.is_absolute() else repo_root / args.story).resolve()
    audio_dir = repo_root / "outputs" / "audio"
    manifest_path = audio_dir / "manifest.json"
    timeline_path = repo_root / "outputs" / "timeline.json"
    frames_dir = repo_root / "outputs" / "frames"
    output_mp4 = (args.output if args.output.is_absolute() else repo_root / args.output).resolve()

    if not story_path.is_file():
        print(f"[pipeline] error: story file not found: {story_path}", file=sys.stderr)
        return 1

    try:
        if args.mode == "audio":
            _run_audio(story_path, audio_dir, fps=args.fps, offline=args.offline)
            return 0

        if args.mode == "preview":
            if args.offline or not manifest_path.is_file():
                manifest_path = _run_audio(story_path, audio_dir, fps=args.fps, offline=args.offline)
            _run_blender(
                blender_arg=args.blender,
                repo_root=repo_root,
                story_path=story_path,
                manifest_path=manifest_path if manifest_path.is_file() else None,
                mode="preview",
                fps=args.fps,
                engine=args.engine,
                samples=args.samples,
                start_frame=args.start_frame,
                end_frame=args.end_frame,
                save_blend=args.save_blend,
                cpu=args.cpu,
                skip_reactions=args.skip_ending,
            )
            print(f"[pipeline] Preview contact sheet: {repo_root / 'outputs' / 'preview_contact_sheet.png'}")
            return 0

        if args.mode == "render":
            if args.offline or not manifest_path.is_file():
                manifest_path = _run_audio(story_path, audio_dir, fps=args.fps, offline=args.offline)
            _run_blender(
                blender_arg=args.blender,
                repo_root=repo_root,
                story_path=story_path,
                manifest_path=manifest_path if manifest_path.is_file() else None,
                mode="render",
                fps=args.fps,
                engine=args.engine,
                samples=args.samples,
                start_frame=args.start_frame,
                end_frame=args.end_frame,
                save_blend=args.save_blend,
                cpu=args.cpu,
                skip_reactions=args.skip_ending,
            )
            print(f"[pipeline] Rendered frames directory: {frames_dir}")
            return 0

        if args.mode == "compose":
            final_mp4 = _run_compose(
                repo_root=repo_root,
                story_path=story_path,
                manifest_path=manifest_path,
                timeline_path=timeline_path,
                frames_dir=frames_dir,
                output_mp4=output_mp4,
                fps=args.fps,
                skip_captions=args.skip_captions,
                skip_ending=args.skip_ending,
            )
            print(f"[pipeline] Final MP4: {final_mp4}")
            return 0

        if args.mode == "all":
            manifest_path = _run_audio(story_path, audio_dir, fps=args.fps, offline=args.offline)
            _run_blender(
                blender_arg=args.blender,
                repo_root=repo_root,
                story_path=story_path,
                manifest_path=manifest_path,
                mode="render",
                fps=args.fps,
                engine=args.engine,
                samples=args.samples,
                start_frame=args.start_frame,
                end_frame=args.end_frame,
                save_blend=args.save_blend,
                cpu=args.cpu,
                skip_reactions=args.skip_ending,
            )
            final_mp4 = _run_compose(
                repo_root=repo_root,
                story_path=story_path,
                manifest_path=manifest_path,
                timeline_path=timeline_path,
                frames_dir=frames_dir,
                output_mp4=output_mp4,
                fps=args.fps,
                skip_captions=args.skip_captions,
                skip_ending=args.skip_ending,
            )
            print(f"[pipeline] DONE! Final MP4: {final_mp4}")
            return 0

    except Exception as exc:
        print(f"[pipeline] error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
