"""Headless Blender CLI wrapper for RobloxStyleShorts animation and rendering.

Usage:
    blender --background --python src/render_blender.py -- --mode preview --fps 30
    blender --background --python src/render_blender.py -- --mode render --fps 60 --samples 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        user_args = argv[argv.index("--") + 1 :]
    else:
        user_args = []

    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run the RobloxStyleShorts Blender animation & render pipeline."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_root,
        help="Repository root directory (default: parent of src/).",
    )
    parser.add_argument(
        "--story",
        type=Path,
        default=None,
        help="Path to story.json (default: <repo-root>/story.json).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to audio manifest.json (default: <repo-root>/outputs/audio/manifest.json if present).",
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "render"),
        default="preview",
        help="preview = contact sheet of representative frames; render = full PNG frame sequence.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Target frames per second (e.g. 30 or 60).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Render sample count override.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Optional inclusive start frame override for partial renders.",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional inclusive end frame override for partial renders.",
    )
    parser.add_argument(
        "--save-blend",
        type=Path,
        default=None,
        help="Optional path to save the animated .blend file.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU rendering instead of auto-detecting GPU.",
    )
    parser.add_argument(
        "--engine",
        choices=("CYCLES", "EEVEE"),
        default="CYCLES",
        help="Render engine: CYCLES (default) or EEVEE.",
    )
    parser.add_argument(
        "--skip-reactions",
        action="store_true",
        help="Skip rendering transparent 480x480 reaction cutouts.",
    )
    return parser.parse_args(user_args)


def main() -> int:
    args = _parse_args(sys.argv)
    repo_root = args.repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.animate import run_pipeline

    story_path = (args.story if args.story is not None else repo_root / "story.json").resolve()
    manifest_path = args.manifest.resolve() if args.manifest is not None else None
    save_blend = args.save_blend.resolve() if args.save_blend is not None else None

    result = run_pipeline(
        repo_root=repo_root,
        story_path=story_path,
        manifest_path=manifest_path,
        mode=args.mode,
        fps=args.fps,
        samples=args.samples,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        save_blend=save_blend,
        prefer_gpu=not args.cpu,
        engine=args.engine,
        render_reactions=not args.skip_reactions,
    )
    print(f"[render_blender] Completed mode={args.mode} fps={args.fps} total_frames={result.get('total_frames')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
