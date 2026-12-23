"""CLI entry point for headless Blender 5.3+ YouTube Shorts generation.

Usage:
    blender --background --python render_short.py -- --mode preview
    blender --background --python render_short.py -- --mode render
    blender --background --python render_short.py -- --mode render --samples 24 --start-frame 1 --end-frame 48
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _extract_cli_args(argv: List[str]) -> List[str]:
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    return []


def _parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="render_short.py",
        description="Render 9:16 Roblox-style comedy shorts from shot_list.json in headless Blender.",
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "render"),
        default="preview",
        help="preview: render 1 frame/shot contact sheet (540x960 tiles); render: full 1080x1920 PNG sequence.",
    )
    parser.add_argument(
        "--shot-list",
        type=Path,
        default=REPO_ROOT / "shot_list.json",
        help="Path to the shot_list.json file (default: ./shot_list.json).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override Cycles sample count (default: 16 for preview, 28 for render).",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Optional first frame for --mode render.",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional last frame for --mode render.",
    )
    parser.add_argument(
        "--save-blend",
        type=Path,
        default=None,
        help="Optional path to save the generated .blend scene before rendering.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force Cycles CPU rendering instead of auto-detecting GPU.",
    )
    parser.add_argument(
        "--no-post",
        action="store_true",
        help="Skip grayscale shock-ending overlay inside Blender (useful before running python3 src/post_effects.py with Pillow).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args(_extract_cli_args(sys.argv))

    from src.animate import run_pipeline

    shot_list_path = args.shot_list.resolve()
    if not shot_list_path.exists():
        raise FileNotFoundError(f"Shot list not found: {shot_list_path}")

    run_pipeline(
        repo_root=REPO_ROOT,
        shot_list_path=shot_list_path,
        mode=args.mode,
        samples=args.samples,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        save_blend=args.save_blend,
        prefer_gpu=not args.cpu,
        apply_post=not args.no_post,
    )


if __name__ == "__main__":
    main()
