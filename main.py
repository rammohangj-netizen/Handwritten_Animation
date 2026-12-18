"""
main.py - CLI tool for generating handwritten draw-on animations from static images,
text, and mathematical formulas.
Supports strict line clustering, left-to-right character sequencing, curvature-based velocity,
pen-up flight physics, stroke vs. solid fill separation, and 100% pixel-perfect completion guarantee.
"""

import os
import sys
import time
import argparse

from tracer import ImageTracer
from path_solver import PathSolver
from renderer import AnimationRenderer, HandOverlay
from text_renderer import TextFormulaRenderer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert static sketches, diagrams, text, or formulas into handwritten draw-on animations using OpenCV and FFmpeg."
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Path to source image (PNG with transparency or JPG with light/dark background)."
    )
    parser.add_argument(
        "--text", "-t",
        default=None,
        help="Raw text/formula string to render and animate (use '\\n' for newlines)."
    )
    parser.add_argument(
        "--text-file",
        default=None,
        help="Path to text file containing multiline formulas/text to render and animate."
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=56,
        help="Font size for rendered text/formulas. Default: 56"
    )
    parser.add_argument(
        "--output", "-o",
        default="output.mp4",
        help="Path to output video or animation (.mp4, .webm, .mov, or .gif). Default: output.mp4"
    )
    parser.add_argument(
        "--duration", "-d",
        type=float,
        default=5.0,
        help="Total duration of the video in seconds. Default: 5.0"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Video frame rate. Default: 30"
    )
    parser.add_argument(
        "--bg-color",
        default="#ffffff",
        help="Background color ('#ffffff', hex code, or 'transparent'). Default: #ffffff"
    )
    parser.add_argument(
        "--hand-overlay",
        default=None,
        help="Optional path to pen/hand PNG image with alpha channel."
    )
    parser.add_argument(
        "--hand-offset-x",
        type=int,
        default=0,
        help="X offset of the pen tip within the hand overlay image. Default: 0"
    )
    parser.add_argument(
        "--hand-offset-y",
        type=int,
        default=0,
        help="Y offset of the pen tip within the hand overlay image. Default: 0"
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.3,
        help="EMA smoothing factor for pen-up flight movement. Default: 0.3"
    )
    parser.add_argument(
        "--order",
        choices=["natural", "top-to-bottom", "left-to-right"],
        default="natural",
        help="Component drawing sequence order. Default: natural"
    )
    parser.add_argument(
        "--radius-scale",
        type=float,
        default=1.1,
        help="Scale multiplier for distance transform reveal radius. Default: 1.1"
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=2.0,
        help="Extra pixel padding around stroke reveal radius. Default: 2.0"
    )
    parser.add_argument(
        "--max-stroke-width",
        type=float,
        default=25.0,
        help="Maximum stroke half-width in pixels before classifying as solid fill. Default: 25.0"
    )
    parser.add_argument(
        "--hold-end",
        type=float,
        default=1.0,
        help="Duration in seconds to hold the final drawing at the end of the video. Default: 1.0"
    )
    parser.add_argument(
        "--hide-hand-on-hold",
        action="store_true",
        default=True,
        help="Smoothly fade out/hide the hand during the hold-end period."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Determine input source
    input_image_path = args.input

    char_cells = None
    if input_image_path is None:
        if args.text is not None or args.text_file is not None:
            if args.text_file:
                with open(args.text_file, "r", encoding="utf-8") as f:
                    text_lines = [line.rstrip("\r\n") for line in f if line.strip()]
            else:
                text_lines = [line.strip() for line in args.text.split("\\n") if line.strip()]

            text_renderer = TextFormulaRenderer(width=1920, height=1080, font_size=args.font_size, bg_color=None)
            generated_dir = os.path.join(os.path.dirname(__file__), "assets")
            os.makedirs(generated_dir, exist_ok=True)
            input_image_path = os.path.join(generated_dir, "rendered_text.png")
            input_image_path, char_cells = text_renderer.render_to_file(text_lines, input_image_path)
            print(f"[*] Generated text/formula card at: {input_image_path} ({len(char_cells)} character cells)")
        else:
            print("Error: Must provide either --input <path> or --text '<content>' / --text-file <path>.", file=sys.stderr)
            sys.exit(1)

    if not os.path.exists(input_image_path):
        print(f"Error: Input file '{input_image_path}' not found.", file=sys.stderr)
        sys.exit(1)

    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    start_time = time.time()
    print("=" * 65)
    print("  Handwritten Animation Generator (OpenCV & FFmpeg)")
    print("=" * 65)
    print(f"[*] Input source:       {input_image_path}")
    print(f"[*] Output destination: {args.output}")
    print(f"[*] Duration:           {args.duration:.1f}s (hold: {args.hold_end:.1f}s) @ {args.fps} FPS")
    print(f"[*] Background:         {args.bg_color}")
    print(f"[*] Stroke ordering:    {args.order}")
    print(f"[*] Max stroke width:   {args.max_stroke_width}px (fill separation threshold)")

    # Step 1: Preprocessing & Skeletonization
    print("\n[1/3] Preprocessing image and extracting centerline skeleton...")
    t0 = time.time()
    tracer = ImageTracer(max_stroke_width=args.max_stroke_width)
    processed = tracer.process(input_image_path)
    t1 = time.time()
    has_fills = (processed["fill_mask"] is not None) and (processed["fill_mask"].sum() > 0)
    print(f"      - Image dimensions: {processed['width']}x{processed['height']}")
    print(f"      - Mask extracted & distance transform computed ({t1 - t0:.2f}s)")
    if has_fills:
        fill_pixel_count = int((processed["fill_mask"] > 0).sum())
        print(f"      - Solid fill areas detected: {fill_pixel_count:,} pixels (revealed in fill phase)")
    else:
        print("      - Pure line-art/text detected (no large solid fill regions)")

    # Step 2: Line-Clustered Natural Stroke Ordering with Physics
    print("\n[2/3] Solving line clusters and left-to-right stroke trajectory...")
    solver = PathSolver(
        order=args.order,
        radius_scale=args.radius_scale,
        padding=args.padding,
    )
    trajectory = solver.solve(processed["skeleton"], processed["dist_transform"], char_cells=char_cells)
    t2 = time.time()
    print(f"      - Trajectory planned: {len(trajectory):,} stroke & travel coordinates ({t2 - t1:.2f}s)")

    if not trajectory:
        print("Error: No drawable ink strokes found in image.", file=sys.stderr)
        sys.exit(1)

    # Hand overlay setup
    hand_overlay = None
    if args.hand_overlay:
        if not os.path.exists(args.hand_overlay):
            print(f"Warning: Hand overlay image '{args.hand_overlay}' not found. Rendering without overlay.")
        else:
            print(f"[*] Initializing pen/hand overlay: {args.hand_overlay}")
            print(f"    - Tip offset: ({args.hand_offset_x}, {args.hand_offset_y})")
            print(f"    - Flight EMA Smoothing: {args.smoothing}")
            hand_overlay = HandOverlay(
                image_path=args.hand_overlay,
                tip_offset_x=args.hand_offset_x,
                tip_offset_y=args.hand_offset_y,
                smoothing=args.smoothing,
            )

    # Step 3: Rendering & FFmpeg Encoding
    print("\n[3/3] Rendering frames and streaming to FFmpeg...")

    def progress_callback(current_frame, total_frames):
        pct = (current_frame / total_frames) * 100.0
        sys.stdout.write(f"\r      Rendering frame {current_frame}/{total_frames} ({pct:5.1f}%)")
        sys.stdout.flush()

    renderer = AnimationRenderer(
        bgr_image=processed["bgr"],
        alpha_channel=processed["alpha"],
        trajectory=trajectory,
        output_path=args.output,
        full_mask=processed["mask"],
        fill_mask=processed["fill_mask"],
        duration=args.duration,
        fps=args.fps,
        bg_color=args.bg_color,
        hand_overlay=hand_overlay,
        hold_end=args.hold_end,
        hide_hand_on_hold=args.hide_hand_on_hold,
    )

    t3 = time.time()
    renderer.render(progress_callback=progress_callback)
    t4 = time.time()
    print(f"\n      - Video encoded successfully in {t4 - t3:.2f}s")

    out_size_mb = os.path.getsize(args.output) / (1024 * 1024)
    total_time = t4 - start_time
    print("-" * 65)
    print(f"[+] Output saved: {args.output} ({out_size_mb:.2f} MB)")
    print(f"[+] Total processing time: {total_time:.2f}s")
    print("=" * 65)


if __name__ == "__main__":
    main()
