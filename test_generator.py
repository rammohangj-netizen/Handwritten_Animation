"""
test_generator.py - Generates synthetic test assets (handwritten diagram + pen cursor
+ rich infographic with solid fills) and performs automated end-to-end verification.
"""

import os
import sys
import subprocess
from typing import Tuple
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def create_test_diagram(output_path: str, width: int = 1600, height: int = 900) -> str:
    """Creates a high-resolution test diagram containing geometric shapes and calligraphy."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    ink_color = (70, 30, 20)
    accent_ink = (40, 110, 200)

    origin_x, origin_y = 200, 480
    axis_len_x, axis_len_y = 480, 320

    cv2.arrowedLine(img, (origin_x - 30, origin_y), (origin_x + axis_len_x, origin_y), ink_color, 4, tipLength=0.04)
    cv2.arrowedLine(img, (origin_x, origin_y + 40), (origin_x, origin_y - axis_len_y), ink_color, 4, tipLength=0.05)

    for tick_x in range(origin_x + 80, origin_x + axis_len_x - 40, 80):
        cv2.line(img, (tick_x, origin_y - 6), (tick_x, origin_y + 6), ink_color, 2)
    for tick_y in range(origin_y - 70, origin_y - axis_len_y + 40, -70):
        cv2.line(img, (origin_x - 6, tick_y), (origin_x + 6, tick_y), ink_color, 2)

    xs = np.linspace(0, 420, 250)
    ys = -np.sin(xs * 0.025) * 110
    pts = np.vstack([origin_x + xs, origin_y + ys]).T.astype(np.int32)
    for i in range(len(pts) - 1):
        cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), accent_ink, 4, cv2.LINE_AA)

    tri_pts = np.array([[800, 220], [700, 420], [920, 420]], np.int32)
    cv2.polylines(img, [tri_pts], isClosed=True, color=ink_color, thickness=5, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (700, 420), (50, 50), 0, -60, 0, accent_ink, 3, cv2.LINE_AA)

    circle_center = (1180, 320)
    radius = 110
    cv2.circle(img, circle_center, radius, ink_color, 5, lineType=cv2.LINE_AA)
    cv2.circle(img, circle_center, 6, ink_color, -1)
    cv2.line(img, circle_center, (circle_center[0] + radius, circle_center[1]), accent_ink, 3, lineType=cv2.LINE_AA)

    cv2.line(
        img,
        (circle_center[0] - radius - 50, circle_center[1] - radius),
        (circle_center[0] + radius + 50, circle_center[1] - radius),
        ink_color,
        4,
        lineType=cv2.LINE_AA,
    )

    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_large, font_med = None, None
    for font_name in ["Gabriola.ttf", "segoesc.ttf", "comic.ttf", "arial.ttf"]:
        try:
            font_large = ImageFont.truetype(font_name, 64)
            font_med = ImageFont.truetype(font_name, 44)
            break
        except Exception:
            continue

    if font_large is None:
        font_large = ImageFont.load_default()
        font_med = ImageFont.load_default()

    draw.text((150, 80), "Handwritten Draw-on Animation Engine", fill=(20, 30, 70), font=font_large)
    draw.text((150, 570), "f(x) = sin(omega * t) + C", fill=(200, 110, 40), font=font_med)
    draw.text((720, 450), "Delta ABC ~ Delta A'B'C'", fill=(20, 30, 70), font=font_med)
    draw.text((1060, 450), "x^2 + y^2 = r^2", fill=(20, 30, 70), font=font_med)

    pil_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    flourish_t = np.linspace(0, 4 * np.pi, 200)
    fx = 1100 + flourish_t * 30 + 15 * np.sin(flourish_t * 3)
    fy = 740 + 35 * np.cos(flourish_t) - 10 * np.sin(flourish_t * 2)
    flourish_pts = np.vstack([fx, fy]).T.astype(np.int32)
    for i in range(len(flourish_pts) - 1):
        th = int(2 + 4 * np.abs(np.sin(i / 15.0)))
        cv2.line(pil_cv, tuple(flourish_pts[i]), tuple(flourish_pts[i + 1]), ink_color, th, cv2.LINE_AA)

    cv2.imwrite(output_path, pil_cv)
    print(f"[+] Created test diagram: {output_path} ({width}x{height})")
    return output_path


def create_test_infographic(output_path: str, width: int = 1600, height: int = 900) -> str:
    """
    Creates a rich infographic test card containing both thin line-art / text
    and large solid colored shapes (to test stroke vs. solid fill separation).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    # 1. Solid Colored Shapes (half-width > 25px)
    # Card 1: Solid Sapphire Blue Rounded Box (Encoder)
    card1_color = (190, 80, 20)  # BGR: deep royal blue
    cv2.rectangle(img, (160, 280), (460, 460), card1_color, -1)
    # Add dark outline
    cv2.rectangle(img, (160, 280), (460, 460), (120, 40, 10), 4)

    # Card 2: Solid Emerald Green Rounded Box (Latent Space)
    card2_color = (70, 160, 40)  # BGR: forest green
    cv2.rectangle(img, (620, 280), (940, 460), card2_color, -1)
    cv2.rectangle(img, (620, 280), (940, 460), (35, 90, 20), 4)

    # Card 3: Solid Amber/Gold Circle (Decoder)
    card3_color = (30, 150, 230)  # BGR: warm gold
    circle_center = (1240, 370)
    circle_radius = 90
    cv2.circle(img, circle_center, circle_radius, card3_color, -1, lineType=cv2.LINE_AA)
    cv2.circle(img, circle_center, circle_radius, (15, 90, 150), 4, lineType=cv2.LINE_AA)

    # Card 4: Solid Coral Badge at the bottom
    badge_color = (60, 70, 220)  # BGR: coral red
    cv2.rectangle(img, (540, 680), (1060, 780), badge_color, -1)
    cv2.rectangle(img, (540, 680), (1060, 780), (30, 35, 140), 4)

    # 2. Thin Linework & Connecting Flow Arrows
    ink_color = (40, 40, 40)
    # Connecting arrows between cards
    cv2.arrowedLine(img, (470, 370), (610, 370), ink_color, 4, tipLength=0.1)
    cv2.arrowedLine(img, (950, 370), (1140, 370), ink_color, 4, tipLength=0.1)

    # Downward branching arrows to bottom badge
    cv2.line(img, (310, 470), (310, 600), ink_color, 3)
    cv2.line(img, (310, 600), (800, 600), ink_color, 3)
    cv2.arrowedLine(img, (800, 600), (800, 670), ink_color, 4, tipLength=0.12)

    cv2.line(img, (1240, 470), (1240, 600), ink_color, 3)
    cv2.line(img, (1240, 600), (800, 600), ink_color, 3)

    # Dashed/dotted line frame
    for x in range(100, 1500, 30):
        cv2.line(img, (x, 190), (x + 15, 190), (140, 140, 140), 2)
        cv2.line(img, (x, 830), (x + 15, 830), (140, 140, 140), 2)

    # 3. Typography & Mathematical Formulations
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_title, font_card, font_sub = None, None, None
    for font_name in ["segoeui.ttf", "arial.ttf", "calibri.ttf"]:
        try:
            font_title = ImageFont.truetype(font_name, 52)
            font_card = ImageFont.truetype(font_name, 36)
            font_sub = ImageFont.truetype(font_name, 28)
            break
        except Exception:
            continue

    if font_title is None:
        font_title = ImageFont.load_default()
        font_card = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text((120, 80), "Neural Architecture & Data Pipeline", fill=(30, 40, 80), font=font_title)
    draw.text((120, 145), "End-to-End Latent Representation Mapping", fill=(100, 110, 130), font=font_sub)

    # Card labels (white text over solid fills)
    draw.text((220, 345), "Encoder", fill=(255, 255, 255), font=font_card)
    draw.text((690, 345), "Latent Space", fill=(255, 255, 255), font=font_card)
    draw.text((1180, 345), "Decoder", fill=(255, 255, 255), font=font_card)
    draw.text((640, 710), "Loss: Recon + KL Divergence", fill=(255, 255, 255), font=font_card)

    # Mathematical formulas and notes
    draw.text((200, 500), "z = mu + sigma * epsilon", fill=(30, 30, 40), font=font_sub)
    draw.text((660, 500), "D_KL(q(z|x) || p(z))", fill=(30, 30, 40), font=font_sub)
    draw.text((1130, 500), "x_hat = D(z)", fill=(30, 30, 40), font=font_sub)

    out_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, out_cv)
    print(f"[+] Created infographic test card: {output_path} ({width}x{height})")
    return output_path


def create_pen_overlay(output_path: str, size: int = 140) -> Tuple[str, int, int]:
    """Creates a stylish 3D-styled digital pen / fountain pen icon with alpha transparency."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pen = np.zeros((size, size, 4), dtype=np.uint8)

    tip_x, tip_y = 12, 12

    shadow_offset = 6
    pts_shadow = np.array([
        [tip_x + shadow_offset, tip_y + shadow_offset],
        [tip_x + 35 + shadow_offset, tip_y + 10 + shadow_offset],
        [tip_x + 115 + shadow_offset, tip_y + 90 + shadow_offset],
        [tip_x + 90 + shadow_offset, tip_y + 115 + shadow_offset],
        [tip_x + 10 + shadow_offset, tip_y + 35 + shadow_offset],
    ], np.int32)
    cv2.fillConvexPoly(pen, pts_shadow, (40, 40, 40, 70), cv2.LINE_AA)

    pts_nib = np.array([
        [tip_x, tip_y],
        [tip_x + 28, tip_y + 8],
        [tip_x + 36, tip_y + 24],
        [tip_x + 24, tip_y + 36],
        [tip_x + 8, tip_y + 28],
    ], np.int32)
    cv2.fillConvexPoly(pen, pts_nib, (40, 190, 240, 255), cv2.LINE_AA)

    cv2.line(pen, (tip_x, tip_y), (tip_x + 22, tip_y + 22), (20, 20, 20, 255), 2, cv2.LINE_AA)
    cv2.circle(pen, (tip_x + 22, tip_y + 22), 3, (20, 20, 20, 255), -1)

    pts_grip = np.array([
        [tip_x + 28, tip_y + 8],
        [tip_x + 48, tip_y + 28],
        [tip_x + 28, tip_y + 48],
        [tip_x + 8, tip_y + 28],
    ], np.int32)
    cv2.fillConvexPoly(pen, pts_grip, (60, 60, 65, 255), cv2.LINE_AA)

    pts_barrel = np.array([
        [tip_x + 48, tip_y + 28],
        [tip_x + 115, tip_y + 95],
        [tip_x + 95, tip_y + 115],
        [tip_x + 28, tip_y + 48],
    ], np.int32)
    cv2.fillConvexPoly(pen, pts_barrel, (120, 50, 30, 255), cv2.LINE_AA)

    cv2.line(pen, (tip_x + 45, tip_y + 35), (tip_x + 105, tip_y + 95), (200, 150, 130, 230), 3, cv2.LINE_AA)
    cv2.polylines(pen, [pts_nib], isClosed=True, color=(30, 120, 160, 255), thickness=1, lineType=cv2.LINE_AA)

    cv2.imwrite(output_path, pen)
    print(f"[+] Created pen overlay: {output_path} (Tip at: {tip_x}, {tip_y})")
    return output_path, tip_x, tip_y


def run_verification(target: str = "all"):
    """Runs end-to-end verification for v1 diagram and/or v2 infographic."""
    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    os.makedirs(assets_dir, exist_ok=True)
    pen_path = os.path.join(assets_dir, "pen_overlay.png")
    _, tip_x, tip_y = create_pen_overlay(pen_path)
    python_exe = sys.executable

    if target in ("all", "v2"):
        print("\n" + "=" * 65)
        print("  Running v2 Verification (Infographic with Solid Fills)")
        print("=" * 65)
        infographic_path = os.path.join(assets_dir, "test_infographic.png")
        create_test_infographic(infographic_path)
        output_v2 = os.path.join(os.path.dirname(__file__), "sample_v2.mp4")

        cmd_v2 = [
            python_exe,
            os.path.join(os.path.dirname(__file__), "main.py"),
            "--input", infographic_path,
            "--output", output_v2,
            "--duration", "6.0",
            "--fps", "30",
            "--bg-color", "#ffffff",
            "--hand-overlay", pen_path,
            "--hand-offset-x", str(tip_x),
            "--hand-offset-y", str(tip_y),
            "--smoothing", "0.3",
            "--max-stroke-width", "25.0",
            "--hold-end", "1.0",
        ]

        print(f"[*] Executing v2 animation pipeline...")
        res_v2 = subprocess.run(cmd_v2, capture_output=True, text=True)
        print(res_v2.stdout)
        if res_v2.returncode != 0:
            print("[!] v2 Execution failed with stderr:", file=sys.stderr)
            print(res_v2.stderr, file=sys.stderr)
            sys.exit(res_v2.returncode)

        _verify_video(output_v2, "v2 Infographic Video")

    if target in ("all", "v1"):
        print("\n" + "=" * 65)
        print("  Running v1 Verification (Calligraphy & Diagram)")
        print("=" * 65)
        diagram_path = os.path.join(assets_dir, "test_diagram.png")
        create_test_diagram(diagram_path)
        output_v1 = os.path.join(os.path.dirname(__file__), "sample_output.mp4")

        cmd_v1 = [
            python_exe,
            os.path.join(os.path.dirname(__file__), "main.py"),
            "--input", diagram_path,
            "--output", output_v1,
            "--duration", "5.0",
            "--fps", "30",
            "--bg-color", "#ffffff",
            "--hand-overlay", pen_path,
            "--hand-offset-x", str(tip_x),
            "--hand-offset-y", str(tip_y),
            "--smoothing", "0.3",
            "--hold-end", "1.0",
        ]

        print(f"[*] Executing v1 animation pipeline...")
        res_v1 = subprocess.run(cmd_v1, capture_output=True, text=True)
        print(res_v1.stdout)
        if res_v1.returncode != 0:
            print("[!] v1 Execution failed with stderr:", file=sys.stderr)
            print(res_v1.stderr, file=sys.stderr)
            sys.exit(res_v1.returncode)

        _verify_video(output_v1, "v1 Diagram Video")


def _verify_video(video_path: str, label: str):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video '{video_path}' was not created!")

    file_size_bytes = os.path.getsize(video_path)
    if file_size_bytes < 50 * 1024:
        raise ValueError(f"Video file '{video_path}' is suspiciously small ({file_size_bytes} bytes).")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open '{video_path}' using OpenCV VideoCapture!")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print("\n" + "=" * 65)
    print(f"  VERIFICATION SUCCESSFUL: {label}")
    print("=" * 65)
    print(f"[*] Verified Video:     {video_path}")
    print(f"[*] Resolution:         {video_w}x{video_h}")
    print(f"[*] Total Frames:       {frame_count} frames")
    print(f"[*] Frame Rate:         {video_fps:.1f} FPS")
    print(f"[*] Effective Duration: {frame_count / video_fps:.2f}s")
    print(f"[*] File Size:          {file_size_bytes / (1024 * 1024):.2f} MB")
    print("=" * 65)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "v2"
    run_verification(target)
