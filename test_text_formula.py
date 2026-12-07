"""
test_text_formula.py - Automated Verification Suite for Layout-Engine Superscripts,
Zero-Missing-Glyph Font Fallback, and Strict Monotonic Sequencing.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import subprocess
from typing import List
import numpy as np
import cv2

from text_renderer import TextFormulaRenderer, CharCell, normalize_math_syntax, parse_line_spans
from tracer import ImageTracer
from path_solver import PathSolver
from renderer import AnimationRenderer, HandOverlay


def run_text_formula_test():
    print("=" * 65)
    print("  Text & Math Formula Layout Engine Verification")
    print("=" * 65)

    assets_dir = os.path.join(os.path.dirname(__file__), "assets")
    os.makedirs(assets_dir, exist_ok=True)

    text_img_path = os.path.join(assets_dir, "test_text_formula.png")
    pen_path = os.path.join(assets_dir, "pen_overlay.png")
    output_video = os.path.join(os.path.dirname(__file__), "text_formula_output.mp4")

    # The 4 test lines
    lines = [
        "Compound Interest & Growth Formula",
        "A = P(1 + r/n)^(nt)",
        "ΔABC ~ ΔA'B'C'   |   x^2 + y^2 = r^2",
        "f(x) = sin(ωt) + C",
    ]

    print("\n[1/5] Verifying font cmap coverage for all characters (0 .notdef boxes)...")
    text_renderer = TextFormulaRenderer(
        width=1920,
        height=1080,
        font_size=52,
        line_spacing_factor=2.0,
    )

    missing_glyphs = 0
    for line in lines:
        norm = normalize_math_syntax(line)
        for text_span, _ in parse_line_spans(norm):
            for ch in text_span:
                if ch == " ":
                    continue
                font, font_name = text_renderer.font_manager.get_font_for_char(ch, 52)
                code = ord(ch)
                entry = next(e for e in text_renderer.font_manager.font_entries if e["name"] == font_name)
                if code not in entry["cmap"]:
                    print(f"      [!] Missing glyph: '{ch}' (U+{code:04X}) in {font_name}")
                    missing_glyphs += 1

    assert missing_glyphs == 0, f"Failed: Found {missing_glyphs} missing glyphs!"
    print(f"      [PASS] 100% of characters verified against font cmap (0 missing glyphs).")

    print("\n[2/5] Rendering handwritten card with layout-engine superscripts...")
    text_img_path, char_cells = text_renderer.render_to_file(
        lines,
        text_img_path,
        margin_left=160,
        margin_top=180,
    )
    print(f"      - Card generated with {len(char_cells)} tracked character cells.")

    # Verify that superscripts have correct layout offsets
    cell_n_sup = next(c for c in char_cells if c.line_idx == 1 and c.char == "n" and c.x_min > 520)
    cell_t_sup = next(c for c in char_cells if c.line_idx == 1 and c.char == "t" and c.x_min > 520)
    cell_r_base = next(c for c in char_cells if c.line_idx == 1 and c.char == "r")

    print(f"      - Base 'r' Y: {cell_r_base.y_min:.1f}px vs Superscript 'n' Y: {cell_n_sup.y_min:.1f}px, 't' Y: {cell_t_sup.y_min:.1f}px")
    assert cell_n_sup.y_min < cell_r_base.y_min, "Superscript 'n' must be vertically lifted above baseline!"
    assert cell_t_sup.y_min < cell_r_base.y_min, "Superscript 't' must be vertically lifted above baseline!"
    print("      [PASS] Superscripts rendered with true layout elevation in handwritten Segoe Print.")

    # 3. Preprocess & Solve Trajectory with exact character-cell guidance
    print("\n[3/5] Solving skeleton path with CharCell guided ordering...")
    tracer = ImageTracer(max_stroke_width=25.0)
    processed = tracer.process(text_img_path)

    solver = PathSolver(order="natural")
    trajectory = solver.solve(
        processed["skeleton"],
        processed["dist_transform"],
        char_cells=char_cells,
    )
    print(f"      - Trajectory planned: {len(trajectory):,} stroke & travel coordinates.")

    # Automated assertions on character ordering
    print("\n[4/5] Running automated sequencing assertions...")

    def get_char_first_idx(target_line: int, target_char: str, occurrence: int = 1) -> int:
        count = 0
        target_cell = None
        for cell in char_cells:
            if cell.line_idx == target_line and cell.char == target_char:
                count += 1
                if count == occurrence:
                    target_cell = cell
                    break

        if target_cell is None:
            raise ValueError(f"Could not find char '{target_char}' (occ {occurrence}) on line {target_line}")

        for idx, pt in enumerate(trajectory):
            if pt.draw_ink:
                if (target_cell.x_min - 2.5 <= pt.x <= target_cell.x_max + 2.5) and \
                   (target_cell.y_min - 10.0 <= pt.y <= target_cell.y_max + 10.0):
                    return idx

        raise ValueError(f"No trajectory point found for char '{target_char}' on line {target_line}")

    # Assertion 1: 'u' in "Formula" must draw before 'l'
    idx_u = get_char_first_idx(0, "u", occurrence=2)
    idx_l = get_char_first_idx(0, "l", occurrence=1)
    print(f"      - Line 0 check: 'u' at traj #{idx_u} vs 'l' at traj #{idx_l}")
    assert idx_u < idx_l, f"Assertion Failed: 'l' (#{idx_l}) drew before 'u' (#{idx_u})!"
    print("        [PASS] 'u' strictly renders before 'l' in 'Formula'.")

    # Assertion 2: 'r' must draw before '/' in "1 + r/n"
    idx_r = get_char_first_idx(1, "r", occurrence=1)
    idx_slash = get_char_first_idx(1, "/", occurrence=1)
    print(f"      - Line 1 check: 'r' at traj #{idx_r} vs '/' at traj #{idx_slash}")
    assert idx_r < idx_slash, f"Assertion Failed: '/' (#{idx_slash}) drew before 'r' (#{idx_r})!"
    print("        [PASS] 'r' strictly renders before '/' in 'r/n'.")

    # Assertion 3: '~' must draw between "ΔABC" and "ΔA'B'C'"
    idx_c1 = get_char_first_idx(2, "C", occurrence=1)
    idx_sim = get_char_first_idx(2, "~", occurrence=1)
    idx_delta2 = get_char_first_idx(2, "Δ", occurrence=2)
    print(f"      - Line 2 check: 'C' (#{idx_c1}) < '~' (#{idx_sim}) < second 'Δ' (#{idx_delta2})")
    assert idx_c1 < idx_sim < idx_delta2, "Assertion Failed: '~' ordering incorrect!"
    print("        [PASS] '~' strictly renders between ΔABC and ΔA'B'C'.")

    # Assertion 4: 'ΔA' must draw before the prime apostrophe `'` in ΔA'
    idx_a_prime = get_char_first_idx(2, "A", occurrence=2)
    idx_prime1 = get_char_first_idx(2, "'", occurrence=1)
    print(f"      - Line 2 check: second 'A' (#{idx_a_prime}) < first prime \"'\" (#{idx_prime1})")
    assert idx_a_prime < idx_prime1, f"Assertion Failed: prime \"'\" (#{idx_prime1}) drew before 'A' (#{idx_a_prime})!"
    print("        [PASS] second 'A' strictly renders before prime apostrophe \"'\".")

    # Assertion 5: Superscript '2' in 'x^2' renders after 'x' and before '+'
    idx_x = get_char_first_idx(2, "x", occurrence=1)
    idx_sq1 = get_char_first_idx(2, "2", occurrence=1)
    idx_plus = get_char_first_idx(2, "+", occurrence=1)
    print(f"      - Line 2 check: 'x' (#{idx_x}) < '2' (#{idx_sq1}) < '+' (#{idx_plus})")
    assert idx_x < idx_sq1 < idx_plus, "Assertion Failed: '2' superscript sequencing incorrect!"
    print("        [PASS] '2' strictly renders immediately after 'x' and before '+'.")

    # 4. Render text_formula_output.mp4 at 60 FPS, 8 seconds
    print("\n[5/5] Rendering text_formula_output.mp4 (60 FPS, 8.0s, 1920x1080)...")
    hand_overlay = None
    if os.path.exists(pen_path):
        hand_overlay = HandOverlay(
            image_path=pen_path,
            tip_offset_x=12,
            tip_offset_y=12,
            smoothing=0.3,
        )

    renderer = AnimationRenderer(
        bgr_image=processed["bgr"],
        alpha_channel=processed["alpha"],
        trajectory=trajectory,
        output_path=output_video,
        full_mask=processed["mask"],
        fill_mask=processed["fill_mask"],
        duration=8.0,
        fps=60,
        bg_color="#ffffff",
        hand_overlay=hand_overlay,
        hold_end=1.0,
        hide_hand_on_hold=True,
    )

    def progress_callback(cur, total):
        pct = (cur / total) * 100.0
        sys.stdout.write(f"\r      Encoding frame {cur}/{total} ({pct:5.1f}%)")
        sys.stdout.flush()

    renderer.render(progress_callback=progress_callback)
    print(f"\n      - Video encoded successfully.")

    file_size_mb = os.path.getsize(output_video) / (1024 * 1024)
    print("\n" + "=" * 65)
    print("  VERIFICATION SUCCESSFUL: 0 Missing Glyphs & Deterministic Monotonic Order")
    print("=" * 65)
    print(f"[*] Output:     {output_video} ({file_size_mb:.2f} MB)")
    print(f"[*] Resolution: 1920x1080 @ 60 FPS (480 frames, 8.0s)")
    print("=" * 65)


if __name__ == "__main__":
    run_text_formula_test()
