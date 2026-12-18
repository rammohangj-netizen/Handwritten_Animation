# Handwritten Draw-On Animation Generator

A modular Python CLI tool that converts static images (sketches, diagrams, architectural drawings, or text calligraphy) into natural "handwritten draw-on" animations using **OpenCV**, **Scikit-Image Skeleton Tracing**, and **FFmpeg**.

---

## Features

- **Curvature-Based Velocity & Pen-Up Physics (`path_solver.py` & `renderer.py`)**:
  - Modulates drawing speed by local curvature: slows the pen down by 40% on sharp turns/corners and accelerates it by 30% on straight paths while accurately maintaining the target duration.
  - Automatically detects pen-up jumps (> 25px); for large jumps (> 80px), inserts 3 to 5 aerial flight frames where no ink is drawn, the hand overlay scales up by 4% (simulating lifting off the page into 3D space), and EMA smoothing naturally guides the pen across the gap.

- **Stroke vs. Solid Fill Separation (`tracer.py` & `renderer.py`)**:
  - Automatically identifies solid shapes and filled cards (`distanceTransform > max_stroke_width`, default 25px).
  - Traces the linework and contours first with the virtual pen (85% of duration), then smoothly reveals the interior fill via an elegant diagonal brush sweep (final 15% of drawing phase).

- **100% Pixel-Perfect Completion Guarantee (`renderer.py`)**:
  - Over the final 5 frames of the drawing phase, any unrevealed serifs, acute corners, or anti-aliased edge fringes are seamlessly blended into the mask, guaranteeing 100% fidelity to the original image during the hold phase.

---

## Download & Install (Windows — No Python Required)

Download the latest packaged build directly from the **GitHub Releases** page:

1. **Windows Installer (Recommended)**: Download `HandwrittenAnimationStudio-Setup-v*.exe` and run the setup wizard. It creates a Start Menu shortcut (and optional Desktop shortcut) and includes a standard Windows Uninstaller.
2. **Portable ZIP**: Download `HandwrittenAnimationStudio-v*-Windows-Portable.zip`, extract it anywhere, and double-click `HandwrittenAnimationStudio.exe`.

> Everything is bundled (Python runtime, OpenCV, scikit-image, and FFmpeg). Rendered videos are saved to `%LOCALAPPDATA%\HandwrittenAnimationStudio\outputs`.

### Publishing New Releases on GitHub (Automated)
This repository includes a GitHub Actions workflow (`.github/workflows/release.yml`) that automatically builds both the **Windows Setup Installer (`.exe`)** and the **Portable `.zip`** and attaches them to a GitHub Release whenever you push a version tag:
```bash
git tag v2.1.0
git push origin v2.1.0
```
You can also trigger it manually from **GitHub → Actions → Build and Release Windows Installer → Run workflow**.

To link from your website so visitors always get the newest installer, point your download button to:
```
https://github.com/<YOUR_USERNAME>/<YOUR_REPO>/releases/latest
```

---

## Developer Setup (Run from Source)

### Prerequisites
- Python 3.10+
- FFmpeg is **bundled automatically** via `imageio-ffmpeg` in `requirements.txt` (or you can override it with `FFMPEG_BINARY` / system `PATH`).

### Setup
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Quick Launch: Interactive Web Studio

You can launch the visual, browser-based **Handwritten Animation Studio** in two ways:

### Option A: Double-Click (Windows)
Double-click `run.bat` in File Explorer.

### Option B: Terminal Command
```bash
# Windows:
.\.venv\Scripts\python.exe app.py
# Linux/macOS:
python app.py
```
This automatically opens your default browser at **`http://127.0.0.1:8500`** with:
- **Text & Formula Animation Studio**: Live input with preset examples (Calculus, Physics, Math, Quotes), duration, FPS, background selection (Paper White, Warm Parchment, Dark Blackboard, Transparent WebM/GIF, and Transparent MOV ProRes 4444), and **Output Format** selector (`Video` or `Animated GIF (.gif)`).
- **Text Styling**: Select Arial, Segoe Print, Segoe Print Bold, Segoe Script, Times New Roman, or Cambria Math.
- **Per-Character Styling**: Configure font size, synchronized base font color, cycling color palettes, and optional JSON overrides for per-character font, size, and color.
- **Image / Diagram Studio**: Click or drag-and-drop PNG/JPG sketch/diagram upload with center X/Y placement and scale controls.
- **Real-Time Rendering Progress & Preview**: Live frame-by-frame progress bar, looping video player with Dark/Light/Green transparency backdrop switcher, and 1-click download.

---

## CLI Usage

### Basic Example
```bash
python main.py --input diagram.png --output animation.mp4 --duration 6.0
```

### Text & Math Formula Animation
Directly animate multiline text and formatted formulas without needing external graphic tools:
```bash
python main.py \
  --text "Compound Interest & Growth Formula\nA = P(1 + r/n)^(nt)\nΔABC ∼ ΔA'B'C'   |   x² + y² = r²\nf(x) = sin(ωt) + C" \
  --output math_animation.mp4 \
  --duration 8.0 \
  --fps 60 \
  --hand-overlay assets/pen_overlay.png \
  --hand-offset-x 12 \
  --hand-offset-y 12
```

Or load from a text file:
```bash
python main.py \
  --text-file formulas.txt \
  --output formula_output.mp4 \
  --duration 8.0 \
  --fps 60
```

---

## Math Notation Auto-Translation
The built-in `text_renderer.py` automatically converts common ASCII and LaTeX math notation:
- **Superscripts**: `x^2` -> `x²`, `y^(nt)` -> `yⁿᵗ`, `z^+` -> `z⁺`
- **Greek Letters**: `Delta` / `\Delta` -> `Δ`, `omega` / `\omega` -> `ω`, `alpha` -> `α`, `beta` -> `β`, `pi` -> `π`
- **Operators**: `~` -> `∼`, `*` -> `·`, `sqrt` -> `√`, `<=` -> `≤`, `>=` -> `≥`, `!=` -> `≠`, `approx` -> `≈`

### Transparent WebM Overlay (for video editors like Premiere, DaVinci, OBS)
```bash
python main.py \
  --input calligraphy.png \
  --output overlay.webm \
  --duration 4.0 \
  --bg-color transparent
```

---

## Command Line Arguments

| Argument | Type | Default | Description |
|---|---|---|---|
| `--input`, `-i` | string | *Required* | Path to input image (PNG / JPG). |
| `--output`, `-o` | string | `output.mp4` | Path to output animation (`.mp4`, `.webm`, `.mov`, or `.gif`). |
| `--duration`, `-d` | float | `5.0` | Target animation duration in seconds. |
| `--fps` | int | `30` | Output video framerate. |
| `--bg-color` | string | `#ffffff` | Background color (`#ffffff`, hex code, or `transparent`). |
| `--hand-overlay` | string | `None` | Path to pen or hand overlay PNG (with alpha). |
| `--hand-offset-x` | int | `0` | X-coordinate of pen tip in overlay image. |
| `--hand-offset-y` | int | `0` | Y-coordinate of pen tip in overlay image. |
| `--smoothing` | float | `0.3` | EMA smoothing factor (0.01 = heavy smoothing, 1.0 = raw coordinates). |
| `--order` | string | `natural` | Component sequence (`natural`, `top-to-bottom`, `left-to-right`). |
| `--radius-scale` | float | `1.1` | Multiplier for distance transform reveal radius. |
| `--padding` | float | `2.0` | Extra pixel padding around stroke reveal radius. |
| `--hold-end` | float | `1.0` | Duration (seconds) to hold finished drawing at the end. |
| `--hide-hand-on-hold`| flag | `True` | Smoothly fade out hand overlay during the hold-end period. |

---

## Architecture Overview

```
.
├── app.py              # Interactive local Web Studio (ThreadingHTTPServer + UI)
├── main.py             # CLI entrypoint with argparse and status reporting
├── text_renderer.py    # Text & math formula layout engine with fontTools cmap fallback
├── tracer.py           # Preprocessing, ink mask segmentation, distanceTransform & skeletonize
├── path_solver.py      # Skeleton graph DFS traversal, momentum vectoring & jump optimization
├── renderer.py         # Dynamic mask reveal, EMA hand tracking & FFmpeg streaming (MP4/WebM/MOV/GIF)
├── test_generator.py   # End-to-end infographic & diagram verification script
├── test_text_formula.py# Text/math formula layout & monotonic stroke-order verification script
├── run.bat             # One-click Windows launcher for Web Studio
├── requirements.txt    # opencv-python, scikit-image, numpy, pillow, fonttools, imageio-ffmpeg
└── assets/
    ├── pen_overlay.png       # 3D stylus/pen overlay with alpha transparency
    └── pen_overlay_clean.png # Cleaned stylus/pen overlay with alpha transparency
```
