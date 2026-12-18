"""
app.py - Interactive Web Studio for Handwritten Draw-on Animations.
Runs a local web server (standard library, zero extra dependencies) and opens
the studio UI in your default browser.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import json
import time
import uuid
import threading
import webbrowser
import shutil
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import urllib.parse
import cv2
import numpy as np

from tracer import ImageTracer
from path_solver import PathSolver
from renderer import AnimationRenderer, HandOverlay, parse_hex_color
from text_renderer import TextFormulaRenderer

import tempfile

PORT = 8500
HOST = "127.0.0.1"
IS_FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BUNDLE_DIR, "assets")


def _resolve_writable_dirs():
    if not IS_FROZEN:
        base = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base, "outputs"), os.path.join(base, "assets")

    candidates = []
    if os.environ.get("HANDWRITTEN_OUTPUT_DIR"):
        candidates.append(os.environ["HANDWRITTEN_OUTPUT_DIR"])
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(os.path.join(local_app_data, "HandwrittenAnimationStudio"))
    candidates.append(os.path.join(tempfile.gettempdir(), "HandwrittenAnimationStudio"))

    for base in candidates:
        out_dir = os.path.join(base, "outputs")
        work_dir = os.path.join(base, "work")
        try:
            os.makedirs(out_dir, exist_ok=True)
            os.makedirs(work_dir, exist_ok=True)
            return out_dir, work_dir
        except OSError:
            continue

    fallback = os.path.join(tempfile.gettempdir(), "HandwrittenAnimationStudio")
    return os.path.join(fallback, "outputs"), os.path.join(fallback, "work")


OUTPUT_DIR, WORK_DIR = _resolve_writable_dirs()

# Keep staging beside the final output. Windows can atomically rename within
# this folder even when cross-directory moves are restricted by security tools.
STAGING_DIR = OUTPUT_DIR

# In-memory job progress tracking
JOBS = {}


def _new_media_paths(extension: str):
    """Return a public output name/path and a private FFmpeg staging path.

    Browsers and video editors can briefly hold newly served media files open.
    FFmpeg therefore encodes to a private .part file and the completed file is
    published only after FFmpeg has closed it.
    """
    token = uuid.uuid4().hex
    filename = f"studio_output_{token}{extension}"
    os.makedirs(STAGING_DIR, exist_ok=True)
    # Keep the real media extension last so FFmpeg selects the correct muxer.
    stem, ext = os.path.splitext(filename)
    return filename, os.path.join(OUTPUT_DIR, filename), os.path.join(STAGING_DIR, f"{stem}.part{ext}")


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Handwritten Animation Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0d1117;
      --card: #161b22;
      --border: #30363d;
      --accent: #58a6ff;
      --accent-glow: rgba(88, 166, 255, 0.25);
      --accent-green: #2ea043;
      --text: #e6edf3;
      --text-muted: #8b949e;
      --radius: 12px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Outfit', sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: rgba(22, 27, 34, 0.8);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 16px 32px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 100;
    }
    .logo {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .logo-badge {
      background: linear-gradient(135deg, #58a6ff, #bc8cff);
      color: #fff;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 0.8rem;
      font-weight: 600;
    }
    main {
      flex: 1;
      max-width: 1300px;
      width: 100%;
      margin: 32px auto;
      padding: 0 24px;
      display: grid;
      grid-template-columns: 480px 1fr;
      gap: 32px;
    }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }
    .panel-title {
      font-size: 1.1rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .tabs {
      display: flex;
      background: #0d1117;
      padding: 4px;
      border-radius: 8px;
      gap: 4px;
      border: 1px solid var(--border);
    }
    .tab-btn {
      flex: 1;
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 8px 12px;
      font-size: 0.9rem;
      font-weight: 500;
      border-radius: 6px;
      cursor: pointer;
      transition: all 0.2s;
    }
    .tab-btn.active {
      background: var(--border);
      color: var(--text);
    }
    .form-group {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    label {
      font-size: 0.85rem;
      font-weight: 500;
      color: var(--text-muted);
    }
    textarea, input[type="text"], select {
      background: #0d1117;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 12px;
      border-radius: 8px;
      font-family: inherit;
      font-size: 0.95rem;
      outline: none;
      transition: border-color 0.2s;
    }
    textarea:focus, input[type="text"]:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-glow);
    }
    textarea {
      min-height: 140px;
      resize: vertical;
      line-height: 1.5;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 8px;
      padding: 28px 16px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s;
      background: #0d1117;
    }
    .dropzone:hover {
      border-color: var(--accent);
      background: rgba(88, 166, 255, 0.05);
    }
    .dropzone-text {
      font-size: 0.9rem;
      color: var(--text-muted);
    }
    .btn {
      background: var(--accent);
      color: #0d1117;
      border: none;
      padding: 14px 20px;
      font-size: 1rem;
      font-weight: 600;
      border-radius: 8px;
      cursor: pointer;
      transition: all 0.2s;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }
    .btn:hover {
      filter: brightness(1.1);
      box-shadow: 0 4px 16px var(--accent-glow);
    }
    .btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }
    .preview-box {
      flex: 1;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: #0d1117;
      border-radius: 8px;
      border: 1px solid var(--border);
      min-height: 480px;
      position: relative;
      overflow: hidden;
    }
    video, img.gif-preview {
      width: 100%;
      height: 100%;
      border-radius: 8px;
      max-height: 640px;
      object-fit: contain;
      background: #000;
    }
    video.checkerboard, video.checkerboard-dark,
    img.gif-preview.checkerboard, img.gif-preview.checkerboard-dark {
      background-color: #161b22;
      background-image: 
        linear-gradient(45deg, #262c36 25%, transparent 25%), 
        linear-gradient(-45deg, #262c36 25%, transparent 25%), 
        linear-gradient(45deg, transparent 75%, #262c36 75%), 
        linear-gradient(-45deg, transparent 75%, #262c36 75%);
      background-size: 20px 20px;
      background-position: 0 0, 0 10px, 10px -10px, -10px 0px;
    }
    video.checkerboard-light, img.gif-preview.checkerboard-light {
      background-color: #e6edf3;
      background-image: 
        linear-gradient(45deg, #cbd5e1 25%, transparent 25%), 
        linear-gradient(-45deg, #cbd5e1 25%, transparent 25%), 
        linear-gradient(45deg, transparent 75%, #cbd5e1 75%), 
        linear-gradient(-45deg, transparent 75%, #cbd5e1 75%);
      background-size: 20px 20px;
      background-position: 0 0, 0 10px, 10px -10px, -10px 0px;
    }
    video.checkerboard-green, img.gif-preview.checkerboard-green {
      background-color: #00b140;
      background-image: none;
    }
    .backdrop-chip {
      background: rgba(48, 54, 61, 0.6);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 3px 8px;
      border-radius: 4px;
      font-size: 0.72rem;
      cursor: pointer;
      transition: all 0.2s;
    }
    .backdrop-chip:hover, .backdrop-chip.active {
      border-color: var(--accent);
      background: rgba(88, 166, 255, 0.15);
      color: var(--accent);
    }
    .placeholder-state {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      color: var(--text-muted);
      text-align: center;
      padding: 24px;
    }
    .progress-bar-container {
      width: 100%;
      height: 6px;
      background: #21262d;
      border-radius: 3px;
      overflow: hidden;
      display: none;
      margin-top: 12px;
    }
    .progress-bar {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), #bc8cff);
      transition: width 0.2s;
    }
    .status-text {
      font-size: 0.85rem;
      color: var(--text-muted);
      display: none;
      margin-top: 8px;
      text-align: center;
    }
    .preset-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 4px;
    }
    .chip {
      background: rgba(48, 54, 61, 0.6);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 4px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      cursor: pointer;
      transition: background 0.2s;
    }
    .chip:hover {
      background: var(--border);
      border-color: var(--accent);
    }
  </style>
</head>
<body>
  <header>
    <div class="logo">
      <span>✍️ Handwritten Animation Studio</span>
      <span class="logo-badge">v2.2</span>
    </div>
    <div style="font-size: 0.85rem; color: var(--text-muted);">
      Powered by OpenCV &amp; FFmpeg
    </div>
  </header>

  <main>
    <div class="panel">
      <div class="panel-title">Configuration</div>

      <div class="tabs">
        <button class="tab-btn active" id="tabTextBtn" onclick="switchTab('text')">Text &amp; Math Formula</button>
        <button class="tab-btn" id="tabImageBtn" onclick="switchTab('image')">Image / Diagram</button>
      </div>

      <!-- TEXT MODE -->
      <div id="textMode">
        <div class="form-group">
          <label>Text &amp; Formulas (Supports ^superscript, Greek, LaTeX):</label>
          <textarea id="textInput" placeholder="Enter lines to animate...">Compound Interest &amp; Growth Formula
A = P(1 + r/n)^(nt)
ΔABC ~ ΔA'B'C'   |   x^2 + y^2 = r^2
f(x) = sin(ωt) + C</textarea>
          <div class="preset-chips">
            <span class="chip" onclick="setPreset('math')">Math &amp; Geometry</span>
            <span class="chip" onclick="setPreset('calculus')">Calculus</span>
            <span class="chip" onclick="setPreset('physics')">Physics &amp; Relativity</span>
            <span class="chip" onclick="setPreset('quote')">Calligraphy Quote</span>
          </div>
        </div>
        <div class="form-group">
          <label>Font style:</label>
          <select id="fontInput">
            <option value="arial.ttf" selected>Arial (Clear)</option>
            <option value="segoepr.ttf">Segoe Print</option>
            <option value="segoeprb.ttf">Segoe Print Bold</option>
            <option value="segoesc.ttf">Segoe Script</option>
            <option value="times.ttf">Times New Roman</option>
            <option value="cambria.ttc">Cambria Math</option>
          </select>
        </div>
        <div class="grid-2">
          <div class="form-group">
            <label>Font size:</label>
            <input type="range" id="fontSizeRange" value="52" step="1" min="14" max="180" oninput="syncFontSize(this.value)">
            <input type="number" id="fontSizeInput" value="52" step="1" min="14" max="180" oninput="syncFontSize(this.value)">
          </div>
          <div class="form-group">
            <label>Font color:</label>
            <input type="color" id="fontColorInput" value="#1e1e2d" style="height: 42px; width: 100%; cursor: pointer;" oninput="syncFontColor(this.value)">
          </div>
        </div>
        <div class="form-group">
          <label>Character colors:</label>
          <div class="preset-chips">
            <span class="chip" onclick="setPalette('single')">Single color</span>
            <span class="chip" onclick="setPalette('rainbow')">Rainbow</span>
            <span class="chip" onclick="setPalette('ocean')">Ocean</span>
            <span class="chip" onclick="setPalette('sunset')">Sunset</span>
            <span class="chip" onclick="setPalette('pastel')">Pastel</span>
          </div>
          <input type="text" id="paletteInput" value="#1e1e2d" placeholder="#ff0000, #00aaee, #663399" oninput="onPaletteInput(this.value)">
          <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;">Choose a preset or enter comma-separated colors. Colors cycle across visible characters.</div>
        </div>
        <details class="form-group">
          <summary style="cursor: pointer; color: var(--text-muted);">Advanced per-character styling</summary>
          <label>Overrides (optional JSON):</label>
          <textarea id="charStylesInput" rows="3" placeholder='{"0":{"color":"#ff0000","size":72,"font":"segoesc.ttf"},"1":{"color":"#00aaff"}}'></textarea>
          <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;">Most users can use the color presets above. JSON indexes visible characters from left to right.</div>
        </details>
      </div>

      <!-- IMAGE MODE -->
      <div id="imageMode" style="display: none;">
        <div class="form-group">
          <label>Upload Static Image (PNG / JPG):</label>
          <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
            <input type="file" id="fileInput" accept="image/png, image/jpeg" style="display: none;" onchange="handleFile(this.files[0])">
            <div id="dropzoneLabel" class="dropzone-text">📁 Click or drop image here</div>
          </div>
        </div>
        <div class="form-group">
          <label>Image placement:</label>
          <div class="grid-2">
            <div>
              <label for="imageXInput">Center X (%)</label>
              <input type="number" id="imageXInput" value="50" step="1" min="0" max="100">
            </div>
            <div>
              <label for="imageYInput">Center Y (%)</label>
              <input type="number" id="imageYInput" value="50" step="1" min="0" max="100">
            </div>
          </div>
          <label for="imageScaleInput">Scale (%)</label>
          <input type="number" id="imageScaleInput" value="100" step="5" min="5" max="500">
        </div>
      </div>

      <div class="grid-2">
        <div class="form-group">
          <label>Duration (seconds):</label>
          <input type="number" id="durationInput" value="7.0" step="0.5" min="2" max="30">
        </div>
        <div class="form-group">
          <label>Framerate (FPS):</label>
          <select id="fpsInput">
            <option value="30">30 FPS (Standard)</option>
            <option value="60" selected>60 FPS (Ultra Smooth)</option>
          </select>
        </div>
      </div>

      <div class="grid-2">
        <div class="form-group">
          <label>Background:</label>
          <select id="bgInput" onchange="onBgChange(this.value)">
            <option value="#ffffff" selected>Paper White (#ffffff)</option>
            <option value="#fdfaf3">Warm Parchment (#fdfaf3)</option>
            <option value="#0d1117">Dark Blackboard (#0d1117)</option>
            <option value="transparent">Transparent (WebM / GIF)</option>
            <option value="transparent_mov">Transparent MOV (ProRes 4444 - Premiere / Resolve / FCP)</option>
          </select>
        </div>
        <div class="form-group">
          <label>Output Format:</label>
          <select id="formatInput">
            <option value="video" selected>Video (MP4 / WebM / MOV)</option>
            <option value="gif">Animated GIF (.gif)</option>
          </select>
        </div>
      </div>

      <div class="form-group">
        <label>Stylus / Pen Overlay:</label>
        <select id="penInput">
          <option value="yes" selected>Handwritten Stylus</option>
          <option value="no">None (Pure Ink Reveal)</option>
        </select>
      </div>

      <button class="btn" id="renderBtn" onclick="startRender()">
        <span>✨ Generate Draw-on Animation</span>
      </button>

      <div class="progress-bar-container" id="progressContainer">
        <div class="progress-bar" id="progressBar"></div>
      </div>
      <div class="status-text" id="statusText">Starting pipeline...</div>
    </div>

    <!-- PREVIEW PANEL -->
    <div class="panel">
      <div class="panel-title" style="justify-content: space-between; flex-wrap: wrap; gap: 8px;">
        <span>🎬 Output Video Preview</span>
        <div style="display: flex; align-items: center; gap: 10px;">
          <div id="backdropControls" style="display: none; align-items: center; gap: 4px; font-size: 0.75rem; color: var(--text-muted);">
            <span>Backdrop:</span>
            <button class="backdrop-chip active" id="chipDark" type="button" onclick="setBackdrop('dark')">⬛ Dark</button>
            <button class="backdrop-chip" id="chipLight" type="button" onclick="setBackdrop('light')">⬜ Light</button>
            <button class="backdrop-chip" id="chipGreen" type="button" onclick="setBackdrop('green')">🟩 Green</button>
          </div>
          <a id="downloadBtn" style="display: none; font-size: 0.85rem; color: var(--accent); text-decoration: none;" download>
            ⬇️ Download Video
          </a>
        </div>
      </div>

      <div class="preview-box">
        <div class="placeholder-state" id="placeholderState">
          <div style="font-size: 2.5rem;">🎞️</div>
          <div style="font-weight: 500;">No Animation Rendered Yet</div>
          <div style="font-size: 0.85rem;">Configure settings and click "Generate Draw-on Animation" to view results here.</div>
        </div>
        <video id="videoPlayer" controls muted playsinline loop style="display: none;"></video>
        <img id="gifPlayer" class="gif-preview" style="display: none;" alt="Rendered GIF animation">
      </div>
    </div>
  </main>

  <script>
    let activeTab = 'text';
    let uploadedFileBase64 = null;

    function switchTab(tab) {
      activeTab = tab;
      document.getElementById('tabTextBtn').className = tab === 'text' ? 'tab-btn active' : 'tab-btn';
      document.getElementById('tabImageBtn').className = tab === 'image' ? 'tab-btn active' : 'tab-btn';
      document.getElementById('textMode').style.display = tab === 'text' ? 'block' : 'none';
      document.getElementById('imageMode').style.display = tab === 'image' ? 'block' : 'none';
    }

    function handleFile(file) {
      if (!file) return;
      document.getElementById('dropzoneLabel').innerText = '✅ ' + file.name;
      const reader = new FileReader();
      reader.onload = function(e) {
        uploadedFileBase64 = e.target.result;
      };
      reader.readAsDataURL(file);
    }

    (function initDropzone() {
      const dz = document.getElementById('dropzone');
      if (!dz) return;
      ['dragenter', 'dragover'].forEach(evt => {
        dz.addEventListener(evt, e => {
          e.preventDefault();
          e.stopPropagation();
          dz.style.borderColor = 'var(--accent)';
          dz.style.background = 'rgba(88, 166, 255, 0.08)';
        });
      });
      ['dragleave', 'drop'].forEach(evt => {
        dz.addEventListener(evt, e => {
          e.preventDefault();
          e.stopPropagation();
          dz.style.borderColor = '';
          dz.style.background = '';
        });
      });
      dz.addEventListener('drop', e => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length > 0) {
          handleFile(files[0]);
        }
      });
    })();

    function setPreset(key) {
      const presets = {
        math: "Compound Interest & Growth Formula\\nA = P(1 + r/n)^(nt)\\nΔABC ~ ΔA'B'C'   |   x^2 + y^2 = r^2\\nf(x) = sin(ωt) + C",
        calculus: "Fundamental Theorem of Calculus\\n∫[a to b] f(x) dx = F(b) - F(a)\\nd/dx (sin x) = cos x\\nlim (x -> 0) sin(x)/x = 1",
        physics: "Einstein Field Equations\\nG_(μν) + Λ g_(μν) = 8πG / c^4 T_(μν)\\nE = mc^2   |   F = G(m1 m2)/r^2",
        quote: "Handwritten Animation Studio\\nTurning static ink into living motion\\nSmooth curvature physics & 60 FPS FFmpeg"
      };
      if (presets[key]) {
        document.getElementById('textInput').value = presets[key].replace(/\\\\n/g, '\\n');
      }
    }

    function syncFontSize(value) {
      const size = Math.max(14, Math.min(180, parseInt(value || 52)));
      document.getElementById('fontSizeInput').value = size;
      document.getElementById('fontSizeRange').value = size;
    }

    let currentBackdrop = 'dark';
    function setBackdrop(mode) {
      currentBackdrop = mode;
      const targets = [document.getElementById('videoPlayer'), document.getElementById('gifPlayer')].filter(Boolean);
      targets.forEach(el => {
        el.classList.remove('checkerboard', 'checkerboard-dark', 'checkerboard-light', 'checkerboard-green');
      });
      document.querySelectorAll('.backdrop-chip').forEach(c => c.classList.remove('active'));
      if (mode === 'dark') {
        targets.forEach(el => el.classList.add('checkerboard-dark'));
        const b = document.getElementById('chipDark'); if (b) b.classList.add('active');
      } else if (mode === 'light') {
        targets.forEach(el => el.classList.add('checkerboard-light'));
        const b = document.getElementById('chipLight'); if (b) b.classList.add('active');
      } else if (mode === 'green') {
        targets.forEach(el => el.classList.add('checkerboard-green'));
        const b = document.getElementById('chipGreen'); if (b) b.classList.add('active');
      }
    }

    function syncFontColor(color) {
      const palette = document.getElementById('paletteInput');
      const colors = palette.value.split(',').map(s => s.trim()).filter(Boolean);
      if (colors.length <= 1) {
        palette.value = color;
      }
    }

    function onPaletteInput(value) {
      const colors = value.split(',').map(s => s.trim()).filter(Boolean);
      if (colors.length === 1 && /^#[0-9a-fA-F]{6}$/.test(colors[0])) {
        document.getElementById('fontColorInput').value = colors[0];
      }
    }

    function onBgChange(val) {
      const fontColorInput = document.getElementById('fontColorInput');
      if (val === 'transparent' || val === 'transparent_mov' || val === '#0d1117') {
        if (fontColorInput.value.toLowerCase() === '#1e1e2d' || fontColorInput.value.toLowerCase() === '#000000') {
          fontColorInput.value = '#ffffff';
          syncFontColor('#ffffff');
        }
      } else if (val === '#ffffff' || val === '#fdfaf3') {
        if (fontColorInput.value.toLowerCase() === '#ffffff') {
          fontColorInput.value = '#1e1e2d';
          syncFontColor('#1e1e2d');
        }
      }
    }

    function setPalette(key) {
      if (key === 'single') {
        const cur = document.getElementById('fontColorInput').value;
        document.getElementById('paletteInput').value = cur;
        return;
      }
      const palettes = {
        rainbow: '#ef4444, #f97316, #eab308, #22c55e, #06b6d4, #3b82f6, #8b5cf6',
        ocean: '#082f49, #0369a1, #0284c7, #06b6d4, #67e8f9',
        sunset: '#7f1d1d, #dc2626, #ea580c, #f59e0b, #facc15',
        pastel: '#db2777, #9333ea, #2563eb, #0891b2, #16a34a'
      };
      if (palettes[key]) {
        document.getElementById('paletteInput').value = palettes[key];
      }
    }

    async function startRender() {
      const renderBtn = document.getElementById('renderBtn');
      const progressContainer = document.getElementById('progressContainer');
      const progressBar = document.getElementById('progressBar');
      const statusText = document.getElementById('statusText');
      const videoPlayer = document.getElementById('videoPlayer');
      const placeholder = document.getElementById('placeholderState');
      const downloadBtn = document.getElementById('downloadBtn');

      renderBtn.disabled = true;
      progressContainer.style.display = 'block';
      progressBar.style.width = '5%';
      statusText.style.display = 'block';
      statusText.innerText = 'Initializing tracing & skeleton graph...';

      let charStyles = {};
      const charStylesText = document.getElementById('charStylesInput').value.trim();
      if (charStylesText) {
        try {
          charStyles = JSON.parse(charStylesText);
        } catch (e) {
          alert('Character overrides must be valid JSON.');
          renderBtn.disabled = false;
          progressContainer.style.display = 'none';
          statusText.style.display = 'none';
          return;
        }
      }

      if (activeTab === 'text' && !document.getElementById('textInput').value.trim()) {
        alert('Please enter some text or a formula to animate.');
        renderBtn.disabled = false;
        progressContainer.style.display = 'none';
        statusText.style.display = 'none';
        return;
      }

      if (activeTab === 'image' && !uploadedFileBase64) {
        alert('Please click the dropzone to select or drop an image first.');
        renderBtn.disabled = false;
        progressContainer.style.display = 'none';
        statusText.style.display = 'none';
        return;
      }

      const palette = document.getElementById('paletteInput').value
        .split(',').map(v => v.trim()).filter(Boolean);

      const payload = {
        mode: activeTab,
        text: document.getElementById('textInput').value,
        font_family: document.getElementById('fontInput').value,
        font_size: parseInt(document.getElementById('fontSizeInput').value),
        font_color: document.getElementById('fontColorInput').value,
        color_palette: palette,
        char_styles: charStyles,
        image_data: uploadedFileBase64,
        image_x: parseFloat(document.getElementById('imageXInput').value),
        image_y: parseFloat(document.getElementById('imageYInput').value),
        image_scale: parseFloat(document.getElementById('imageScaleInput').value),
        duration: parseFloat(document.getElementById('durationInput').value),
        fps: parseInt(document.getElementById('fpsInput').value),
        bg_color: document.getElementById('bgInput').value,
        output_format: document.getElementById('formatInput').value,
        use_pen: document.getElementById('penInput').value === 'yes'
      };

      try {
        const res = await fetch('/api/render', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        const jobId = data.job_id;
        pollProgress(jobId);
      } catch (err) {
        alert('Render failed: ' + err.message);
        renderBtn.disabled = false;
        progressContainer.style.display = 'none';
        statusText.style.display = 'none';
      }
    }

    async function pollProgress(jobId) {
      const progressBar = document.getElementById('progressBar');
      const statusText = document.getElementById('statusText');
      const renderBtn = document.getElementById('renderBtn');
      const progressContainer = document.getElementById('progressContainer');
      const videoPlayer = document.getElementById('videoPlayer');
      const placeholder = document.getElementById('placeholderState');
      const downloadBtn = document.getElementById('downloadBtn');

      const interval = setInterval(async () => {
        try {
          const res = await fetch('/api/status?job_id=' + jobId);
          const data = await res.json();

          if (data.status === 'processing') {
            const pct = Math.max(5, Math.round(data.progress * 100));
            progressBar.style.width = pct + '%';
            statusText.innerText = `Rendering: ${pct}% (${data.current_frame}/${data.total_frames} frames)...`;
          } else if (data.status === 'done') {
            clearInterval(interval);
            progressBar.style.width = '100%';
            statusText.innerText = 'Render complete! Loading video...';
            setTimeout(() => {
              progressContainer.style.display = 'none';
              statusText.style.display = 'none';
              renderBtn.disabled = false;

              const gifPlayer = document.getElementById('gifPlayer');
              const isMov = data.video_url.endsWith('.mov');
              const isGif = data.video_url.endsWith('.gif');
              const isTransparent = Boolean(data.is_transparent) || data.video_url.endsWith('.webm') || isMov;
              const backdropControls = document.getElementById('backdropControls');

              downloadBtn.style.display = 'block';
              downloadBtn.href = data.video_url;
              downloadBtn.innerText = isGif ? '⬇️ Download GIF' : '⬇️ Download Video';

              if (isMov) {
                backdropControls.style.display = 'none';
                videoPlayer.style.display = 'none';
                gifPlayer.style.display = 'none';
                videoPlayer.pause();
                placeholder.style.display = 'flex';
                placeholder.innerHTML = `
                  <div style="font-size: 2.5rem;">🎬</div>
                  <div style="font-weight: 600; color: var(--text);">Transparent ProRes 4444 MOV Ready</div>
                  <div style="font-size: 0.85rem; max-width: 420px;">Browsers do not natively preview ProRes 4444. Click <strong>Download Video</strong> above to import directly into Premiere Pro, DaVinci Resolve, or Final Cut Pro with full 10-bit alpha transparency.</div>
                `;
              } else if (isGif) {
                placeholder.style.display = 'none';
                videoPlayer.style.display = 'none';
                videoPlayer.pause();
                gifPlayer.style.display = 'block';
                if (isTransparent) {
                  backdropControls.style.display = 'flex';
                  setBackdrop(currentBackdrop);
                } else {
                  backdropControls.style.display = 'none';
                  gifPlayer.className = 'gif-preview';
                }
                gifPlayer.src = data.video_url + '?t=' + Date.now();
              } else {
                placeholder.style.display = 'none';
                gifPlayer.style.display = 'none';
                videoPlayer.style.display = 'block';
                if (isTransparent) {
                  backdropControls.style.display = 'flex';
                  setBackdrop(currentBackdrop);
                } else {
                  backdropControls.style.display = 'none';
                  videoPlayer.className = '';
                }
                videoPlayer.src = data.video_url + '?t=' + Date.now();
                videoPlayer.muted = true;
                videoPlayer.playsInline = true;
                videoPlayer.loop = true;
                videoPlayer.play().catch(e => console.log('Autoplay:', e));
              }
            }, 600);
          } else if (data.status === 'error') {
            clearInterval(interval);
            alert('Error: ' + data.error);
            renderBtn.disabled = false;
            progressContainer.style.display = 'none';
            statusText.style.display = 'none';
          } else if (data.status === 'not_found') {
            clearInterval(interval);
            alert('Render job not found.');
            renderBtn.disabled = false;
            progressContainer.style.display = 'none';
            statusText.style.display = 'none';
          }
        } catch (e) {
          clearInterval(interval);
          renderBtn.disabled = false;
        }
      }, 350);
    }
  </script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/" or url.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif url.path == "/api/status":
            query = urllib.parse.parse_qs(url.query)
            job_id = query.get("job_id", [""])[0]
            job = JOBS.get(job_id, {"status": "not_found"})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(job).encode("utf-8"))
        elif url.path.startswith("/outputs/"):
            file_name = os.path.basename(url.path)
            out_path = os.path.join(OUTPUT_DIR, file_name)
            if os.path.exists(out_path) and os.path.isfile(out_path):
                file_size = os.path.getsize(out_path)
                content_type = "application/octet-stream"
                if out_path.endswith(".mp4"):
                    content_type = "video/mp4"
                elif out_path.endswith(".webm"):
                    content_type = "video/webm"
                elif out_path.endswith(".mov"):
                    content_type = "video/quicktime"
                elif out_path.endswith(".gif"):
                    content_type = "image/gif"

                range_header = self.headers.get("Range")
                if range_header and range_header.startswith("bytes="):
                    try:
                        byte_range = range_header.split("=")[1].strip()
                        parts = byte_range.split("-")
                        start = int(parts[0]) if parts[0] else 0
                        end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
                        end = min(end, file_size - 1)
                        length = max(0, end - start + 1)

                        self.send_response(206)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                        self.send_header("Content-Length", str(length))
                        self.send_header("Accept-Ranges", "bytes")
                        self.end_headers()

                        with open(out_path, "rb") as f:
                            f.seek(start)
                            remaining = length
                            chunk_size = 64 * 1024
                            while remaining > 0:
                                chunk = f.read(min(remaining, chunk_size))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                        return
                    except (ValueError, OSError):
                        pass

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(file_size))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    with open(out_path, "rb") as f:
                        shutil.copyfileobj(f, self.wfile, length=64 * 1024)
                except (ConnectionResetError, BrokenPipeError):
                    pass
            else:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/render":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))

            job_id = str(uuid.uuid4())[:8]
            JOBS[job_id] = {
                "status": "processing",
                "progress": 0.05,
                "current_frame": 0,
                "total_frames": 1,
            }

            thread = threading.Thread(target=self._run_render_job, args=(job_id, payload), daemon=True)
            thread.start()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"job_id": job_id}).encode("utf-8"))

    def _run_render_job(self, job_id: str, payload: dict):
        try:
            mode = payload.get("mode", "text")
            duration = float(payload.get("duration", 6.0))
            fps = int(payload.get("fps", 60))
            bg_color = payload.get("bg_color", "#ffffff")
            output_format = str(payload.get("output_format", "video")).strip().lower()
            is_transparent = (bg_color in ("transparent", "transparent_mov"))
            use_pen = bool(payload.get("use_pen", True))
            font_family = payload.get("font_family") or "segoepr.ttf"
            font_size = max(14, min(180, int(payload.get("font_size", 52))))

            def parse_rgb_hex(value, fallback=(30, 30, 45)):
                try:
                    value = str(value).strip().lstrip("#")
                    if len(value) != 6:
                        return fallback
                    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
                except (TypeError, ValueError):
                    return fallback

            font_color_hex = str(payload.get("font_color") or "#1e1e2d")
            font_color_rgb = parse_rgb_hex(font_color_hex)
            color_palette = payload.get("color_palette") or []
            color_palette = [str(c) for c in color_palette if isinstance(c, str) and len(c.strip().lstrip("#")) == 6]
            if len(color_palette) <= 1:
                color_palette = [font_color_hex]

            raw_styles = payload.get("char_styles") or {}
            char_styles = {}
            if isinstance(raw_styles, dict):
                for key, style in raw_styles.items():
                    try:
                        index = int(key)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(style, dict):
                        char_styles[index] = style

            if output_format == "gif":
                out_ext = ".gif"
            else:
                out_ext = ".mov" if bg_color == "transparent_mov" else (".webm" if bg_color == "transparent" else ".mp4")
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            # Encode privately, then publish atomically after FFmpeg closes the
            # file. This avoids Windows sharing/antivirus/browser locks on the
            # final output path causing FFmpeg error 13.
            output_filename, public_output_path, output_filepath = _new_media_paths(out_ext)
            try:
                probe_path = os.path.join(OUTPUT_DIR, f".write_test_{uuid.uuid4().hex}")
                with open(probe_path, "wb") as probe:
                    probe.write(b"ok")
                os.remove(probe_path)
            except OSError as exc:
                raise RuntimeError(f"Studio output folder is not writable: {OUTPUT_DIR} ({exc})") from exc

            char_cells = None

            if mode == "text":
                raw_text = payload.get("text", "")
                lines = [l.strip() for l in raw_text.split("\n") if l.strip()]
                if not lines:
                    raise ValueError("Please enter at least one line of text to animate.")
                # Always render text onto a transparent RGBA canvas so any font
                # color (including white text on dark blackboard) extracts cleanly
                # via alpha and composites without haloing onto bg_color.
                text_renderer = TextFormulaRenderer(
                    width=1920,
                    height=1080,
                    font_size=font_size,
                    font_family=font_family,
                    text_color=(font_color_rgb[2], font_color_rgb[1], font_color_rgb[0]),
                    bg_color=None,
                )
                os.makedirs(WORK_DIR, exist_ok=True)
                temp_img = os.path.join(WORK_DIR, f"studio_text_{job_id}.png")
                _, char_cells = text_renderer.render_to_file(
                    lines,
                    temp_img,
                    char_styles=char_styles,
                    color_palette=color_palette,
                )
                input_image_path = temp_img
            else:
                image_data = payload.get("image_data", "")
                if "," in image_data:
                    image_data = image_data.split(",", 1)[1]
                import base64
                img_bytes = base64.b64decode(image_data)
                os.makedirs(WORK_DIR, exist_ok=True)
                temp_img = os.path.join(WORK_DIR, f"studio_upload_{job_id}.png")
                with open(temp_img, "wb") as f:
                    f.write(img_bytes)

                # Place the uploaded image on the same 1920x1080 canvas used by
                # text mode. Position values are the image center in percent.
                source = cv2.imread(temp_img, cv2.IMREAD_UNCHANGED)
                if source is None:
                    raise ValueError("The uploaded image could not be decoded.")

                image_scale = max(0.05, min(5.0, float(payload.get("image_scale", 100.0)) / 100.0))
                image_x = max(0.0, min(100.0, float(payload.get("image_x", 50.0)))) / 100.0
                image_y = max(0.0, min(100.0, float(payload.get("image_y", 50.0)))) / 100.0

                src_h, src_w = source.shape[:2]
                dst_w = max(1, int(round(src_w * image_scale)))
                dst_h = max(1, int(round(src_h * image_scale)))
                source = cv2.resize(source, (dst_w, dst_h), interpolation=cv2.INTER_AREA if image_scale < 1 else cv2.INTER_LINEAR)

                channels = 4 if source.ndim == 3 and source.shape[2] == 4 else 3
                if channels == 4:
                    canvas = np.zeros((1080, 1920, 4), dtype=np.uint8)
                    if not is_transparent:
                        canvas[:, :, :3] = parse_hex_color(bg_color)
                        canvas[:, :, 3] = 255
                else:
                    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
                    # JPGs have no alpha channel. Use a white placement canvas
                    # for transparent output so the tracer can still identify
                    # the image border as background rather than ink.
                    canvas[:, :] = (255, 255, 255) if is_transparent else parse_hex_color(bg_color)

                center_x = int(round(image_x * 1920))
                center_y = int(round(image_y * 1080))
                left = center_x - dst_w // 2
                top = center_y - dst_h // 2
                src_x1, src_y1 = max(0, -left), max(0, -top)
                src_x2, src_y2 = min(dst_w, 1920 - left), min(dst_h, 1080 - top)
                if src_x1 >= src_x2 or src_y1 >= src_y2:
                    raise ValueError("Image placement is completely outside the canvas.")
                dst_x1, dst_y1 = max(0, left), max(0, top)
                dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)

                patch = source[src_y1:src_y2, src_x1:src_x2]
                if channels == 4:
                    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = patch
                else:
                    canvas[dst_y1:dst_y2, dst_x1:dst_x2, :3] = patch[:, :, :3]

                cv2.imwrite(temp_img, canvas)
                input_image_path = temp_img

            tracer = ImageTracer(max_stroke_width=25.0)
            processed = tracer.process(input_image_path)
            try:
                os.remove(input_image_path)
            except OSError:
                pass

            solver = PathSolver(order="natural")
            trajectory = solver.solve(
                processed["skeleton"],
                processed["dist_transform"],
                char_cells=char_cells,
            )

            pen_overlay = None
            if use_pen:
                clean_pen_path = os.path.join(ASSETS_DIR, "pen_overlay_clean.png")
                pen_path = clean_pen_path if os.path.exists(clean_pen_path) else os.path.join(ASSETS_DIR, "pen_overlay.png")
                if os.path.exists(pen_path):
                    pen_overlay = HandOverlay(
                        image_path=pen_path,
                        tip_offset_x=12,
                        tip_offset_y=12,
                        smoothing=0.3,
                    )

            total_f = max(1, int(duration * fps))

            def progress_cb(cur, total):
                JOBS[job_id]["progress"] = cur / float(total)
                JOBS[job_id]["current_frame"] = cur
                JOBS[job_id]["total_frames"] = total

            renderer = AnimationRenderer(
                bgr_image=processed["bgr"],
                alpha_channel=processed["alpha"],
                trajectory=trajectory,
                output_path=output_filepath,
                full_mask=processed["mask"],
                fill_mask=processed["fill_mask"],
                duration=duration,
                fps=fps,
                bg_color="transparent" if is_transparent else bg_color,
                hand_overlay=pen_overlay,
                hold_end=1.0,
                hide_hand_on_hold=True,
            )

            try:
                renderer.render(progress_callback=progress_cb)
            except RuntimeError as exc:
                # Windows can briefly deny a newly-created media file when a
                # browser/editor has just released a previous preview. Retry
                # once with a completely new path instead of failing the job.
                if "Permission denied" not in str(exc):
                    raise
                output_filename, public_output_path, output_filepath = _new_media_paths(out_ext)
                renderer.output_path = output_filepath
                renderer.render(progress_callback=progress_cb)

            # Replace is atomic on the same filesystem and happens only after
            # the encoder has finished. The browser cannot observe a partial
            # file and no existing output is reused.
            try:
                os.replace(output_filepath, public_output_path)
            except OSError as exc:
                raise RuntimeError(
                    f"FFmpeg completed, but Windows could not publish the video to "
                    f"{OUTPUT_DIR}: {exc}. Close any video editor using the outputs folder "
                    "and try again."
                ) from exc

            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["video_url"] = f"/outputs/{output_filename}"
            JOBS[job_id]["is_transparent"] = is_transparent

        except Exception as e:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    server = None
    bound_port = PORT
    for candidate_port in range(PORT, PORT + 20):
        try:
            server = StudioServer((HOST, candidate_port), StudioHandler)
            bound_port = candidate_port
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"Could not bind to any port in range {PORT}-{PORT + 19}.")

    url = f"http://{HOST}:{bound_port}"
    print("=" * 65)
    print("  [+] Handwritten Animation Studio is running!")
    print(f"  [>] Opening in your browser: {url}")
    print(f"  [>] Outputs folder: {OUTPUT_DIR}")
    print("  Close this window or press Ctrl+C to stop the server.")
    print("=" * 65)
    threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down studio server.")
        server.server_close()


if __name__ == "__main__":
    main()
