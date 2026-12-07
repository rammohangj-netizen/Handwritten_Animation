# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller specification for Handwritten Animation Studio (Windows).
Builds a self-contained folder distribution with bundled FFmpeg and stylus assets,
ready for both portable ZIP distribution and Inno Setup Windows Installer packaging.
"""

import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = [
    ("assets/pen_overlay.png", "assets"),
    ("assets/pen_overlay_clean.png", "assets"),
    ("assets/app_icon.ico", "assets"),
]

# Bundle standalone FFmpeg binary from imageio-ffmpeg
datas += collect_data_files("imageio_ffmpeg")

# scikit-image uses lazy_loader; collect morphology + filters submodules/data
datas += collect_data_files("skimage")
hiddenimports = (
    collect_submodules("skimage.morphology")
    + collect_submodules("skimage.util")
    + ["imageio_ffmpeg", "scipy.ndimage", "scipy.spatial"]
)

block_cipher = None

a = Analysis(
    ["app.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "PyQt5", "PySide6", "pytest"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HandwrittenAnimationStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    icon="assets/app_icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="HandwrittenAnimationStudio",
)
