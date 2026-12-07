"""
text_renderer.py - Dedicated Text & Mathematical Formula Canvas Generator.
Features a true inline layout engine for superscripts/subscripts (no missing-glyph codepoints)
and per-character font fallback via fontTools cmap inspection (zero .notdef boxes).
"""

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any, Set
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont


@dataclass
class CharCell:
    line_idx: int
    char_idx: int
    char: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float


# Reverse Unicode Superscripts to plain ASCII exponents for layout engine
REVERSE_SUPERSCRIPT_MAP = {
    "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
    "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
    "⁺": "^+", "⁻": "^-", "⁼": "^=", "⁽": "^(", "⁾": "^)",
    "ⁿ": "^n", "ᵗ": "^t", "ⁱ": "^i", "ˣ": "^x", "ʸ": "^y",
    "ᵃ": "^a", "ᵇ": "^b", "ᶜ": "^c", "ᵈ": "^d", "ᵉ": "^e",
}

# Math and Greek Symbol Replacements
MATH_REPLACEMENTS = [
    # Greek letters
    (r"\\Delta\b|Delta\b", "Δ"),
    (r"\\omega\b|omega\b", "ω"),
    (r"\\Omega\b|Omega\b", "Ω"),
    (r"\\alpha\b|alpha\b", "α"),
    (r"\\beta\b|beta\b", "β"),
    (r"\\gamma\b|gamma\b", "γ"),
    (r"\\theta\b|theta\b", "θ"),
    (r"\\lambda\b|lambda\b", "λ"),
    (r"\\mu\b|mu\b", "μ"),
    (r"\\pi\b|pi\b", "π"),
    (r"\\sigma\b|sigma\b", "σ"),
    (r"\\phi\b|phi\b", "φ"),
    # Operators & Relations: map similarity to standard ASCII ~ (supported in Segoe Print)
    (r"\\sim\b|∼|\s~\s", " ~ "),
    (r"\\cdot\b|\s\*\s", " · "),
    (r"\\sqrt\b|sqrt\b", "√"),
    (r"\\le\b|<=", "≤"),
    (r"\\ge\b|>=", "≥"),
    (r"\\ne\b|!=", "≠"),
    (r"\\pm\b|\+-", "±"),
    (r"\\infty\b|inf\b", "∞"),
    # Match standalone "int" only; do not convert the ending of words such as "Joint".
    (r"\\int\b|(?<!\w)int\b", "∫"),
    (r"\\sum\b|sum\b", "∑"),
]


def normalize_math_syntax(text: str) -> str:
    """Normalizes Unicode superscripts and LaTeX commands into clean ASCII layout tokens."""
    result = text

    # Unpack any preexisting Unicode superscripts into ^token
    for uni_sup, exp in REVERSE_SUPERSCRIPT_MAP.items():
        result = result.replace(uni_sup, exp)

    # Simplify consecutive exponents: e.g. ^n^t -> ^(nt)
    result = re.sub(r"\^([a-zA-Z0-9])\^([a-zA-Z0-9])", r"^(\1\2)", result)

    # Convert Greek letters and operators
    for pattern, symbol in MATH_REPLACEMENTS:
        result = re.sub(pattern, symbol, result)

    return result


def parse_line_spans(text: str) -> List[Tuple[str, str]]:
    """
    Parses a line into layout spans:
      Returns list of (span_text, style) where style in ('normal', 'sup', 'sub').
      Supports ^(expr), ^token, _(expr), _token.
    """
    pattern = re.compile(r"(\^|_)(?:\(([^)]+)\)|([a-zA-Z0-9+-]+))")
    spans: List[Tuple[str, str]] = []
    last_idx = 0

    for match in pattern.finditer(text):
        start, end = match.span()
        if start > last_idx:
            spans.append((text[last_idx:start], "normal"))

        kind = "sup" if match.group(1) == "^" else "sub"
        content = match.group(2) if match.group(2) is not None else match.group(3)
        spans.append((content, kind))
        last_idx = end

    if last_idx < len(text):
        spans.append((text[last_idx:], "normal"))

    return spans


class FontManager:
    """Manages font loading, size caching, and per-character cmap verification to prevent .notdef boxes."""

    def __init__(self, primary_font_family: Optional[str] = None):
        self.win_fonts_dir = os.environ.get("WINDIR", "C:\\Windows")
        if not os.path.exists(self.win_fonts_dir):
            self.win_fonts_dir = "C:\\Windows"
        self.win_fonts_dir = os.path.join(self.win_fonts_dir, "Fonts")

        # Candidate order: primary handwritten fonts first, then rich Unicode/Math fallbacks
        candidate_names = []
        if primary_font_family:
            candidate_names.append(primary_font_family)

        candidate_names.extend([
            "segoeprb.ttf",  # Segoe Print Bold (primary handwritten style)
            "segoepr.ttf",   # Segoe Print
            "segoesc.ttf",   # Segoe Script
            "cambria.ttc",   # Cambria Math (complete math glyph fallback)
            "segoeui.ttf",   # Segoe UI
            "times.ttf",     # Times New Roman
            "arial.ttf",
        ])

        self.font_entries: List[Dict[str, Any]] = []
        self._init_fonts(candidate_names)

    def _init_fonts(self, candidate_names: List[str]):
        """Inspects and loads cmap for available system fonts."""
        for name in candidate_names:
            font_path = name
            if not os.path.isabs(name):
                p = os.path.join(self.win_fonts_dir, name)
                if os.path.exists(p):
                    font_path = p
                elif os.path.exists(name):
                    font_path = name
                else:
                    continue
            else:
                if not os.path.exists(font_path):
                    continue

            try:
                # Read cmap table using fontTools
                tt = TTFont(font_path, fontNumber=0 if font_path.lower().endswith(".ttc") else None)
                cmap = tt.getBestCmap()
                supported_codes: Set[int] = set(cmap.keys()) if cmap else set()
                self.font_entries.append({
                    "name": os.path.basename(font_path),
                    "path": font_path,
                    "cmap": supported_codes,
                    "pil_cache": {},
                })
            except Exception:
                continue

    def get_font_for_char(self, char: str, size: int) -> Tuple[ImageFont.FreeTypeFont, str]:
        """
        Returns the best matching PIL ImageFont that actually contains the glyph for `char`.
        If primary handwritten font contains `char`, returns primary.
        Otherwise, falls back to a math/system font with verified glyph support.
        """
        code = ord(char)

        # Check primary and fallback fonts
        selected_entry = None
        for entry in self.font_entries:
            if code in entry["cmap"]:
                selected_entry = entry
                break

        if selected_entry is None:
            # Fallback to first available entry
            selected_entry = self.font_entries[0] if self.font_entries else None

        if selected_entry is None:
            return ImageFont.load_default(), "default"

        # Cached FreeType font at requested size
        if size not in selected_entry["pil_cache"]:
            selected_entry["pil_cache"][size] = ImageFont.truetype(selected_entry["path"], size)

        return selected_entry["pil_cache"][size], selected_entry["name"]


class TextFormulaRenderer:
    """Renders formatted text lines and formulas with true layout-engine superscripts/subscripts."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        font_size: int = 54,
        font_family: Optional[str] = None,
        text_color: Tuple[int, int, int] = (30, 30, 45),  # Deep charcoal ink (BGR)
        bg_color: Tuple[int, int, int] = (255, 255, 255),
        line_spacing_factor: float = 1.95,
    ):
        self.width = width
        self.height = height
        self.base_font_size = font_size
        self.font_family = font_family
        self.text_color_bgr = text_color
        self.bg_color_bgr = bg_color
        self.line_spacing_factor = line_spacing_factor
        self.font_manager = FontManager(font_family)
        self._font_managers: Dict[str, FontManager] = {}

    def render_to_file(
        self,
        lines: List[str],
        output_path: str,
        margin_left: int = 150,
        margin_top: int = 170,
        char_styles: Optional[Dict[int, Dict[str, Any]]] = None,
        color_palette: Optional[List[str]] = None,
    ) -> Tuple[str, List[CharCell]]:
        """
        Renders multiline text/formulas to an image file with exact CharCell layout tracking.
        Returns:
            (output_path, char_cells)
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        is_transparent = (self.bg_color_bgr is None)
        if is_transparent:
            # Keep a light RGB matte under transparent pixels. This prevents
            # dark chroma fringes when YUVA WebM is composited in Resolve.
            # Alpha remains zero, so the matte is invisible in the overlay.
            pil_img = Image.new("RGBA", (self.width, self.height), color=(255, 255, 255, 0))
        else:
            pil_img = Image.new("RGBA", (self.width, self.height), color=(self.bg_color_bgr[2], self.bg_color_bgr[1], self.bg_color_bgr[0], 255))
        draw = ImageDraw.Draw(pil_img)

        line_height = int(round(self.base_font_size * self.line_spacing_factor))
        rgb_color = (self.text_color_bgr[2], self.text_color_bgr[1], self.text_color_bgr[0])

        # Proportions for layout-engine superscripts and subscripts
        sup_sub_size = max(14, int(round(self.base_font_size * 0.62)))
        sup_y_offset = -int(round(self.base_font_size * 0.35))
        sub_y_offset = int(round(self.base_font_size * 0.25))

        char_cells: List[CharCell] = []
        global_char_idx = 0
        current_base_y = margin_top

        def parse_hex_rgb(value: str) -> Optional[Tuple[int, int, int]]:
            if not isinstance(value, str):
                return None
            value = value.strip().lstrip("#")
            if len(value) != 6:
                return None
            try:
                return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
            except ValueError:
                return None

        def get_manager(family: Optional[str]) -> FontManager:
            if not family or family == self.font_family:
                return self.font_manager
            if family not in self._font_managers:
                self._font_managers[family] = FontManager(family)
            return self._font_managers[family]

        for line_idx, line_raw in enumerate(lines):
            line_normalized = normalize_math_syntax(line_raw)
            spans = parse_line_spans(line_normalized)
            cur_x = float(margin_left)

            for span_text, span_style in spans:
                if span_style == "sup":
                    span_size = sup_sub_size
                    active_y_offset = sup_y_offset
                elif span_style == "sub":
                    span_size = sup_sub_size
                    active_y_offset = sub_y_offset
                else:
                    span_size = self.base_font_size
                    active_y_offset = 0

                for ch in span_text:
                    if ch == " ":
                        space_font, _ = self.font_manager.get_font_for_char(ch, span_size)
                        cur_x += space_font.getlength(ch)
                        continue

                    char_style = (char_styles or {}).get(global_char_idx, {})
                    active_size = span_size
                    requested_size = char_style.get("size")
                    if isinstance(requested_size, (int, float)):
                        active_size = max(14, min(180, int(requested_size)))
                    requested_font = char_style.get("font") or char_style.get("font_family")
                    font_manager = get_manager(requested_font)
                    font, font_used = font_manager.get_font_for_char(ch, active_size)
                    advance_w = font.getlength(ch)

                    # Exact character cell position
                    cell_x1 = cur_x
                    cell_x2 = cur_x + max(advance_w, 6.0)
                    cell_y1 = float(current_base_y + active_y_offset - 8)
                    cell_y2 = float(current_base_y + active_y_offset + active_size + 8)

                    # Draw character at exact layout offset
                    char_rgb = rgb_color
                    if color_palette:
                        palette_color = parse_hex_rgb(color_palette[global_char_idx % len(color_palette)])
                        if palette_color is not None:
                            char_rgb = palette_color
                    style_color = parse_hex_rgb(char_style.get("color"))
                    if style_color is not None:
                        char_rgb = style_color

                    draw.text((cur_x, current_base_y + active_y_offset), ch, fill=char_rgb, font=font)

                    char_cells.append(CharCell(
                        line_idx=line_idx,
                        char_idx=global_char_idx,
                        char=ch,
                        x_min=cell_x1,
                        y_min=cell_y1,
                        x_max=cell_x2,
                        y_max=cell_y2,
                    ))

                    global_char_idx += 1
                    cur_x += advance_w

            current_base_y += line_height

        # Convert to OpenCV image and save
        np_arr = np.array(pil_img)
        if is_transparent:
            cv_img = cv2.cvtColor(np_arr, cv2.COLOR_RGBA2BGRA)
        else:
            cv_img = cv2.cvtColor(np_arr, cv2.COLOR_RGBA2BGR)
        cv2.imwrite(output_path, cv_img)

        return output_path, char_cells
