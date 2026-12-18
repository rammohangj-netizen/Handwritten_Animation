"""
renderer.py - Curvature Velocity Integration, Pen-Up Flight Physics,
Stroke vs Solid Fill Reveal, 100% Pixel-Perfect Guarantee, and FFmpeg Streaming.
"""

import os
import shutil
import sys
import subprocess
from typing import List, Optional, Tuple
import cv2
import numpy as np

from path_solver import StrokePoint

_CACHED_FFMPEG_BIN: Optional[str] = None
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _is_working_ffmpeg(path: str) -> bool:
    try:
        res = subprocess.run(
            [path, "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_SUBPROCESS_FLAGS,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_ffmpeg_binary() -> str:
    """Finds a reliable, executable FFmpeg binary.

    Prioritizes:
    1. FFMPEG_BINARY or FFMPEG_PATH environment variables.
    2. Bundled FFmpeg inside a PyInstaller frozen package.
    3. Bundled imageio-ffmpeg binary if installed.
    4. System PATH 'ffmpeg' (tested with -version to avoid broken/crashed binaries).
    5. Fallback to 'ffmpeg'.
    """
    global _CACHED_FFMPEG_BIN
    if _CACHED_FFMPEG_BIN is not None:
        return _CACHED_FFMPEG_BIN

    # 1. Explicit env var
    env_bin = os.environ.get("FFMPEG_BINARY") or os.environ.get("FFMPEG_PATH")
    if env_bin and os.path.isfile(env_bin) and _is_working_ffmpeg(env_bin):
        _CACHED_FFMPEG_BIN = env_bin
        return _CACHED_FFMPEG_BIN

    # 2. Bundled FFmpeg in frozen app (PyInstaller)
    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        for rel in (
            "ffmpeg.exe",
            os.path.join("binaries", "ffmpeg.exe"),
            os.path.join("imageio_ffmpeg", "binaries"),
        ):
            candidate = os.path.join(bundle_dir, rel)
            if os.path.isfile(candidate) and _is_working_ffmpeg(candidate):
                _CACHED_FFMPEG_BIN = candidate
                return _CACHED_FFMPEG_BIN
            if os.path.isdir(candidate):
                for entry in os.listdir(candidate):
                    if entry.lower().startswith("ffmpeg"):
                        full = os.path.join(candidate, entry)
                        if os.path.isfile(full) and _is_working_ffmpeg(full):
                            _CACHED_FFMPEG_BIN = full
                            return _CACHED_FFMPEG_BIN

    # 3. Bundled imageio-ffmpeg
    try:
        import imageio_ffmpeg
        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and os.path.isfile(candidate) and _is_working_ffmpeg(candidate):
            _CACHED_FFMPEG_BIN = candidate
            return _CACHED_FFMPEG_BIN
    except Exception:
        pass

    # 4. System PATH candidate (tested to ensure it does not crash or exit with DLL error)
    which_bin = shutil.which("ffmpeg")
    if which_bin and _is_working_ffmpeg(which_bin):
        _CACHED_FFMPEG_BIN = which_bin
        return _CACHED_FFMPEG_BIN

    _CACHED_FFMPEG_BIN = "ffmpeg"
    return _CACHED_FFMPEG_BIN



def parse_hex_color(hex_str: str) -> Tuple[int, int, int]:
    """Parses '#RRGGBB' or 'RRGGBB' into BGR tuple (B, G, R) for OpenCV."""
    hex_str = hex_str.lstrip("#")
    if len(hex_str) != 6:
        raise ValueError(f"Invalid hex color format: '{hex_str}'. Expected '#RRGGBB'.")
    r = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    b = int(hex_str[4:6], 16)
    return (b, g, r)


class HandOverlay:
    """Manages hand/pen overlay with EMA smoothing and 3D pen-up flight scaling."""

    def __init__(
        self,
        image_path: str,
        tip_offset_x: int = 0,
        tip_offset_y: int = 0,
        smoothing: float = 0.3,
    ):
        overlay = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if overlay is None:
            raise FileNotFoundError(f"Failed to load hand overlay image: {image_path}")

        if len(overlay.shape) == 2:
            h, w = overlay.shape
            bgr = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
            alpha = np.full((h, w), 255, dtype=np.uint8)
            self.base_overlay = np.dstack([bgr, alpha])
        elif overlay.shape[2] == 3:
            h, w = overlay.shape[:2]
            alpha = np.full((h, w), 255, dtype=np.uint8)
            self.base_overlay = np.dstack([overlay, alpha])
        else:
            self.base_overlay = overlay

        self.tip_offset_x = tip_offset_x
        self.tip_offset_y = tip_offset_y
        self.smoothing = max(0.01, min(1.0, smoothing))

        self.base_h, self.base_w = self.base_overlay.shape[:2]
        self.smooth_x: Optional[float] = None
        self.smooth_y: Optional[float] = None
        self.current_scale: float = 1.0

        # Cached scaled overlay
        self._cached_scale: float = 1.0
        self._cached_overlay: np.ndarray = self.base_overlay

    def update_position(
        self,
        target_x: float,
        target_y: float,
        is_lifted: bool = False,
        is_active_drawing: bool = True,
    ) -> Tuple[float, float]:
        """Updates pen position with tight EMA during active drawing and soft glide during flights."""
        if self.smooth_x is None or self.smooth_y is None:
            self.smooth_x = float(target_x)
            self.smooth_y = float(target_y)
        else:
            # Lock EMA smoothing during active character writing (alpha = 0.65) so tip stays
            # tightly glued to the letter stroke; soften during pen-up transitions (alpha = 0.25)
            effective_alpha = 0.65 if is_active_drawing else 0.25
            self.smooth_x = effective_alpha * target_x + (1.0 - effective_alpha) * self.smooth_x
            self.smooth_y = effective_alpha * target_y + (1.0 - effective_alpha) * self.smooth_y

        # Target scale: lifted pen scales up by 4% (1.04)
        target_scale = 1.04 if is_lifted else 1.0
        self.current_scale = 0.25 * target_scale + 0.75 * self.current_scale
        return (self.smooth_x, self.smooth_y)

    def _get_scaled_overlay(self) -> Tuple[np.ndarray, int, int]:
        """Returns scaled overlay image and updated tip offsets."""
        scale = round(self.current_scale, 3)
        if abs(scale - self._cached_scale) > 0.005 and scale != 1.0:
            new_w = max(1, int(round(self.base_w * scale)))
            new_h = max(1, int(round(self.base_h * scale)))
            self._cached_overlay = cv2.resize(self.base_overlay, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            self._cached_scale = scale
        elif scale == 1.0 and self._cached_scale != 1.0:
            self._cached_overlay = self.base_overlay
            self._cached_scale = 1.0

        cur_tip_x = int(round(self.tip_offset_x * self._cached_scale))
        cur_tip_y = int(round(self.tip_offset_y * self._cached_scale))
        return self._cached_overlay, cur_tip_x, cur_tip_y

    def draw(self, canvas: np.ndarray, opacity: float = 1.0) -> np.ndarray:
        """Composites hand overlay onto canvas."""
        if self.smooth_x is None or self.smooth_y is None or opacity <= 0:
            return canvas

        overlay_img, tip_x, tip_y = self._get_scaled_overlay()
        ov_h, ov_w = overlay_img.shape[:2]

        top_left_x = int(round(self.smooth_x - tip_x))
        top_left_y = int(round(self.smooth_y - tip_y))

        canv_h, canv_w = canvas.shape[:2]

        src_x1 = max(0, -top_left_x)
        src_y1 = max(0, -top_left_y)
        src_x2 = min(ov_w, canv_w - top_left_x)
        src_y2 = min(ov_h, canv_h - top_left_y)

        dst_x1 = max(0, top_left_x)
        dst_y1 = max(0, top_left_y)
        dst_x2 = min(canv_w, top_left_x + ov_w)
        dst_y2 = min(canv_h, top_left_y + ov_h)

        if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
            return canvas

        patch_overlay = overlay_img[src_y1:src_y2, src_x1:src_x2]
        overlay_rgb = patch_overlay[:, :, :3].astype(np.float32)
        overlay_alpha = (patch_overlay[:, :, 3].astype(np.float32) / 255.0) * opacity

        alpha_expanded = overlay_alpha[:, :, np.newaxis]

        if canvas.shape[2] == 3:
            target_region = canvas[dst_y1:dst_y2, dst_x1:dst_x2].astype(np.float32)
            blended = overlay_rgb * alpha_expanded + target_region * (1.0 - alpha_expanded)
            canvas[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            target_bgr = canvas[dst_y1:dst_y2, dst_x1:dst_x2, :3].astype(np.float32)
            target_a = canvas[dst_y1:dst_y2, dst_x1:dst_x2, 3].astype(np.float32) / 255.0

            out_a = overlay_alpha + target_a * (1.0 - overlay_alpha)
            safe_out_a = np.where(out_a > 1e-6, out_a, 1.0)[:, :, np.newaxis]

            out_bgr = (
                overlay_rgb * alpha_expanded +
                target_bgr * (target_a[:, :, np.newaxis] * (1.0 - alpha_expanded))
            ) / safe_out_a

            canvas[dst_y1:dst_y2, dst_x1:dst_x2, :3] = np.clip(out_bgr, 0, 255).astype(np.uint8)
            canvas[dst_y1:dst_y2, dst_x1:dst_x2, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

        return canvas


class AnimationRenderer:
    """Renders animation with curvature velocity, fill sweep, and completion guarantee."""

    def __init__(
        self,
        bgr_image: np.ndarray,
        alpha_channel: Optional[np.ndarray],
        trajectory: List[StrokePoint],
        output_path: str,
        full_mask: np.ndarray,
        fill_mask: Optional[np.ndarray] = None,
        duration: float = 5.0,
        fps: int = 30,
        bg_color: str = "#ffffff",
        hand_overlay: Optional[HandOverlay] = None,
        hold_end: float = 1.0,
        hide_hand_on_hold: bool = True,
    ):
        self.bgr_image = bgr_image
        self.alpha_channel = alpha_channel
        self.trajectory = trajectory
        self.output_path = output_path
        self.full_mask = full_mask
        self.fill_mask = fill_mask if fill_mask is not None and np.any(fill_mask > 0) else None
        self.duration = duration
        self.fps = fps
        self.bg_color_str = bg_color.strip().lower()
        self.is_transparent = self.bg_color_str == "transparent"
        self.hand_overlay = hand_overlay
        self.hold_end = hold_end
        self.hide_hand_on_hold = hide_hand_on_hold

        self.h, self.w = bgr_image.shape[:2]

        if not self.is_transparent:
            self.bg_bgr = parse_hex_color(self.bg_color_str)
        else:
            self.bg_bgr = (0, 0, 0)

        if self.alpha_channel is not None:
            self.orig_alpha_norm = (self.alpha_channel.astype(np.float32) / 255.0)
        elif self.is_transparent:
            # If transparent mode was chosen for an image without an alpha channel,
            # use the detected ink/linework mask as the transparent alpha boundary.
            self.orig_alpha_norm = (self.full_mask.astype(np.float32) / 255.0)
        else:
            self.orig_alpha_norm = np.ones((self.h, self.w), dtype=np.float32)

        self.orig_bgr_float = self.bgr_image.astype(np.float32)

        # Precompute diagonal coordinate map for smooth fill sweeps
        if self.fill_mask is not None:
            y_coords, x_coords = np.mgrid[0:self.h, 0:self.w]
            self.diag_coords = (x_coords + y_coords).astype(np.float32)
            self.diag_max = float(self.w + self.h)
        else:
            self.diag_coords = None
            self.diag_max = 0.0

    def _build_ffmpeg_process(self) -> subprocess.Popen:
        ext = self.output_path.lower().split(".")[-1]
        ffmpeg_bin = get_ffmpeg_binary()

        if self.is_transparent:
            in_pix_fmt = "bgra"
            if ext == "gif":
                gif_fps = min(self.fps, 20)
                vf = (
                    f"fps={gif_fps},split[s0][s1];"
                    "[s0]palettegen=stats_mode=diff:reserve_transparent=1[p];"
                    "[s1][p]paletteuse=alpha_threshold=128:dither=bayer:bayer_scale=3"
                )
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-vf", vf, "-loop", "0",
                    self.output_path,
                ]
            elif ext == "webm":
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
                    # libvpx's alternate-reference frames are incompatible with
                    # alpha encoding; without this flag FFmpeg silently drops
                    # the alpha plane and produces an opaque yuv420p WebM.
                    "-auto-alt-ref", "0", "-b:v", "0", "-crf", "24",
                    "-metadata:s:v:0", "alpha_mode=1",
                    self.output_path,
                ]
            elif ext == "mov":
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le",
                    self.output_path,
                ]
            else:
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                    "-movflags", "+faststart", self.output_path,
                ]
        else:
            in_pix_fmt = "bgr24"
            if ext == "gif":
                gif_fps = min(self.fps, 20)
                vf = (
                    f"fps={gif_fps},split[s0][s1];"
                    "[s0]palettegen=stats_mode=diff[p];"
                    "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
                )
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-vf", vf, "-loop", "0",
                    self.output_path,
                ]
            elif ext == "webm":
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "24",
                    self.output_path,
                ]
            else:
                ffmpeg_cmd = [
                    ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{self.w}x{self.h}", "-pix_fmt", in_pix_fmt, "-r", str(self.fps),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
                    "-movflags", "+faststart", self.output_path,
                ]

        return subprocess.Popen(
            [ffmpeg_cmd[0], "-loglevel", "error", *ffmpeg_cmd[1:]],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_SUBPROCESS_FLAGS,
        )

    def render(self, progress_callback=None):
        """Renders animation with curvature speed, fill sweep, and completion guarantee."""
        total_frames = max(1, int(self.duration * self.fps))
        hold_frames = max(0, int(self.hold_end * self.fps))
        draw_frames = max(1, total_frames - hold_frames)

        # Phase timing: stroke phase vs solid fill phase
        has_fill = self.fill_mask is not None
        if has_fill:
            stroke_frames = max(1, int(draw_frames * 0.85))
            fill_frames = max(1, draw_frames - stroke_frames)
        else:
            stroke_frames = draw_frames
            fill_frames = 0

        num_points = len(self.trajectory)
        if num_points == 0:
            raise ValueError("Trajectory contains 0 points! Cannot render.")

        # Build cumulative time array modulated by curvature velocity
        # Build cumulative time array modulated by curvature velocity & micro-pauses
        cumulative_time = np.zeros(num_points, dtype=np.float64)
        for i in range(1, num_points):
            p0 = self.trajectory[i - 1]
            p1 = self.trajectory[i]
            dist = np.hypot(p1.x - p0.x, p1.y - p0.y)

            # Step duration dt = dist / speed_factor
            speed = max(0.2, p1.speed_factor)
            if not p1.is_jump and p1.draw_ink:
                step_cost = max(0.5, dist) / speed
            elif not p1.draw_ink:
                # Aerial travel glide
                step_cost = max(0.8, dist * 0.25) / speed
            else:
                # Pen-up jump between separate words or characters: insert subtle micro-pause
                step_cost = max(3.5, dist * 0.35)

            cumulative_time[i] = cumulative_time[i - 1] + step_cost

        total_traj_time = cumulative_time[-1]

        reveal_mask = np.zeros((self.h, self.w), dtype=np.uint8)
        proc = self._build_ffmpeg_process()
        current_traj_idx = 0

        if not self.is_transparent:
            bg_base = np.zeros((self.h, self.w, 3), dtype=np.float32)
            bg_base[:, :] = self.bg_bgr

        render_error = None
        try:
            for frame_idx in range(total_frames):
                is_holding = frame_idx >= draw_frames
                is_in_stroke_phase = frame_idx < stroke_frames
                is_in_fill_phase = not is_in_stroke_phase and not is_holding

                # 1. Update Stroke Trajectory
                if is_in_stroke_phase:
                    progress = frame_idx / float(stroke_frames)
                    target_time = progress * total_traj_time
                    target_traj_idx = int(np.searchsorted(cumulative_time, target_time, side="right"))
                    target_traj_idx = min(num_points - 1, target_traj_idx)
                else:
                    target_traj_idx = num_points - 1

                # Progressively reveal ink for newly reached points
                while current_traj_idx <= target_traj_idx:
                    pt = self.trajectory[current_traj_idx]

                    if pt.draw_ink:
                        r = max(1, int(round(pt.radius)))
                        if not pt.is_jump and current_traj_idx > 0:
                            prev_pt = self.trajectory[current_traj_idx - 1]
                            if prev_pt.draw_ink:
                                cv2.line(
                                    reveal_mask,
                                    (prev_pt.x, prev_pt.y),
                                    (pt.x, pt.y),
                                    255,
                                    thickness=int(round(r * 2)),
                                )
                        cv2.circle(reveal_mask, (pt.x, pt.y), r, 255, -1)

                    current_traj_idx += 1

                # 2. Solid Fill Phase Reveal (Diagonal Brush Sweep)
                if has_fill and (is_in_fill_phase or is_holding):
                    if is_in_fill_phase:
                        fill_prog = (frame_idx - stroke_frames + 1) / float(fill_frames)
                    else:
                        fill_prog = 1.0

                    feather = 40.0
                    sweep_threshold = fill_prog * (self.diag_max + feather * 2) - feather
                    sweep_alpha = np.clip((sweep_threshold - self.diag_coords) / feather, 0.0, 1.0)
                    fill_reveal_vals = (sweep_alpha * 255.0).astype(np.uint8)

                    # Update fill areas
                    fill_indices = self.fill_mask > 0
                    reveal_mask[fill_indices] = np.maximum(
                        reveal_mask[fill_indices],
                        fill_reveal_vals[fill_indices],
                    )

                # 3. 100% Pixel-Perfect Guarantee in final 5 frames of drawing phase
                completion_window = 5
                if not is_holding and frame_idx >= (draw_frames - completion_window):
                    k = frame_idx - (draw_frames - completion_window) + 1
                    blend_factor = k / float(completion_window)
                    # Blend any missed foreground pixels
                    unrevealed = (self.full_mask > 0) & (reveal_mask < 255)
                    reveal_mask[unrevealed] = np.maximum(
                        reveal_mask[unrevealed],
                        (self.full_mask[unrevealed].astype(np.float32) * blend_factor).astype(np.uint8),
                    )
                elif is_holding:
                    # Guarantee exact 100% reveal of all foreground pixels during hold
                    reveal_mask[self.full_mask > 0] = 255

                # 4. Hand Overlay Tracking & Pen-Up Scaling
                active_pt = self.trajectory[min(target_traj_idx, num_points - 1)]

                mask_norm = (reveal_mask.astype(np.float32) / 255.0)

                # Composite canvas
                if self.is_transparent:
                    effective_alpha = self.orig_alpha_norm * mask_norm
                    canvas = np.zeros((self.h, self.w, 4), dtype=np.uint8)
                    # Preserve straight-alpha RGB values, including the light
                    # matte under transparent text pixels. Zeroing RGB where
                    # alpha is zero causes dark chroma halos after VP9 alpha
                    # subsampling and compositing in DaVinci Resolve.
                    canvas[:, :, :3] = self.bgr_image
                    canvas[:, :, 3] = np.clip(effective_alpha * 255.0, 0, 255).astype(np.uint8)
                else:
                    effective_alpha = (self.orig_alpha_norm * mask_norm)[:, :, np.newaxis]
                    blended = self.orig_bgr_float * effective_alpha + bg_base * (1.0 - effective_alpha)
                    canvas = np.clip(blended, 0, 255).astype(np.uint8)

                if self.hand_overlay is not None:
                    is_active = active_pt.draw_ink and not active_pt.is_lifted
                    self.hand_overlay.update_position(
                        active_pt.x,
                        active_pt.y,
                        is_lifted=active_pt.is_lifted,
                        is_active_drawing=is_active,
                    )

                    hand_opacity = 1.0
                    if is_holding and self.hide_hand_on_hold:
                        hold_progress = (frame_idx - draw_frames) / max(1, hold_frames)
                        hand_opacity = max(0.0, 1.0 - hold_progress * 2.5)

                    if hand_opacity > 0:
                        canvas = self.hand_overlay.draw(canvas, opacity=hand_opacity)

                proc.stdin.write(canvas.tobytes())

                if progress_callback:
                    progress_callback(frame_idx + 1, total_frames)

        except Exception as e:
            render_error = e
            if proc.poll() is None:
                proc.kill()
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            stderr_output = proc.stderr.read() if proc.stderr else b""
            proc.wait()
            stderr_text = stderr_output.decode("utf-8", errors="ignore").strip()
            if proc.returncode != 0:
                return_code = proc.returncode
                if return_code > 2**31 - 1:
                    return_code -= 2**32
                detail = f"\nFFmpeg diagnostic: {stderr_text}" if stderr_text else ""
                print(f"[FFmpeg Error]: {stderr_text}", file=sys.stderr)
                raise RuntimeError(
                    f"FFmpeg exited with non-zero code {return_code}.{detail}"
                ) from render_error
            if render_error is not None:
                raise render_error
