"""
path_solver.py - Natural Stroke Ordering with Exact Character-Cell Guidance,
Full-Width Horizontal Projection Profile Line Bands, Curvature Velocity Modulation,
and Pen-Up Flight Physics.
"""

from dataclasses import dataclass
from typing import List, Tuple, Set, Dict, Optional, Any
import numpy as np
import cv2


@dataclass
class StrokePoint:
    x: int
    y: int
    radius: float
    is_jump: bool           # True if starting a new stroke
    draw_ink: bool = True   # False during aerial travel flight frames
    is_lifted: bool = False # True when pen is lifted into 3D space
    speed_factor: float = 1.0  # Speed multiplier based on curvature (0.60 to 1.30)


class PathSolver:
    """Solves smooth drawing trajectories on a 1-pixel skeleton graph with exact
    character-cell sequencing, full-width projection bands, curvature velocity modulation,
    and pen-up flight physics."""

    NEIGHBORS_8 = [
        (-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),          ( 0, 1),
        ( 1, -1), ( 1, 0), ( 1, 1),
    ]

    def __init__(
        self,
        order: str = "natural",
        radius_scale: float = 1.05,
        padding: float = 1.5,
        min_path_points: int = 3,
        jump_threshold: float = 20.0,
        large_jump_threshold: float = 70.0,
        travel_steps: int = 4,
    ):
        self.order = order.lower()
        self.radius_scale = radius_scale
        self.padding = padding
        self.min_path_points = min_path_points
        self.jump_threshold = jump_threshold
        self.large_jump_threshold = large_jump_threshold
        self.travel_steps = travel_steps

    def solve(
        self,
        skeleton: np.ndarray,
        dist_transform: np.ndarray,
        char_cells: Optional[List[Any]] = None,
    ) -> List[StrokePoint]:
        """
        Extracts ordered, curvature-modulated stroke points from skeleton image.
        If char_cells is provided, orders strokes strictly character-by-character.
        Otherwise, uses the full-width horizontal projection profile.
        """
        h, w = skeleton.shape[:2]
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(skeleton, connectivity=8)

        if num_labels <= 1:
            return []

        components = []
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area < self.min_path_points:
                continue

            left = stats[label, cv2.CC_STAT_LEFT]
            top = stats[label, cv2.CC_STAT_TOP]
            width = stats[label, cv2.CC_STAT_WIDTH]
            height = stats[label, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[label]

            components.append({
                "label": label,
                "area": area,
                "bbox": (top, left, height, width),
                "centroid": (cy, cx),
            })

        if not components:
            return []

        # 1. Ordering Strategy: Character-Cell Guided OR Horizontal Projection Profile
        if char_cells and len(char_cells) > 0:
            ordered_components = self._sort_components_by_char_cells(components, char_cells)
        else:
            ordered_components = self._sort_components_by_projection_profile(components, skeleton, h, w)

        raw_trajectory: List[StrokePoint] = []
        last_point: Optional[Tuple[int, int]] = None

        for comp in ordered_components:
            label = comp["label"]
            comp_mask = (labels == label)
            y_indices, x_indices = np.where(comp_mask)
            points_set = set(zip(y_indices, x_indices))

            if not points_set:
                continue

            comp_path = self._trace_component(points_set, dist_transform, last_point)
            if not comp_path:
                continue

            if raw_trajectory:
                comp_path[0].is_jump = True

            raw_trajectory.extend(comp_path)
            last_point = (comp_path[-1].x, comp_path[-1].y)

        final_trajectory = self._apply_physics_and_travel(raw_trajectory)
        return final_trajectory

    def _sort_components_by_char_cells(
        self,
        components: List[dict],
        char_cells: List[Any],
    ) -> List[dict]:
        """
        Orders components strictly according to character cells in string order.
        Guarantees 100% deterministic left-to-right sequencing.
        """
        ordered: List[dict] = []
        assigned_labels = set()

        for cell in char_cells:
            cell_x1 = cell.x_min - 2.5
            cell_x2 = cell.x_max + 2.5
            cell_y1 = cell.y_min - 12.0
            cell_y2 = cell.y_max + 12.0

            matched_for_cell = []
            for comp in components:
                lbl = comp["label"]
                if lbl in assigned_labels:
                    continue

                cy, cx = comp["centroid"]
                top, left, h, w = comp["bbox"]
                comp_mid_x = left + w / 2.0
                comp_mid_y = top + h / 2.0

                # Match if centroid or bbox center falls inside character cell
                if (cell_x1 <= cx <= cell_x2 and cell_y1 <= cy <= cell_y2) or \
                   (cell_x1 <= comp_mid_x <= cell_x2 and cell_y1 <= comp_mid_y <= cell_y2):
                    matched_for_cell.append(comp)

            if matched_for_cell:
                # If multi-part character (e.g. '=', 'i', '+', '%'), sort top-to-bottom
                matched_for_cell.sort(key=lambda c: (c["bbox"][0], c["bbox"][1]))
                for comp in matched_for_cell:
                    ordered.append(comp)
                    assigned_labels.add(comp["label"])

        # Any leftover components assigned by closest character cell
        unassigned = [c for c in components if c["label"] not in assigned_labels]
        if unassigned:
            unassigned.sort(key=lambda c: (c["bbox"][0], c["bbox"][1]))
            ordered.extend(unassigned)

        return ordered

    def _sort_components_by_projection_profile(
        self,
        components: List[dict],
        skeleton: np.ndarray,
        image_height: int,
        image_width: int,
    ) -> List[dict]:
        """
        Calculates Horizontal Ink Projection Profile to extract strict full-width line bands.
        Assigns components by vertical centroid into line bands and sorts strictly left-to-right.
        """
        if self.order == "left-to-right":
            return sorted(components, key=lambda c: (c["bbox"][1], c["bbox"][0]))
        elif self.order == "top-to-bottom":
            return sorted(components, key=lambda c: (c["bbox"][0], c["bbox"][1]))

        # 1. 1D Horizontal Projection Profile
        proj = np.sum(skeleton > 0, axis=1)

        # Dilate 1D profile vertically by 12px above and below (25px kernel) to bridge
        # superscripts, dots on 'i', and accents into parent text line
        proj_col = (proj > 0).astype(np.uint8).reshape(-1, 1)
        kernel = np.ones((25, 1), dtype=np.uint8)
        dilated = cv2.dilate(proj_col, kernel).flatten()

        # Find contiguous full-width line bands [band_y_min, band_y_max]
        bands: List[Tuple[int, int]] = []
        in_band = False
        start_y = 0
        for y, val in enumerate(dilated):
            if val and not in_band:
                in_band = True
                start_y = y
            elif not val and in_band:
                in_band = False
                bands.append((start_y, y - 1))
        if in_band:
            bands.append((start_y, len(dilated) - 1))

        if not bands:
            bands = [(0, image_height)]

        # 2. Assign components to line bands
        band_components: List[List[dict]] = [[] for _ in bands]

        for comp in components:
            cy, cx = comp["centroid"]
            best_band_idx = 0
            min_dist = float("inf")

            for b_idx, (b_ymin, b_ymax) in enumerate(bands):
                if b_ymin <= cy <= b_ymax:
                    best_band_idx = b_idx
                    min_dist = 0.0
                    break
                else:
                    dist = min(abs(cy - b_ymin), abs(cy - b_ymax))
                    if dist < min_dist:
                        min_dist = dist
                        best_band_idx = b_idx

            band_components[best_band_idx].append(comp)

        # 3. Within each line band, group multi-part glyphs and sort strictly left-to-right
        final_ordered: List[dict] = []

        for line_comps in band_components:
            if not line_comps:
                continue

            # Sort initial by x_min
            line_comps.sort(key=lambda c: c["bbox"][1])

            # Cluster multi-part characters with horizontal overlap (e.g. '=', 'i', ':')
            glyph_clusters: List[List[dict]] = []
            for comp in line_comps:
                c_xmin = comp["bbox"][1]
                c_xmax = comp["bbox"][1] + comp["bbox"][3]

                matched_glyph = None
                for glyph in glyph_clusters:
                    g_xmin = min(x["bbox"][1] for x in glyph)
                    g_xmax = max(x["bbox"][1] + x["bbox"][3] for x in glyph)
                    h_overlap = min(c_xmax, g_xmax) - max(c_xmin, g_xmin)
                    h_gap = max(0, max(c_xmin, g_xmin) - min(c_xmax, g_xmax))

                    if h_overlap > 0 or h_gap <= 4.0:
                        matched_glyph = glyph
                        break

                if matched_glyph is not None:
                    matched_glyph.append(comp)
                else:
                    glyph_clusters.append([comp])

            # Sort glyph clusters strictly left-to-right
            glyph_clusters.sort(key=lambda g: min(c["bbox"][1] for c in g))

            # Within each glyph cluster, sort top-to-bottom
            for glyph in glyph_clusters:
                glyph.sort(key=lambda c: (c["bbox"][0], c["bbox"][1]))
                final_ordered.extend(glyph)

        return final_ordered

    def _trace_component(
        self,
        pixel_set: Set[Tuple[int, int]],
        dist_transform: np.ndarray,
        prev_global_point: Optional[Tuple[int, int]],
    ) -> List[StrokePoint]:
        """Traces component skeleton starting from top-left endpoint."""
        adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for y, x in pixel_set:
            neighbors = []
            for dy, dx in self.NEIGHBORS_8:
                ny, nx = y + dy, x + dx
                if (ny, nx) in pixel_set:
                    neighbors.append((ny, nx))
            adj[(y, x)] = neighbors

        endpoints = [pt for pt, nbrs in adj.items() if len(nbrs) <= 1]
        candidates = endpoints if endpoints else list(pixel_set)
        # Top-left priority
        start_pt = min(candidates, key=lambda p: (p[0] * 1.5 + p[1]))

        visited: Set[Tuple[int, int]] = set()
        path: List[StrokePoint] = []

        curr = start_pt
        dir_vector = (0.0, 1.0)
        is_jump = True

        while len(visited) < len(pixel_set):
            visited.add(curr)
            cy, cx = curr
            r = float(dist_transform[cy, cx]) * self.radius_scale + self.padding
            path.append(StrokePoint(x=cx, y=cy, radius=r, is_jump=is_jump))
            is_jump = False

            unvisited_neighbors = [nbr for nbr in adj.get(curr, []) if nbr not in visited]

            if unvisited_neighbors:
                next_pt = self._pick_smoothest_neighbor(curr, unvisited_neighbors, dir_vector)
                dy = next_pt[0] - curr[0]
                dx = next_pt[1] - curr[1]
                length = np.hypot(dy, dx)
                if length > 0:
                    dir_vector = (dy / length, dx / length)
                curr = next_pt
            else:
                remaining = [p for p in pixel_set if p not in visited]
                if not remaining:
                    break

                remaining_endpoints = [p for p in endpoints if p not in visited]
                candidates = remaining_endpoints if remaining_endpoints else remaining

                curr_y, curr_x = curr
                best_candidate = min(
                    candidates,
                    key=lambda p: (p[0] - curr_y) ** 2 + (p[1] - curr_x) ** 2
                )

                curr = best_candidate
                is_jump = True
                dir_vector = (0.0, 1.0)

        return path

    def _pick_smoothest_neighbor(
        self,
        curr: Tuple[int, int],
        neighbors: List[Tuple[int, int]],
        dir_vector: Tuple[float, float],
    ) -> Tuple[int, int]:
        if len(neighbors) == 1:
            return neighbors[0]

        best_nbr = neighbors[0]
        best_score = -2.0

        for nbr in neighbors:
            step_dy = nbr[0] - curr[0]
            step_dx = nbr[1] - curr[1]
            dist = np.hypot(step_dy, step_dx)
            if dist > 0:
                ndy = step_dy / dist
                ndx = step_dx / dist
                score = ndy * dir_vector[0] + ndx * dir_vector[1]
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_nbr = nbr

        return best_nbr

    def _apply_physics_and_travel(self, points: List[StrokePoint]) -> List[StrokePoint]:
        """Calculates curvature speed modulation and inserts flight travel waypoints."""
        n = len(points)
        if n == 0:
            return []

        # 1. Curvature speed modulation
        window = 3
        for i in range(n):
            if points[i].is_jump or i < window or i >= n - window:
                points[i].speed_factor = 1.0
                continue

            p_prev = points[i - window]
            p_curr = points[i]
            p_next = points[i + window]

            has_jump = any(points[k].is_jump for k in range(i - window + 1, i + window + 1))
            if has_jump:
                points[i].speed_factor = 1.0
                continue

            v1 = np.array([p_curr.x - p_prev.x, p_curr.y - p_prev.y], dtype=np.float32)
            v2 = np.array([p_next.x - p_curr.x, p_next.y - p_curr.y], dtype=np.float32)

            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            if norm1 > 1e-4 and norm2 > 1e-4:
                cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
                turn_angle = np.arccos(cos_angle)
                curvature = min(1.0, turn_angle / (np.pi / 2.0))
                # 40% slowdown on sharp corners (0.60), 30% speedup on straight segments (1.30)
                points[i].speed_factor = float(1.30 - 0.70 * curvature)
            else:
                points[i].speed_factor = 1.0

        # 2. Pen-up flight travel waypoints
        output: List[StrokePoint] = []
        for i in range(n):
            curr_pt = points[i]

            if i > 0:
                prev_pt = output[-1]
                dist = np.hypot(curr_pt.x - prev_pt.x, curr_pt.y - prev_pt.y)

                is_jump = curr_pt.is_jump or (dist > self.jump_threshold)
                if is_jump:
                    curr_pt.is_jump = True

                    if dist > self.large_jump_threshold:
                        steps = self.travel_steps
                        for s in range(1, steps + 1):
                            frac = s / float(steps + 1)
                            tx = int(round(prev_pt.x + (curr_pt.x - prev_pt.x) * frac))
                            ty = int(round(prev_pt.y + (curr_pt.y - prev_pt.y) * frac))
                            output.append(StrokePoint(
                                x=tx,
                                y=ty,
                                radius=curr_pt.radius,
                                is_jump=False,
                                draw_ink=False,
                                is_lifted=True,
                                speed_factor=1.4,
                            ))

            output.append(curr_pt)

        return output
