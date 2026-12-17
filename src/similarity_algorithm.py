"""
Corrected Multi-Level Recursive Chinese Character Similarity Algorithm (Algorithm 1).

Implements every stage of the revised Algorithm 1 (Section III.C.2) with all
mathematical and logical flaws fixed:
  1. Explicit recursive termination conditions (d >= d_max, omega_d < theta_omega, or monogram)
     with properly normalized leaf-level similarity return value S_leaf in [0, 1].
  2. Exact HOG feature extraction (sh): 32x32 normalized binary glyph, centered finite-difference
     gradients (Gx, Gy), 8x8-pixel cells (9 unsigned bins in [0, 180)), 16x16-pixel overlapping
     blocks with L2 normalization.
  3. Exact stroke sequence extraction (sp): Zhang-Suen thinning -> 1-pixel skeleton -> endpoint
     (deg=1) and junction (deg>=3) keypoint detection -> directional stroke primitive tracing ->
     canonical top-to-bottom, left-to-right ordering.
  4. Bounded, sign-consistent stroke similarity S_stroke in [0, 1]:
       - Clamped SSIM_+(sh_A, sh_B) = max(0, SSIM(sh_A, sh_B)) in [0, 1]
       - Path-normalized DTW distance converted via S_DTW = exp(-D_DTW) in (0, 1]
       - S_stroke = (1 / (1 + |S_A - S_B|)) * (0.7 * SSIM_+ + 0.3 * S_DTW)
  5. Symmetric, reflexivity-preserving recursive structural similarity S_struct in [0, 1]:
       - Same structure type: optimal injective sub-component alignment via Hungarian matching
         with symmetric position-decay weights bar_omega_{k, pi(k)} = 0.5*(omega_k + omega_{pi(k)}),
         explicit centroid position variance Delta_pos, and component-count ratio K / max(|A|, |B|, 1).
       - Different structure type: 0.3 * Jaccard(C_A, C_B) with zero-denominator protection.
  6. Topological similarity S_topo in [0, 1] via Maximum Weight Matching (Hungarian / Kuhn-Munkres)
     on stroke-relation graphs G_A = (V_A, E_A) and G_B = (V_B, E_B).
  7. Depth-attenuated fusion preserving exact reflexivity sim(A, A) = 1.0, symmetry
     sim(A, B) = sim(B, A), and strict boundedness [0, 1] at every depth d >= 1:
       omega_d = gamma^(d - 1)
       beta_d = beta * omega_d
       alpha_d = alpha * (1 - beta_d) / (1 - beta)
       eta_d = (1 - alpha - beta) * (1 - beta_d) / (1 - beta)
       S = alpha_d * S_stroke + beta_d * S_struct + eta_d * S_topo
     (At root d=1, omega_1 = 1 -> alpha_1 = alpha, beta_1 = beta, eta_1 = 1 - alpha - beta,
      recovering Eq. (1) identically!)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.ids_dictionary import (
    get_structure_and_components,
    is_monogram,
    get_component_set,
    get_canonical_component_centroids,
)
from src.glyph_renderer import render_glyph_cached


@dataclass
class StrokePrimitive:
    """Single stroke primitive traced from the thinned 32x32 skeleton."""
    start: Tuple[float, float] # normalized (y, x) in [0, 1]^2
    end: Tuple[float, float] # normalized (y, x) in [0, 1]^2
    direction: Tuple[float, float] # unit direction vector (dy, dx)
    length: float # normalized arc length in [0, sqrt(2)]
    centroid: Tuple[float, float] # normalized midpoint (y, x)

    def to_vector(self) -> np.ndarray:
        """6-D stroke feature vector p_k = [y_s, x_s, y_e, x_e, d_y, d_x]."""
        return np.array(
            [self.start[0], self.start[1], self.end[0], self.end[1],
             self.direction[0], self.direction[1]],
            dtype=np.float64,
        )


@dataclass
class CharacterFeatures:
    """Precomputed non-recursive glyph descriptors for a character image."""
    char: str
    image: np.ndarray
    hog: np.ndarray # sh: fixed-dimension L2-normalized HOG vector
    skeleton: np.ndarray # 1-pixel Zhang-Suen skeleton
    strokes: List[StrokePrimitive] # sp: ordered stroke sequence
    stroke_vectors: np.ndarray # shape (L, 6)
    stroke_count: int # S_A
    graph_edges: np.ndarray # shape (|E_A|, 5): [cy, cx, dy, dx, length]


@dataclass
class SimilarityBreakdown:
    """Detailed breakdown returned for analysis and debugging."""
    score: float
    s_stroke: float
    s_struct: float
    s_topo: float
    ssim_val: float
    dtw_dist: float
    dtw_sim: float
    terminated_at_leaf: bool
    depth: int
    omega_d: float
    structure_match: bool


# ==============================================================================
# 1. HOG Feature Extraction (Algorithm 1, Line 2 -> sh)
# ==============================================================================

def extract_hog_feature(
    image: np.ndarray,
    cell_size: int = 8,
    block_cells: int = 2,
    num_bins: int = 9,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Extract HOG template vector sh from a 32x32 normalized binary image I(x, y):
      - Centered finite-difference gradients Gx, Gy
      - Magnitude M and unsigned orientation theta in [0, 180)
      - 8x8 pixel cells (4x4 grid) with linear bin interpolation
      - 16x16 pixel blocks (2x2 cells, stride 1 cell -> 3x3=9 blocks) with L2 norm
      - Concatenated fixed-dimension vector (9 * 4 * 9 = 324-D for default params)
    """
    img = image.astype(np.float64)
    h, w = img.shape

    # Centered finite differences with zero padding at boundaries
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:,:-2]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1,:] = img[2:,:] - img[:-2,:]
    gy[0,:] = img[1,:] - img[0,:]
    gy[-1,:] = img[-1,:] - img[-2,:]

    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.rad2deg(np.arctan2(gy, gx))) % 180.0 # unsigned [0, 180)

    n_cy = h // cell_size
    n_cx = w // cell_size
    bin_width = 180.0 / num_bins
    cell_hists = np.zeros((n_cy, n_cx, num_bins), dtype=np.float64)

    for cy in range(n_cy):
        y0, y1 = cy * cell_size, (cy + 1) * cell_size
        for cx in range(n_cx):
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            cm = mag[y0:y1, x0:x1].ravel()
            ca = ang[y0:y1, x0:x1].ravel()
            pos = ca / bin_width
            b0 = np.floor(pos).astype(int) % num_bins
            b1 = (b0 + 1) % num_bins
            w1 = pos - np.floor(pos)
            w0 = 1.0 - w1
            np.add.at(cell_hists[cy, cx], b0, cm * w0)
            np.add.at(cell_hists[cy, cx], b1, cm * w1)

    # 16x16 pixel blocks (2x2 cells) with L2 normalization
    blocks = []
    for by in range(n_cy - block_cells + 1):
        for bx in range(n_cx - block_cells + 1):
            blk = cell_hists[by:by + block_cells, bx:bx + block_cells,:].ravel()
            norm = math.sqrt(float(np.dot(blk, blk)) + eps * eps)
            blocks.append(blk / norm)

    return np.concatenate(blocks, axis=0)


# ==============================================================================
# 2. Zhang-Suen Thinning & Stroke Sequence Extraction (Algorithm 1, Line 3 -> sp)
# ==============================================================================

def zhang_suen_thinning(binary_img: np.ndarray, max_iter: int = 50) -> np.ndarray:
    """
    Pure-NumPy implementation of the classic Zhang-Suen (1984) parallel thinning
    algorithm to extract a one-pixel-wide skeleton from a binary glyph image.
    """
    img = (binary_img > 0.5).astype(np.uint8)
    # Pad by 1 pixel so 3x3 neighborhood slicing has no boundary issues
    pad = np.pad(img, 1, mode="constant", constant_values=0)

    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p1 = pad[1:-1, 1:-1]
            p2 = pad[0:-2, 1:-1]
            p3 = pad[0:-2, 2:]
            p4 = pad[1:-1, 2:]
            p5 = pad[2:, 2:]
            p6 = pad[2:, 1:-1]
            p7 = pad[2:, 0:-2]
            p8 = pad[1:-1, 0:-2]
            p9 = pad[0:-2, 0:-2]

            # B(P1): number of non-zero neighbors
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            # A(P1): number of 0->1 transitions in circular order p2..p9..p2
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (
                    (p1 == 1)
                    & (b >= 2) & (b <= 6)
                    & (a == 1)
                    & ((p2 * p4 * p6) == 0)
                    & ((p4 * p6 * p8) == 0)
                )
            else:
                cond = (
                    (p1 == 1)
                    & (b >= 2) & (b <= 6)
                    & (a == 1)
                    & ((p2 * p4 * p8) == 0)
                    & ((p2 * p6 * p8) == 0)
                )
            if np.any(cond):
                pad[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break

    return pad[1:-1, 1:-1]


_NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _prune_redundant_corners(skel: np.ndarray) -> np.ndarray:
    """
    Remove 8-connected stair/L-corner pixels left by Zhang-Suen thinning whose
    removal preserves local 8-connectivity (eliminates fake 3-pixel triangles
    that falsely create degree-3 junctions along straight/diagonal strokes).
    """
    img = (skel > 0).astype(np.uint8).copy()
    h, w = img.shape
    changed = True
    while changed:
        changed = False
        ys, xs = np.where(img > 0)
        for y, x in zip(ys, xs):
            # Gather 8-neighbors
            nbs = []
            for dy, dx in _NEIGHBORS_8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and img[ny, nx] > 0:
                    nbs.append((ny, nx))
            if len(nbs) != 2:
                continue
            # If the two neighbors are 8-adjacent to each other (L-corner triangle),
            # check that they are 4-connected to (y,x) (i.e., (y,x) is the outer corner)
            (y1, x1), (y2, x2) = nbs
            if max(abs(y1 - y2), abs(x1 - x2)) == 1:
                # Outer corner has Manhattan distance 1 to both neighbors
                if (abs(y - y1) + abs(x - x1) == 1) and (abs(y - y2) + abs(x - x2) == 1):
                    img[y, x] = 0
                    changed = True
    return img


def _segment_endpoint_tangent(path: List[Tuple[int, int]], at_start: bool, lookahead: int = 3) -> np.ndarray:
    """Unit outward tangent vector along a skeleton path at its start or end."""
    if len(path) < 2:
        return np.array([0.0, 1.0], dtype=np.float64)
    k = min(lookahead, len(path) - 1)
    if at_start:
        p0, p1 = path[0], path[k]
    else:
        p0, p1 = path[-1], path[-1 - k]
    vec = np.array([p1[0] - p0[0], p1[1] - p0[1]], dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 1e-8 else np.array([0.0, 1.0], dtype=np.float64)


def _merge_collinear_strokes(paths: List[List[Tuple[int, int]]], cos_thresh: float = 0.65) -> List[List[Tuple[int, int]]]:
    """
    Resolve stroke junctions by directional continuity: merge pairs of skeleton
    segments meeting at a shared junction whose opposite outward tangents align
    (cos angle <= -cos_thresh, i.e., continuing straight through the crossing).
    """
    # Filter tiny 1-pixel spurs attached to longer strokes
    segs = [list(p) for p in paths if len(p) >= 2]
    if not segs:
        segs = [list(p) for p in paths]

    merged = True
    while merged:
        merged = False
        # Build endpoint map: point -> list of (seg_idx, is_start)
        ep_map: Dict[Tuple[int, int], List[Tuple[int, bool]]] = {}
        for idx, seg in enumerate(segs):
            if len(seg) < 2:
                continue
            ep_map.setdefault(seg[0], []).append((idx, True))
            ep_map.setdefault(seg[-1], []).append((idx, False))

        best_pair = None
        best_align = cos_thresh # we look for dot(-t1, t2) > cos_thresh
        for pt, incident in ep_map.items():
            if len(incident) < 2:
                continue
            for a_i in range(len(incident)):
                idx1, start1 = incident[a_i]
                t1 = _segment_endpoint_tangent(segs[idx1], at_start=start1)
                for b_i in range(a_i + 1, len(incident)):
                    idx2, start2 = incident[b_i]
                    if idx1 == idx2:
                        continue
                    t2 = _segment_endpoint_tangent(segs[idx2], at_start=start2)
                    # Outward tangents of two segments continuing straight through pt point oppositely
                    align = float(-np.dot(t1, t2))
                    if align > best_align:
                        best_align = align
                        best_pair = (idx1, start1, idx2, start2)

        if best_pair is not None:
            idx1, start1, idx2, start2 = best_pair
            s1 = list(segs[idx1])
            s2 = list(segs[idx2])
            if start1:
                s1.reverse()
            if not start2:
                s2.reverse()
            combined = s1 + s2[1:]
            new_segs = [seg for k, seg in enumerate(segs) if k not in (idx1, idx2)]
            new_segs.append(combined)
            segs = new_segs
            merged = True

    # Drop very short residual spurs (<=2 px) when substantial strokes exist
    long_segs = [s for s in segs if len(s) >= 3]
    return long_segs if long_segs else segs


def extract_stroke_sequence(skeleton: np.ndarray) -> List[StrokePrimitive]:
    """
    Extract ordered stroke sequence sp = {p_1,..., p_L} from a 1-pixel skeleton:
      1) Prune redundant 8-connected L-corner triangles from Zhang-Suen skeleton.
      2) Detect endpoints (8-degree == 1) and junction pixels (8-degree >= 3).
      3) Trace continuous skeleton segments and resolve junctions by directional
         continuity merging (collinear crossing segments merged into full strokes).
      4) Encode normalized start/end coordinates and principal direction vector.
      5) Order primitives by canonical Chinese writing-order prior (top-to-bottom,
         left-to-right based on stroke starting coordinates).
    """
    clean_skel = _prune_redundant_corners(skeleton)
    h, w = clean_skel.shape
    fg = set(zip(*np.where(clean_skel > 0)))
    if not fg:
        return [StrokePrimitive((0.5, 0.5), (0.5, 0.5), (0.0, 1.0), 0.0, (0.5, 0.5))]

    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for y, x in fg:
        nbs = [(y + dy, x + dx) for dy, dx in _NEIGHBORS_8 if (y + dy, x + dx) in fg]
        adj[(y, x)] = nbs

    keypoints = {pt for pt, nbs in adj.items() if len(nbs) != 2}
    visited_edges = set()
    raw_paths: List[List[Tuple[int, int]]] = []

    def _edge_key(u, v):
        return (u, v) if u <= v else (v, u)

    # Trace segments starting from keypoints (endpoints and junctions)
    for kp in sorted(keypoints):
        for nxt in adj[kp]:
            ek = _edge_key(kp, nxt)
            if ek in visited_edges:
                continue
            path = [kp, nxt]
            visited_edges.add(ek)
            prev, curr = kp, nxt
            while curr not in keypoints:
                cands = [n for n in adj[curr] if n != prev]
                if not cands:
                    break
                nxt2 = cands[0]
                ek2 = _edge_key(curr, nxt2)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt2)
                prev, curr = curr, nxt2
            raw_paths.append(path)

    # Handle any isolated closed loops (all pixels degree 2)
    for pt in sorted(fg):
        for nxt in adj[pt]:
            ek = _edge_key(pt, nxt)
            if ek in visited_edges:
                continue
            path = [pt, nxt]
            visited_edges.add(ek)
            prev, curr = pt, nxt
            while True:
                cands = [n for n in adj[curr] if n != prev and _edge_key(curr, n) not in visited_edges]
                if not cands:
                    break
                nxt2 = cands[0]
                visited_edges.add(_edge_key(curr, nxt2))
                path.append(nxt2)
                prev, curr = curr, nxt2
            raw_paths.append(path)

    # Handle isolated single pixels (degree 0)
    for pt, nbs in adj.items():
        if len(nbs) == 0:
            raw_paths.append([pt])

    # Resolve junctions by directional continuity merging
    merged_paths = _merge_collinear_strokes(raw_paths, cos_thresh=0.65)

    primitives: List[StrokePrimitive] = []
    denom_y = max(h - 1, 1)
    denom_x = max(w - 1, 1)

    for path in merged_paths:
        # Canonicalize stroke orientation so start precedes end (top-to-bottom, left-to-right)
        p0, p1 = path[0], path[-1]
        if (p1[0] + p1[1]) < (p0[0] + p0[1]):
            path = list(reversed(path))
            p0, p1 = path[0], path[-1]

        sy, sx = p0[0] / denom_y, p0[1] / denom_x
        ey, ex = p1[0] / denom_y, p1[1] / denom_x
        dy, dx = ey - sy, ex - sx
        norm = math.hypot(dy, dx)
        if norm > 1e-8:
            dir_y, dir_x = dy / norm, dx / norm
        else:
            dir_y, dir_x = 0.0, 1.0

        # Arc length normalized by image size
        arc = 0.0
        for i in range(1, len(path)):
            arc += math.hypot(
                (path[i][0] - path[i - 1][0]) / denom_y,
                (path[i][1] - path[i - 1][1]) / denom_x,
            )
        cy = float(np.mean([p[0] for p in path])) / denom_y
        cx = float(np.mean([p[1] for p in path])) / denom_x
        primitives.append(StrokePrimitive((sy, sx), (ey, ex), (dir_y, dir_x), arc, (cy, cx)))

    # Canonical writing-order sort: top-to-bottom (bucketed), then left-to-right
    primitives.sort(key=lambda sp: (round(sp.start[0], 1), sp.start[1], sp.end[0], sp.end[1]))
    return primitives


def extract_character_features(char: str, image: np.ndarray) -> CharacterFeatures:
    """Compute HOG feature sh, Zhang-Suen skeleton, stroke sequence sp, and stroke graph G."""
    hog = extract_hog_feature(image)
    skel = zhang_suen_thinning(image)
    strokes = extract_stroke_sequence(skel)
    stroke_vecs = np.stack([s.to_vector() for s in strokes], axis=0)
    # Stroke-relation graph edges: each stroke primitive yields an attributed edge
    # [centroid_y, centroid_x, dir_y, dir_x, length]
    graph_edges = np.array(
        [[s.centroid[0], s.centroid[1], s.direction[0], s.direction[1], s.length] for s in strokes],
        dtype=np.float64,
    )
    return CharacterFeatures(
        char=char,
        image=image,
        hog=hog,
        skeleton=skel,
        strokes=strokes,
        stroke_vectors=stroke_vecs,
        stroke_count=len(strokes),
        graph_edges=graph_edges,
    )


# ==============================================================================
# 3. Pairwise Core Similarities: SSIM, DTW, Stroke, Topological (MWM)
# ==============================================================================

def compute_ssim(sh_a: np.ndarray, sh_b: np.ndarray, c1: float = 1e-4, c2: float = 9e-4) -> float:
    """Equation (3): SSIM on HOG template feature vectors sh_A and sh_B."""
    mu_a = float(np.mean(sh_a))
    mu_b = float(np.mean(sh_b))
    var_a = float(np.var(sh_a))
    var_b = float(np.var(sh_b))
    cov_ab = float(np.mean((sh_a - mu_a) * (sh_b - mu_b)))
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(num / den) if den > 0.0 else 0.0


def compute_normalized_dtw(sp_a: np.ndarray, sp_b: np.ndarray) -> Tuple[float, float]:
    """
    Equation (4) & (5a): Path-normalized Dynamic Time Warping distance D_DTW >= 0
    and bounded similarity S_DTW = exp(-D_DTW) in (0, 1].
    """
    n, m = len(sp_a), len(sp_b)
    if n == 0 and m == 0:
        return 0.0, 1.0
    if n == 0 or m == 0:
        return 10.0, math.exp(-10.0)

    # Pairwise Euclidean cost matrix
    diff = sp_a[:, None,:] - sp_b[None,:,:]
    cost = np.linalg.norm(diff, axis=-1)

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    path_len = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = cost[i - 1, j - 1]
            # Pick minimum predecessor (diag, up, left)
            prev_vals = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
            prev_lens = (path_len[i - 1, j - 1], path_len[i - 1, j], path_len[i, j - 1])
            idx = int(np.argmin(prev_vals))
            dp[i, j] = c + prev_vals[idx]
            path_len[i, j] = prev_lens[idx] + 1

    w_len = max(int(path_len[n, m]), 1)
    d_dtw = float(dp[n, m] / w_len)
    s_dtw = float(math.exp(-d_dtw))
    return d_dtw, s_dtw


def compute_stroke_similarity(fa: CharacterFeatures, fb: CharacterFeatures) -> Tuple[float, float, float, float]:
    """
    Corrected Equation (5): Bounded, sign-consistent stroke similarity in [0, 1].
      S_stroke = (1 / (1 + |S_A - S_B|)) * (0.7 * max(0, SSIM) + 0.3 * exp(-D_DTW))
    """
    ssim_raw = compute_ssim(fa.hog, fb.hog)
    ssim_pos = max(0.0, min(1.0, ssim_raw))
    d_dtw, s_dtw = compute_normalized_dtw(fa.stroke_vectors, fb.stroke_vectors)
    stroke_penalty = 1.0 / (1.0 + abs(fa.stroke_count - fb.stroke_count))
    s_stroke = stroke_penalty * (0.7 * ssim_pos + 0.3 * s_dtw)
    return float(s_stroke), float(ssim_raw), float(d_dtw), float(s_dtw)


def compute_topological_similarity(fa: CharacterFeatures, fb: CharacterFeatures) -> float:
    """
    Equation (10): Topological similarity via Maximum Weight Matching (Hungarian /
    Kuhn-Munkres algorithm) on attributed stroke-relation graphs G_A and G_B.
      S_topo = MWM(G_A, G_B) / max(|E_A|, |E_B|, 1)
    """
    ea, eb = fa.graph_edges, fb.graph_edges
    na, nb = len(ea), len(eb)
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0

    # Pairwise edge affinity in (0, 1]: spatial centroid proximity + orientation & length agreement
    pos_dist = np.linalg.norm(ea[:, None,:2] - eb[None,:,:2], axis=-1)
    dir_cos = np.abs(np.sum(ea[:, None, 2:4] * eb[None,:, 2:4], axis=-1)) # undirected stroke alignment
    dir_cos = np.clip(dir_cos, 0.0, 1.0)
    len_diff = np.abs(ea[:, None, 4] - eb[None,:, 4])

    weight_mat = np.exp(-2.0 * pos_dist) * (0.5 + 0.5 * dir_cos) * np.exp(-len_diff)
    # Maximize total weight using Hungarian algorithm (minimize negative weights)
    row_ind, col_ind = linear_sum_assignment(-weight_mat)
    mwm_score = float(weight_mat[row_ind, col_ind].sum())
    return float(np.clip(mwm_score / max(na, nb, 1), 0.0, 1.0))


# ==============================================================================
# 4. Main Recursive Similarity Calculator (Algorithm 1)
# ==============================================================================

class ChineseCharacterSimilarity:
    """
    Corrected Multi-Level Recursive Chinese Character Similarity Algorithm (Algorithm 1).
    """

    def __init__(
        self,
        alpha: float = 0.4,
        beta: float = 0.5,
        gamma: float = 0.6,
        d_max: int = 5,
        omega_min: float = 0.1,
        default_style: str = "kaiti",
    ):
        assert 0.0 <= alpha <= 1.0 and 0.0 <= beta < 1.0 and (alpha + beta) <= 1.0 + 1e-9, (
            f"Invalid weight coefficients: alpha={alpha}, beta={beta} (require alpha+beta<=1, beta<1)"
        )
        assert 0.0 < gamma <= 1.0, f"Invalid decay factor gamma={gamma}"
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.d_max = d_max
        self.omega_min = omega_min
        self.default_style = default_style
        self._feat_cache: Dict[Tuple[str, str], CharacterFeatures] = {}

    def _get_features(
        self,
        char: str,
        image: Optional[np.ndarray] = None,
        style: Optional[str] = None,
    ) -> CharacterFeatures:
        if image is not None:
            return extract_character_features(char, image)
        st = style or self.default_style
        key = (char, st)
        if key not in self._feat_cache:
            img = render_glyph_cached(char, style=st)
            self._feat_cache[key] = extract_character_features(char, img)
        return self._feat_cache[key]

    @staticmethod
    def _position_weights(k_count: int) -> np.ndarray:
        """Equation (7): omega_k = 2^(K-k) / sum_{m=1}^K 2^(K-m) for k=1..K."""
        if k_count <= 0:
            return np.array([1.0], dtype=np.float64)
        ks = np.arange(1, k_count + 1, dtype=np.float64)
        raw = np.power(2.0, k_count - ks)
        return raw / np.sum(raw)

    def similarity_with_breakdown(
        self,
        char_a: str,
        char_b: str,
        img_a: Optional[np.ndarray] = None,
        img_b: Optional[np.ndarray] = None,
        style_a: Optional[str] = None,
        style_b: Optional[str] = None,
        depth: int = 1,
    ) -> SimilarityBreakdown:
        """
        Execute Algorithm 1 recursively: sim(A, B, gamma, d).

        Guarantees:
          - Boundedness: S in [0, 1]
          - Reflexivity: sim(A, A) == 1.0 (for identical glyph images)
          - Symmetry: sim(A, B) == sim(B, A)
          - Termination: halts whenever d >= d_max, omega_d < omega_min, or monogram
        """
        omega_d = float(self.gamma ** (depth - 1))

        # Step 1: Feature extraction & stroke feature similarity (Lines 8-14)
        fa = self._get_features(char_a, image=img_a, style=style_a)
        fb = self._get_features(char_b, image=img_b, style=style_b)
        s_stroke, ssim_val, dtw_dist, dtw_sim = compute_stroke_similarity(fa, fb)

        # Step 3 (computed before leaf check so leaf case can return exact S_leaf):
        # Topological similarity (Lines 25-28)
        s_topo = compute_topological_similarity(fa, fb)

        # Base / leaf similarity (renormalized non-recursive cues in [0, 1])
        non_struct_sum = 1.0 - self.beta
        eta = max(0.0, 1.0 - self.alpha - self.beta)
        s_leaf = (self.alpha * s_stroke + eta * s_topo) / non_struct_sum

        # Explicit Recursive Termination Guard (Lines 1-7 / Key Definition 3)
        stype_a, parts_a = get_structure_and_components(char_a)
        stype_b, parts_b = get_structure_and_components(char_b)
        is_leaf = (
            depth >= self.d_max
            or omega_d < self.omega_min
            or is_monogram(char_a)
            or is_monogram(char_b)
        )
        if is_leaf:
            return SimilarityBreakdown(
                score=float(np.clip(s_leaf, 0.0, 1.0)),
                s_stroke=s_stroke,
                s_struct=s_leaf,
                s_topo=s_topo,
                ssim_val=ssim_val,
                dtw_dist=dtw_dist,
                dtw_sim=dtw_sim,
                terminated_at_leaf=True,
                depth=depth,
                omega_d=omega_d,
                structure_match=(stype_a == stype_b),
            )

        # Step 2: Structural similarity calculation (Lines 15-24)
        if stype_a == stype_b and len(parts_a) > 0 and len(parts_b) > 0:
            na, nb = len(parts_a), len(parts_b)
            k_min = min(na, nb)
            k_max = max(na, nb, 1)

            # Pairwise recursive child similarities
            sim_mat = np.zeros((na, nb), dtype=np.float64)
            for i, ca in enumerate(parts_a):
                for j, cb in enumerate(parts_b):
                    sim_mat[i, j] = self.similarity(
                        ca, cb, style_a=style_a, style_b=style_b, depth=depth + 1
                    )

            # Symmetric position-decay weights: bar_omega_{i,j} = 0.5 * (w_A[i] + w_B[j])
            wa = self._position_weights(na)
            wb = self._position_weights(nb)
            w_sym = 0.5 * (wa[:, None] + wb[None,:])

            # Canonical normalized centroids and pairwise Euclidean position distance
            cents_a = get_canonical_component_centroids(stype_a, na)
            cents_b = get_canonical_component_centroids(stype_b, nb)
            pos_dist = np.zeros((na, nb), dtype=np.float64)
            for i in range(na):
                for j in range(nb):
                    pos_dist[i, j] = math.hypot(
                        cents_a[i][0] - cents_b[j][0],
                        cents_a[i][1] - cents_b[j][1],
                    )

            # Optimal injective sub-component alignment via Hungarian algorithm
            # Incorporating spatial proximity exp(-pos_dist) resolves ties on repeated
            # radicals (e.g., 林=木+木, 森=木+木+木) so identical twins align at Delta_pos=0.
            row_ind, col_ind = linear_sum_assignment(-(sim_mat * w_sym * np.exp(-pos_dist)))
            matched_weights = w_sym[row_ind, col_ind]
            w_norm = float(np.sum(matched_weights))
            align_score = (
                float(np.sum(sim_mat[row_ind, col_ind] * matched_weights) / w_norm)
                if w_norm > 0.0 else 0.0
            )

            # Component position variance Delta_pos across matched pairs
            delta_pos = float(np.mean(pos_dist[row_ind, col_ind])) if len(row_ind) > 0 else 0.0

            s_struct = (k_min / k_max) * align_score * math.exp(-delta_pos)
            structure_match = True
        else:
            # Different structure types -> Jaccard over recursive component sets (Eq. 9)
            set_a = get_component_set(char_a)
            set_b = get_component_set(char_b)
            union_sz = max(len(set_a | set_b), 1)
            jaccard = len(set_a & set_b) / union_sz
            s_struct = 0.3 * jaccard
            structure_match = False

        # Step 4: Depth-attenuated fusion (Lines 29-31)
        # beta_d = beta * omega_d; at d=1, omega_1=1 -> exact Eq. (1) weights (alpha, beta, 1-alpha-beta)
        beta_d = self.beta * omega_d
        scale_non_struct = (1.0 - beta_d) / non_struct_sum
        alpha_d = self.alpha * scale_non_struct
        eta_d = eta * scale_non_struct

        score = alpha_d * s_stroke + beta_d * s_struct + eta_d * s_topo
        return SimilarityBreakdown(
            score=float(np.clip(score, 0.0, 1.0)),
            s_stroke=s_stroke,
            s_struct=float(s_struct),
            s_topo=s_topo,
            ssim_val=ssim_val,
            dtw_dist=dtw_dist,
            dtw_sim=dtw_sim,
            terminated_at_leaf=False,
            depth=depth,
            omega_d=omega_d,
            structure_match=structure_match,
        )

    def similarity(
        self,
        char_a: str,
        char_b: str,
        img_a: Optional[np.ndarray] = None,
        img_b: Optional[np.ndarray] = None,
        style_a: Optional[str] = None,
        style_b: Optional[str] = None,
        depth: int = 1,
    ) -> float:
        return self.similarity_with_breakdown(
            char_a, char_b, img_a=img_a, img_b=img_b,
            style_a=style_a, style_b=style_b, depth=depth
        ).score
