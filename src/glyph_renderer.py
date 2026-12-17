"""
Cross-Platform 32x32 Normalized Binary Chinese Glyph Renderer & Augmentation Utility.

Renders standard 32x32 binary glyph images I(x, y) in {0, 1} across multiple writing
styles (KaiTi, Songti, Heiti, FangSong, semi-cursive Xingkai, cursive-like ShuTi,
clerical Lishu, and modern sans-serif YaHei) with optional rotational and elastic
handwriting deformations.

Cross-platform reproducibility:
  1) Automatically loads canonical pre-rendered 32x32 glyphs from
     `data/benchmarks/rendered_glyphs_cache.npz` when present, enabling exact
     bit-for-bit reproduction on Linux, macOS, and Windows without requiring
     proprietary local Chinese fonts.
  2) Falls back transparently to installed system CJK fonts (Windows, Linux, macOS)
     when rendering additional characters outside the cached benchmark vocabulary.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLYPH_CACHE = REPO_ROOT / "data" / "benchmarks" / "rendered_glyphs_cache.npz"

# Candidate font filenames across Windows, Linux, and macOS
FONT_CANDIDATES: Dict[str, List[str]] = {
    "kaiti": [
        r"C:\Windows\Fonts\simkai.ttf",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
    ],
    "songti": [
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ],
    "heiti": [
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ],
    "fangsong": [
        r"C:\Windows\Fonts\simfang.ttf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ],
    "xingkai": [
        r"C:\Windows\Fonts\STXINGKA.TTF",
        r"C:\Windows\Fonts\simkai.ttf",
    ],
    "shuti": [
        r"C:\Windows\Fonts\FZSTK.TTF",
        r"C:\Windows\Fonts\simkai.ttf",
    ],
    "lishu": [
        r"C:\Windows\Fonts\SIMLI.TTF",
        r"C:\Windows\Fonts\simsun.ttc",
    ],
    "yahei": [
        r"C:\Windows\Fonts\msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ],
}

_PRECOMPUTED_CACHE: Optional[Dict[str, np.ndarray]] = None


def _load_precomputed_cache() -> Dict[str, np.ndarray]:
    """Lazily load pre-rendered 32x32 glyph cache from data/benchmarks/ if present."""
    global _PRECOMPUTED_CACHE
    if _PRECOMPUTED_CACHE is not None:
        return _PRECOMPUTED_CACHE
    cache: Dict[str, np.ndarray] = {}
    if DEFAULT_GLYPH_CACHE.exists():
        npz = np.load(str(DEFAULT_GLYPH_CACHE), allow_pickle=False)
        keys = npz["keys"]
        glyphs = npz["glyphs"]  # uint8 (M, 32, 32) in {0, 1}
        for idx, k in enumerate(keys):
            arr = glyphs[idx].astype(np.float32)
            arr.setflags(write=False)
            cache[str(k)] = arr
    _PRECOMPUTED_CACHE = cache
    return cache


def invalidate_precomputed_cache() -> None:
    """Clear in-memory glyph caches (used after exporting updated cache files)."""
    global _PRECOMPUTED_CACHE
    _PRECOMPUTED_CACHE = None
    _render_cached_impl.cache_clear()


@lru_cache(maxsize=32)
def _load_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES.get(style, []):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    for fallback_style in ("kaiti", "songti", "heiti", "yahei"):
        for path in FONT_CANDIDATES.get(fallback_style, []):
            if os.path.exists(path):
                return ImageFont.truetype(path, size=size)
    raise FileNotFoundError(
        f"No CJK TrueType font found for style='{style}', and pre-rendered glyph cache "
        f"was not found at '{DEFAULT_GLYPH_CACHE}'. Install Noto CJK fonts or ensure "
        f"data/benchmarks/rendered_glyphs_cache.npz is present."
    )


def apply_geometric_perturbation(
    glyph: np.ndarray,
    threshold: float = 0.35,
    elastic_alpha: float = 0.0,
    elastic_sigma: float = 4.0,
    rotation_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply optional rotation and elastic handwriting deformation to a 32x32 glyph."""
    out = glyph.astype(np.float32, copy=True)
    size = out.shape[0]
    if abs(rotation_deg) > 1e-3:
        theta = np.deg2rad(rotation_deg)
        c, s = np.cos(theta), np.sin(theta)
        center = (size - 1) / 2.0
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        offset = np.array([center, center]) - rot @ np.array([center, center])
        out = affine_transform(out, rot, offset=offset, order=1, mode="constant", cval=0.0)

    if elastic_alpha > 1e-3:
        if rng is None:
            rng = np.random.default_rng(42)
        dx = gaussian_filter(rng.uniform(-1.0, 1.0, size=(size, size)), sigma=elastic_sigma) * elastic_alpha
        dy = gaussian_filter(rng.uniform(-1.0, 1.0, size=(size, size)), sigma=elastic_sigma) * elastic_alpha
        grid_y, grid_x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        out = map_coordinates(out, [grid_y + dy, grid_x + dx], order=1, mode="constant", cval=0.0)

    return (out >= threshold).astype(np.float32)


def render_glyph_32x32(
    char: str,
    style: str = "kaiti",
    size: int = 32,
    pad: int = 2,
    threshold: float = 0.35,
    elastic_alpha: float = 0.0,
    elastic_sigma: float = 4.0,
    rotation_deg: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    use_precomputed: bool = True,
) -> np.ndarray:
    """
    Render a Chinese character into a normalized (size x size) binary float32 matrix
    I(x, y) in {0.0, 1.0} (1.0 = foreground ink stroke, 0.0 = background).

    Steps mirror Section 3.2.2 and Section 4.2:
      1) Render high-resolution grayscale glyph (or retrieve cached canonical 32x32 glyph),
      2) Tightly crop foreground bounding box and aspect-preserving resize into (size - 2*pad),
      3) Optional rotational and elastic handwriting deformation,
      4) Binarization to {0.0, 1.0}.
    """
    if use_precomputed and size == 32 and pad == 2:
        cache = _load_precomputed_cache()
        cache_key = f"{style}:{char}"
        if cache_key in cache:
            base = cache[cache_key]
            if abs(rotation_deg) <= 1e-3 and elastic_alpha <= 1e-3 and abs(threshold - 0.35) <= 1e-6:
                return base.copy()
            return apply_geometric_perturbation(
                base,
                threshold=threshold,
                elastic_alpha=elastic_alpha,
                elastic_sigma=elastic_sigma,
                rotation_deg=rotation_deg,
                rng=rng,
            )

    canvas_sz = 96
    img = Image.new("L", (canvas_sz, canvas_sz), color=0)
    draw = ImageDraw.Draw(img)
    font = _load_font(style, 72)

    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if w <= 0 or h <= 0:
        for fb in ("songti", "yahei", "heiti"):
            font = _load_font(fb, 72)
            bbox = draw.textbbox((0, 0), char, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if w > 0 and h > 0:
                break

    x0 = (canvas_sz - w) / 2.0 - bbox[0]
    y0 = (canvas_sz - h) / 2.0 - bbox[1]
    draw.text((x0, y0), char, fill=255, font=font)

    arr = np.asarray(img, dtype=np.float32) / 255.0

    # Tight bounding-box crop & aspect-preserving normalization to size x size
    ys, xs = np.where(arr > 0.15)
    if len(ys) > 0:
        crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = crop.shape
        target_inner = max(size - 2 * pad, 8)
        scale = target_inner / max(ch, cw)
        new_h = max(1, int(round(ch * scale)))
        new_w = max(1, int(round(cw * scale)))
        crop_img = Image.fromarray((crop * 255).astype(np.uint8)).resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        )
        out = np.zeros((size, size), dtype=np.float32)
        oy = (size - new_h) // 2
        ox = (size - new_w) // 2
        out[oy:oy + new_h, ox:ox + new_w] = np.asarray(crop_img, dtype=np.float32) / 255.0
    else:
        out = np.zeros((size, size), dtype=np.float32)

    return apply_geometric_perturbation(
        out,
        threshold=threshold,
        elastic_alpha=elastic_alpha,
        elastic_sigma=elastic_sigma,
        rotation_deg=rotation_deg,
        rng=rng,
    )


def render_glyph_cached(char: str, style: str = "kaiti") -> np.ndarray:
    """Cached deterministic 32x32 binary glyph renderer for clean templates."""
    return _render_cached_impl(char, style)


@lru_cache(maxsize=4096)
def _render_cached_impl(char: str, style: str) -> np.ndarray:
    arr = render_glyph_32x32(char, style=style)
    arr.setflags(write=False)
    return arr
