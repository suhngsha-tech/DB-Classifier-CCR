"""
Benchmark Dataset Loaders, Preprocessing, and Disjoint Split Protocols (Section 4.1 & 4.2).

Supports all five public Chinese character recognition benchmarks reported in Table 4:
  1) CASIA-HWDB 1.0-1.2 (.gnt binary format, writer-disjoint 80/20 + 10% train-writer val)
  2) ICDAR13            (.gnt binary format, 60 unseen competition writers, 100% held-out test)
  3) Printed Artistic   (image-folder / manifest format, 105 stylized fonts, 100% held-out test)
  4) CTW                (cropped natural-scene character images, street-disjoint 8:1:1 protocol)
  5) CASIA-AHCDB        (Style1/Style2 ancient manuscripts, book-/period-disjoint partitions)

Also includes:
  - Authentic CASIA .gnt binary reader & writer (10-byte header + grayscale bitmap)
  - Section 4.2 preprocessing: 32x32 aspect-preserving normalization, contrast stretching,
    adaptive thresholding binarization, and HOG-orientation skew correction.
"""

import csv
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, uniform_filter
import torch
from torch.utils.data import Dataset


def _otsu_threshold(arr: np.ndarray) -> float:
    """Compute Otsu binarization threshold for a float array in [0, 1]."""
    hist, bin_edges = np.histogram(arr.ravel(), bins=64, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.35
    probs = hist / total
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    cum_w = np.cumsum(probs)
    cum_m = np.cumsum(probs * centers)
    global_m = cum_m[-1]
    denom = cum_w * (1.0 - cum_w)
    valid = denom > 1e-12
    if not np.any(valid):
        return 0.35
    between = np.zeros_like(denom)
    between[valid] = ((global_m * cum_w[valid] - cum_m[valid]) ** 2) / denom[valid]
    return float(centers[int(np.argmax(between))])


def _estimate_hog_skew_deg(binary: np.ndarray, max_skew_deg: float = 12.0) -> float:
    """
    Estimate dominant near-vertical / near-horizontal stroke skew angle using
    gradient orientation histograms (Section 4.2 geometric correction).
    """
    gx = np.zeros_like(binary)
    gy = np.zeros_like(binary)
    gx[:, 1:-1] = binary[:, 2:] - binary[:, :-2]
    gy[1:-1, :] = binary[2:, :] - binary[:-2, :]
    mag = np.hypot(gx, gy)
    mask = mag > 0.1
    if int(mask.sum()) < 16:
        return 0.0
    # Unsigned stroke tangent orientation in [-45, 45) modulo 90 degrees
    ang = (np.rad2deg(np.arctan2(gy[mask], gx[mask])) + 180.0) % 90.0
    ang = np.where(ang > 45.0, ang - 90.0, ang)
    weights = mag[mask]
    # Focus on strokes within +/- max_skew_deg of horizontal/vertical axes
    near_axis = np.abs(ang) <= max_skew_deg
    if int(near_axis.sum()) < 12:
        return 0.0
    skew = float(np.sum(ang[near_axis] * weights[near_axis]) / (np.sum(weights[near_axis]) + 1e-8))
    return float(np.clip(skew, -max_skew_deg, max_skew_deg))


def preprocess_glyph_32x32(
    img_gray: np.ndarray,
    size: int = 32,
    pad: int = 2,
    invert_if_light_bg: bool = True,
    hog_skew_correct: bool = True,
) -> np.ndarray:
    """
    Standardize a raw grayscale Chinese character image into a (size x size) binary
    float32 tensor in {0.0, 1.0} (1.0 = foreground ink stroke, 0.0 = background).

    Pipeline (Section 4.2):
      1) Grayscale normalization & contrast enhancement (percentile min-max stretch),
      2) Adaptive thresholding + Otsu denoising to isolate ink strokes,
      3) Tight bounding-box crop & aspect-preserving scaling to 32x32,
      4) Optional HOG-based geometric skew correction.
    """
    arr = np.asarray(img_gray, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.max() > 1.5:
        arr = arr / 255.0

    # Invert dark-ink-on-white-paper images (e.g., CASIA-HWDB .gnt) to ink=1, bg=0
    if invert_if_light_bg and float(np.median(arr)) > 0.5:
        arr = 1.0 - arr

    # Contrast enhancement (robust 1st-99th percentile stretch)
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    if hi - lo > 1e-4:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

    # Adaptive local threshold blended with global Otsu threshold
    local_mean = uniform_filter(arr, size=max(5, min(arr.shape) // 4))
    otsu_t = _otsu_threshold(arr)
    thr = 0.5 * otsu_t + 0.5 * np.maximum(local_mean, 0.15)
    mask = (arr > thr).astype(np.float32)

    # Tight foreground bounding-box crop & aspect-preserving resize
    ys, xs = np.where(mask > 0.5)
    if len(ys) > 0:
        crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = crop.shape
        target_inner = max(size - 2 * pad, 8)
        scale = target_inner / max(ch, cw)
        new_h = max(1, int(round(ch * scale)))
        new_w = max(1, int(round(cw * scale)))
        crop_img = Image.fromarray((crop * 255.0).astype(np.uint8)).resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        )
        norm = np.zeros((size, size), dtype=np.float32)
        oy = (size - new_h) // 2
        ox = (size - new_w) // 2
        norm[oy:oy + new_h, ox:ox + new_w] = np.asarray(crop_img, dtype=np.float32) / 255.0
    else:
        norm = np.zeros((size, size), dtype=np.float32)

    binary = (norm >= max(0.25, 0.8 * _otsu_threshold(norm))).astype(np.float32)

    if hog_skew_correct:
        skew = _estimate_hog_skew_deg(binary)
        if abs(skew) >= 2.0:
            theta = np.deg2rad(-skew)
            c, s = np.cos(theta), np.sin(theta)
            center = (size - 1) / 2.0
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            offset = np.array([center, center]) - rot @ np.array([center, center])
            warped = affine_transform(norm, rot, offset=offset, order=1, mode="constant", cval=0.0)
            binary = (warped >= 0.35).astype(np.float32)

    return binary


def read_gnt_file(gnt_path: Path) -> List[Tuple[str, np.ndarray]]:
    """
    Read an official CASIA-HWDB / ICDAR13 binary .gnt file.

    Record layout (little-endian):
      - sample_size (uint32, 4 bytes): total byte length of the record (10 + width * height)
      - tag_code    (2 bytes):         GB2312 / GB18030 encoded Chinese character label
      - width       (uint16, 2 bytes): image width in pixels
      - height      (uint16, 2 bytes): image height in pixels
      - bitmap      (width * height uint8 bytes): grayscale pixels (255 = background, 0 = ink)
    """
    records: List[Tuple[str, np.ndarray]] = []
    with open(gnt_path, "rb") as f:
        while True:
            header = f.read(10)
            if len(header) < 10:
                break
            sample_size, tag_bytes, width, height = struct.unpack("<I2sHH", header)
            expected_pixels = width * height
            pixel_bytes = f.read(expected_pixels)
            if len(pixel_bytes) < expected_pixels:
                break
            # Skip any extra trailing padding bytes if sample_size > 10 + w*h
            extra = int(sample_size) - 10 - expected_pixels
            if extra > 0:
                f.read(extra)
            # Decode GB18030/GB2312 label (strip NUL bytes)
            clean_tag = tag_bytes.replace(b"\x00", b"")
            try:
                char = clean_tag.decode("gb18030")
            except UnicodeDecodeError:
                char = clean_tag.decode("gbk", errors="replace")
            img = np.frombuffer(pixel_bytes, dtype=np.uint8).reshape((height, width))
            records.append((char, img))
    return records


def write_gnt_file(gnt_path: Path, samples: Sequence[Tuple[str, np.ndarray]]) -> None:
    """Write (char, uint8_gray_image) samples in standard CASIA-HWDB .gnt binary format."""
    gnt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gnt_path, "wb") as f:
        for char, img in samples:
            img_u8 = np.asarray(img, dtype=np.uint8)
            h, w = img_u8.shape
            tag_bytes = char.encode("gb18030")
            if len(tag_bytes) == 1:
                tag_bytes = tag_bytes + b"\x00"
            elif len(tag_bytes) > 2:
                tag_bytes = tag_bytes[:2]
            sample_size = 10 + w * h
            f.write(struct.pack("<I2sHH", sample_size, tag_bytes, w, h))
            f.write(img_u8.tobytes())


def split_writer_files(
    gnt_files: Sequence[Path],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """
    Deterministically carve a writer-disjoint validation subset from training .gnt writer
    files (Table 4 protocol: 10% of training writers held out for validation).
    """
    files = sorted(Path(p) for p in gnt_files)
    if len(files) < 2:
        return list(files), []
    rng = np.random.default_rng(seed)
    idx = np.arange(len(files))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(files) * val_ratio)))
    val_idx = set(idx[:n_val].tolist())
    train_files = [f for i, f in enumerate(files) if i not in val_idx]
    val_files = [f for i, f in enumerate(files) if i in val_idx]
    return train_files, val_files


class CASIAGNTDataset(Dataset):
    """
    PyTorch Dataset for official CASIA-HWDB 1.0-1.2 & ICDAR13 .gnt files.
    """

    def __init__(
        self,
        gnt_files: Sequence[Path],
        char_to_idx: Optional[Dict[str, int]] = None,
        hog_skew_correct: bool = False,
        max_samples: Optional[int] = None,
    ):
        raw_samples: List[Tuple[str, np.ndarray]] = []
        for gnt in sorted(Path(p) for p in gnt_files):
            raw_samples.extend(read_gnt_file(gnt))
            if max_samples is not None and len(raw_samples) >= max_samples:
                raw_samples = raw_samples[:max_samples]
                break

        if char_to_idx is None:
            vocab = sorted({c for c, _ in raw_samples})
            self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        else:
            self.char_to_idx = dict(char_to_idx)
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}

        self.samples: List[Tuple[int, np.ndarray]] = [
            (self.char_to_idx[c], img) for c, img in raw_samples if c in self.char_to_idx
        ]
        self.hog_skew_correct = hog_skew_correct

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        label, raw_img = self.samples[index]
        glyph = preprocess_glyph_32x32(
            raw_img, size=32, pad=2, invert_if_light_bg=True, hog_skew_correct=self.hog_skew_correct
        )
        return torch.from_numpy(glyph[None, :, :]).float(), label


class ImageFolderCharDataset(Dataset):
    """
    PyTorch Dataset for class-folder or CSV-manifest benchmarks
    (Printed Artistic, cropped CTW characters, CASIA-AHCDB Style1/Style2).

    Directory layout:
      root/<character_label>/*.png|jpg|bmp
    OR CSV manifest with header `path,label`.
    """

    IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        root_or_csv: Path,
        char_to_idx: Optional[Dict[str, int]] = None,
        hog_skew_correct: bool = False,
        max_samples: Optional[int] = None,
    ):
        root_or_csv = Path(root_or_csv)
        items: List[Tuple[Path, str]] = []
        if root_or_csv.is_file() and root_or_csv.suffix.lower() == ".csv":
            base_dir = root_or_csv.parent
            with open(root_or_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    p = Path(row["path"])
                    if not p.is_absolute():
                        p = base_dir / p
                    items.append((p, row["label"].strip()))
        else:
            for class_dir in sorted(p for p in root_or_csv.iterdir() if p.is_dir()):
                label_str = class_dir.name
                for img_p in sorted(class_dir.iterdir()):
                    if img_p.suffix.lower() in self.IMG_EXTS:
                        items.append((img_p, label_str))

        if max_samples is not None:
            items = items[:max_samples]

        if char_to_idx is None:
            vocab = sorted({lbl for _, lbl in items})
            self.char_to_idx = {c: i for i, c in enumerate(vocab)}
        else:
            self.char_to_idx = dict(char_to_idx)
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}
        self.items = [(p, self.char_to_idx[lbl]) for p, lbl in items if lbl in self.char_to_idx]
        self.hog_skew_correct = hog_skew_correct

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.items[index]
        with Image.open(img_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)
        glyph = preprocess_glyph_32x32(
            gray, size=32, pad=2, invert_if_light_bg=True, hog_skew_correct=self.hog_skew_correct
        )
        return torch.from_numpy(glyph[None, :, :]).float(), label
