"""
Controlled GPU Inference & SGB Computational Overhead Benchmark.

Measures exact parameter counts, memory footprint, and CUDA-synchronized inference
latency across:
  - Model variants: Only ResNet-50, +SE (FLB), +SGB (GPU precomputed lookup + Top-5), +DWA
  - Batch sizes: B = 1 (single-character online), 32, 64, 256 (batch throughput)
  - Precision: FP32 (standard) and FP16 (AMP)
  - SGB breakdown:
      (1) GPU Precomputed Class-Similarity Matrix Lookup + W_s Projection + Top-5 Reranking
      (2) On-the-Fly CPU Recursive Algorithm 1 Refinement over Top-5 Candidates (cached templates)
      (3) Naive Unoptimized All-Class (C=3,755) Recursive Similarity Extrapolation (why Top-K is vital)
      (4) DWA (Dynamic Weight Adjustment): strictly training-only (0.00 ms inference overhead)

Saves complete JSON benchmark report to: results/inference_overhead_benchmark.json
"""

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import os
import time
import numpy as np
import torch

from src.db_classifier import DBClassifier, count_parameters
from src.similarity_algorithm import ChineseCharacterSimilarity


def benchmark_gpu_model(
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    warmup: int = 50,
    iters: int = 200,
    use_fp16: bool = False,
):
    """Measure CUDA-synchronized per-batch and per-character latency (mean +/- std in ms)."""
    model.eval()
    x = torch.randn(batch_size, 1, 32, 32, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.cuda.amp.autocast(enabled=use_fp16):
                _ = model(x)
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.cuda.amp.autocast(enabled=use_fp16):
                _ = model(x)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))

    arr = np.array(times_ms, dtype=np.float64)
    per_char = arr / batch_size
    return {
        "batch_size": batch_size,
        "precision": "FP16" if use_fp16 else "FP32",
        "batch_mean_ms": round(float(np.mean(arr)), 4),
        "batch_std_ms": round(float(np.std(arr)), 4),
        "per_char_mean_ms": round(float(np.mean(per_char)), 4),
        "per_char_std_ms": round(float(np.std(per_char)), 4),
        "throughput_chars_per_sec": round(float(1000.0 / np.mean(per_char)), 1),
    }


def benchmark_sgb_cpu_topk(topk: int = 5, repeats: int = 40):
    """
    Measure exact CPU time of running Algorithm 1 on-the-fly for a query glyph against
    Top-K (K=5) candidate classes whose template descriptors (HOG/skeleton/stroke graph)
    are cached in memory, plus single-query feature extraction time.
    """
    calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)
    query_chars = ["晴", "体", "椅", "旱", "问", "国", "晶", "懿"]
    candidates = {
        "晴": ["睛", "请", "清", "情", "精"],
        "体": ["休", "做", "住", "他", "仿"],
        "椅": ["倚", "机", "材", "村", "析"],
        "旱": ["早", "草", "音", "古", "昌"],
        "问": ["间", "闷", "闻", "闪", "闲"],
        "国": ["团", "因", "困", "固", "圆"],
        "晶": ["品", "森", "淼", "昌", "日"],
        "懿": ["壹", "恣", "赢", "赣", "意"],
    }

    # Pre-cache candidate class template features (done once offline before deployment)
    for ch in query_chars:
        calc._get_features(ch)
        for cand in candidates[ch]:
            calc._get_features(cand)

    # 1) Measure single-query online feature extraction (HOG + Zhang-Suen + stroke seq)
    from src.glyph_renderer import render_glyph_cached
    from src.similarity_algorithm import extract_character_features
    feat_times = []
    for _ in range(repeats):
        for ch in query_chars:
            img = render_glyph_cached(ch)
            t0 = time.perf_counter()
            _ = extract_character_features(ch, img)
            feat_times.append((time.perf_counter() - t0) * 1000.0)

    # 2) Measure recursive Algorithm 1 scoring against Top-K=5 cached candidates
    topk_times = []
    pair_times = []
    for _ in range(repeats):
        for ch in query_chars:
            t0 = time.perf_counter()
            for cand in candidates[ch][:topk]:
                tp0 = time.perf_counter()
                _ = calc.similarity(ch, cand)
                pair_times.append((time.perf_counter() - tp0) * 1000.0)
            topk_times.append((time.perf_counter() - t0) * 1000.0)

    mean_feat = float(np.mean(feat_times))
    mean_topk = float(np.mean(topk_times))
    mean_pair = float(np.mean(pair_times))
    return {
        "topk": topk,
        "query_feature_extraction_ms": round(mean_feat, 3),
        "query_feature_extraction_std_ms": round(float(np.std(feat_times)), 3),
        "topk_cached_recursive_scoring_ms": round(mean_topk, 3),
        "topk_cached_recursive_scoring_std_ms": round(float(np.std(topk_times)), 3),
        "total_online_cpu_topk_ms": round(mean_feat + mean_topk, 3),
        "mean_single_pair_ms": round(mean_pair, 4),
        "naive_all_3755_classes_extrapolated_ms": round(mean_feat + mean_pair * 3755, 1),
    }


def main():
    assert torch.cuda.is_available(), "CUDA GPU required for GPU benchmark!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)

    print(f"=== GPU Inference & SGB Overhead Benchmark ===")
    print(f"GPU: {gpu_name} ({vram_gb} GB) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

    num_classes = 3755
    variants = {
        "Only_ResNet50": DBClassifier(num_classes=num_classes, mode="resnet50").to(device),
        "ResNet50_SE_MS": DBClassifier(num_classes=num_classes, mode="resnet50_se", embed_dim=256).to(device),
        "DB_Classifier_SGB": DBClassifier(num_classes=num_classes, mode="db_full", embed_dim=256, sgb_proj_dim=64, topk=5).to(device),
    }

    param_summary = {}
    for name, mdl in variants.items():
        n_params = count_parameters(mdl)
        param_summary[name] = {
            "params_exact": n_params,
            "params_M": round(n_params / 1e6, 2),
        }
        print(f" {name:20s}: {n_params/1e6:.2f}M params ({n_params:,})")

    # Benchmark across batch sizes [1, 32, 64, 256] in FP32 and [1, 256] in FP16
    gpu_results = {}
    for name, mdl in variants.items():
        gpu_results[name] = {"FP32": {}, "FP16": {}}
        for bs in (1, 32, 64, 256):
            res = benchmark_gpu_model(mdl, bs, device, warmup=40, iters=200, use_fp16=False)
            gpu_results[name]["FP32"][str(bs)] = res
        for bs in (1, 256):
            res16 = benchmark_gpu_model(mdl, bs, device, warmup=40, iters=200, use_fp16=True)
            gpu_results[name]["FP16"][str(bs)] = res16

    # Compute exact SGB GPU overhead (DB_Classifier_SGB minus ResNet50_SE_MS)
    sgb_gpu_overhead = {}
    for bs in ("1", "32", "64", "256"):
        t_flb = gpu_results["ResNet50_SE_MS"]["FP32"][bs]["per_char_mean_ms"]
        t_full = gpu_results["DB_Classifier_SGB"]["FP32"][bs]["per_char_mean_ms"]
        delta = t_full - t_flb
        pct = (delta / t_flb * 100.0) if t_flb > 0 else 0.0
        sgb_gpu_overhead[f"bs_{bs}"] = {
            "flb_per_char_ms": round(t_flb, 4),
            "full_db_per_char_ms": round(t_full, 4),
            "sgb_gpu_delta_ms": round(delta, 4),
            "sgb_gpu_delta_pct": round(pct, 2),
        }

    # Measure peak GPU memory for DB_Classifier_SGB at BS=1 and BS=256 (FP32)
    mem_stats = {}
    for bs in (1, 256):
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = variants["DB_Classifier_SGB"](torch.randn(bs, 1, 32, 32, device=device))
        torch.cuda.synchronize()
        mem_stats[f"bs_{bs}_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)

    # Benchmark CPU on-the-fly Top-5 Algorithm 1 scoring overhead
    sgb_cpu_stats = benchmark_sgb_cpu_topk(topk=5, repeats=30)

    # Offline S_mat memory footprint (3755 x 3755 float32 / float16)
    s_mat_fp32_mb = round((num_classes * num_classes * 4) / (1024 ** 2), 2)
    s_mat_fp16_mb = round((num_classes * num_classes * 2) / (1024 ** 2), 2)

    report = {
        "environment": {
            "gpu": gpu_name,
            "vram_gb": vram_gb,
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "input_shape": "1x32x32",
            "num_classes": num_classes,
            "warmup_iters": 40,
            "timed_iters": 200,
        },
        "parameters": param_summary,
        "gpu_latency": gpu_results,
        "sgb_gpu_lookup_overhead_fp32": sgb_gpu_overhead,
        "sgb_cpu_onthefly_topk_overhead": sgb_cpu_stats,
        "dwa_inference_overhead_ms": 0.0,
        "memory_mb": {
            **mem_stats,
            "sim_matrix_3755x3755_fp32_mb": s_mat_fp32_mb,
            "sim_matrix_3755x3755_fp16_mb": s_mat_fp16_mb,
        },
    }

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "inference_overhead_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n--- FP32 Per-Character Latency (ms, CUDA-synchronized) ---")
    for name in variants:
        r1 = gpu_results[name]["FP32"]["1"]
        r32 = gpu_results[name]["FP32"]["32"]
        r256 = gpu_results[name]["FP32"]["256"]
        print(
            f" {name:20s}: BS=1: {r1['per_char_mean_ms']:.3f} +/- {r1['per_char_std_ms']:.3f} ms | "
            f"BS=32: {r32['per_char_mean_ms']:.4f} ms | BS=256: {r256['per_char_mean_ms']:.4f} ms "
            f"({r256['throughput_chars_per_sec']:.0f} chars/s)"
        )

    print("\n--- SGB Inference Overhead Breakdown ---")
    o1 = sgb_gpu_overhead["bs_1"]
    o256 = sgb_gpu_overhead["bs_256"]
    print(f" [GPU Offline S_mat Lookup + Top-5 Rerank] BS=1: +{o1['sgb_gpu_delta_ms']:.3f} ms ({o1['sgb_gpu_delta_pct']:+.2f}%)")
    print(f" [GPU Offline S_mat Lookup + Top-5 Rerank] BS=256: +{o256['sgb_gpu_delta_ms']:.4f} ms ({o256['sgb_gpu_delta_pct']:+.2f}%)")
    print(f" [CPU On-the-Fly Top-5 Recursive Alg. 1] Feat: {sgb_cpu_stats['query_feature_extraction_ms']:.2f} ms + "
          f"Top-5 Scoring: {sgb_cpu_stats['topk_cached_recursive_scoring_ms']:.2f} ms = "
          f"{sgb_cpu_stats['total_online_cpu_topk_ms']:.2f} ms/char")
    print(f" [Naive All-3755 On-the-Fly Extrapolated] ~{sgb_cpu_stats['naive_all_3755_classes_extrapolated_ms']:.1f} ms/char")
    print(f" [DWA Training-Only Weighting] 0.000 ms (0.0%)")
    print(f" [Offline S_mat (3755x3755) Memory] {s_mat_fp32_mb} MB (FP32) / {s_mat_fp16_mb} MB (FP16)")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
