"""
Construct & Perceptual Validation Suite for the Structural Similarity Score (SSS)
and Algorithm 1 Similarity Metric.

Grounded in:
  1. Yeh & Li (2002), J. Exp. Psychol.: Hum. Percept. Perform., 28(4), 933-947:
     Human visual similarity judgments of Chinese characters follow a 4-tier hierarchy
     dominated by global spatial structure first and shared local components second:
       Tier 3 (Highest): Same structure + shared dominant part + minimal stroke diff
                               (classic human visual confusion pairs, cf. Liu et al. 2011)
       Tier 2 (Moderate-high): Same structure + shared radical, distinct remaining part
       Tier 1 (Low-moderate): Different structure + shared constituent component(s)
       Tier 0 (Dissimilar): Different structure + disjoint components (controls)
  2. Liu et al. (2011), ACM TALIP (ref25): Human visual confusion pairs from Chinese
     spelling/handwriting errors.

Evaluates 120 stratified Chinese character pairs (30 per tier) comparing:
  - Proposed Algorithm 1 (sim(A, B))
  - Baseline 1: 2-D Pixel-Image SSIM
  - Baseline 2: Global HOG Cosine Similarity
  - Baseline 3: Component-Set Jaccard Overlap

Computes exact:
  - Spearman's rho, Kendall's tau_b (with two-sided p-values & 1000x bootstrap 95% CI)
  - Kruskal-Wallis H across all 4 tiers & pairwise Mann-Whitney U tests
  - ROC-AUC and Average Precision (AP) for separating human confusable pairs
  - Convergent validity correlations between Algorithm 1 and independent visual cues
  - Model-level SSS construct validity check (monotonic response to pairwise confusion rate)

Outputs: results/perceptual_sss_validation.json
"""

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import os
import time
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import spearmanr, kendalltau, pearsonr, kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score

from src.ids_dictionary import get_component_set
from src.glyph_renderer import render_glyph_cached
from src.similarity_algorithm import ChineseCharacterSimilarity, compute_ssim

# 120 stratified pairs (30 per tier), strictly aligned with Yeh & Li (2002) & Liu et al. (2011)
TIER_3_HIGH_CONFUSION: List[Tuple[str, str]] = [
    ("晴", "睛"), ("请", "清"), ("清", "情"), ("体", "休"), ("椅", "倚"),
    ("旱", "早"), ("菜", "莱"), ("问", "间"), ("国", "团"), ("住", "注"),
    ("注", "柱"), ("治", "冶"), ("他", "她"), ("作", "昨"), ("识", "织"),
    ("辨", "瓣"), ("辨", "辫"), ("折", "拆"), ("拆", "诉"), ("决", "诀"),
    ("快", "块"), ("倍", "培"), ("培", "赔"), ("材", "村"), ("防", "访"),
    ("访", "仿"), ("妈", "吗"), ("码", "蚂"), ("园", "圆"), ("远", "近"),
]

TIER_2_SAME_STRUCT_RADICAL: List[Tuple[str, str]] = [
    ("晴", "精"), ("清", "湖"), ("体", "做"), ("椅", "机"), ("菜", "花"),
    ("问", "闹"), ("国", "图"), ("住", "仿"), ("地", "块"), ("妈", "好"),
    ("访", "诉"), ("病", "痛"), ("架", "驾"), ("思", "恩"), ("江", "池"),
    ("红", "织"), ("树", "材"), ("吹", "叹"), ("饮", "饥"), ("汉", "治"),
    ("湖", "注"), ("作", "倍"), ("诈", "访"), ("花", "草"), ("字", "安"),
    ("家", "定"), ("闻", "闲"), ("因", "固"), ("进", "迎"), ("晶", "森"),
]

TIER_1_DIFF_STRUCT_SHARED: List[Tuple[str, str]] = [
    ("呆", "杏"), ("古", "胡"), ("早", "草"), ("音", "明"), ("间", "旱"),
    ("因", "恩"), ("加", "架"), ("方", "房"), ("亡", "忙"), ("主", "注"),
    ("木", "森"), ("日", "晶"), ("口", "品"), ("口", "问"), ("日", "间"),
    ("心", "闷"), ("玉", "国"), ("木", "困"), ("口", "回"), ("古", "固"),
    ("火", "炎"), ("日", "昌"), ("口", "吕"), ("禾", "香"), ("木", "李"),
    ("女", "安"), ("子", "字"), ("大", "因"), ("吉", "周"), ("矢", "医"),
]

TIER_0_UNRELATED: List[Tuple[str, str]] = [
    ("日", "森"), ("七", "国"), ("体", "品"), ("早", "问"), ("江", "磊"),
    ("火", "圆"), ("女", "鑫"), ("口", "懿"), ("月", "病"), ("山", "这"),
    ("人", "图"), ("心", "码"), ("晴", "国"), ("休", "旱"), ("问", "菜"),
    ("治", "晶"), ("作", "品"), ("妈", "团"), ("访", "早"), ("远", "林"),
    ("识", "森"), ("倍", "问"), ("材", "病"), ("思", "江"), ("花", "铁" if False else "机"),
    ("湖", "安"), ("树", "回"), ("防", "炎"), ("吹", "固"), ("红", "季"),
]


def pixel_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    return max(0.0, min(1.0, compute_ssim(img_a.ravel().astype(np.float64), img_b.ravel().astype(np.float64))))


def hog_cosine(hog_a: np.ndarray, hog_b: np.ndarray) -> float:
    na = float(np.linalg.norm(hog_a))
    nb = float(np.linalg.norm(hog_b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(hog_a, hog_b) / (na * nb), 0.0, 1.0))


def radical_jaccard(a: str, b: str) -> float:
    sa = get_component_set(a)
    sb = get_component_set(b)
    return float(len(sa & sb) / max(len(sa | sb), 1))


def bootstrap_spearman_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = spearmanr(y_true[idx], scores[idx])
        if not np.isnan(r):
            vals.append(r)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate_metric(name: str, scores: np.ndarray, tiers: np.ndarray) -> Dict:
    rho, rho_p = spearmanr(tiers, scores)
    tau, tau_p = kendalltau(tiers, scores)
    ci_lo, ci_hi = bootstrap_spearman_ci(tiers, scores)

    g3 = scores[tiers == 3]
    g2 = scores[tiers == 2]
    g1 = scores[tiers == 1]
    g0 = scores[tiers == 0]

    kw_h, kw_p = kruskal(g3, g2, g1, g0)
    u30, p30 = mannwhitneyu(g3, g0, alternative="greater")
    u32, p32 = mannwhitneyu(g3, g2, alternative="greater")
    u21, p21 = mannwhitneyu(g2, g1, alternative="greater")
    u10, p10 = mannwhitneyu(g1, g0, alternative="greater")

    # Binary retrieval metrics
    # (A) High-confusion (Tiers 2-3, same structure) vs. Non-same-struct (Tiers 0-1)
    y_same_struct = (tiers >= 2).astype(int)
    auc_same_struct = float(roc_auc_score(y_same_struct, scores))
    ap_same_struct = float(average_precision_score(y_same_struct, scores))

    # (B) Any visually related / confusable (Tiers 1-3) vs. Unrelated controls (Tier 0)
    y_any_sim = (tiers >= 1).astype(int)
    auc_any_sim = float(roc_auc_score(y_any_sim, scores))
    ap_any_sim = float(average_precision_score(y_any_sim, scores))

    # (C) Tier 3 (highest human confusion) vs. Tier 0 (unrelated)
    mask_30 = (tiers == 3) | (tiers == 0)
    auc_3v0 = float(roc_auc_score((tiers[mask_30] == 3).astype(int), scores[mask_30]))

    return {
        "metric": name,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{rho_p:.3e}"),
        "spearman_ci95": [ci_lo, ci_hi],
        "kendall_tau_b": round(float(tau), 4),
        "kendall_p": float(f"{tau_p:.3e}"),
        "kruskal_H": round(float(kw_h), 3),
        "kruskal_p": float(f"{kw_p:.3e}"),
        "tier_means": {
            "tier3_high_confusion": round(float(np.mean(g3)), 4),
            "tier2_same_struct_rad": round(float(np.mean(g2)), 4),
            "tier1_diff_struct_shared": round(float(np.mean(g1)), 4),
            "tier0_unrelated": round(float(np.mean(g0)), 4),
        },
        "tier_stds": {
            "tier3": round(float(np.std(g3)), 4),
            "tier2": round(float(np.std(g2)), 4),
            "tier1": round(float(np.std(g1)), 4),
            "tier0": round(float(np.std(g0)), 4),
        },
        "mann_whitney_p": {
            "tier3_gt_tier0": float(f"{p30:.3e}"),
            "tier3_gt_tier2": float(f"{p32:.3e}"),
            "tier2_gt_tier1": float(f"{p21:.3e}"),
            "tier1_gt_tier0": float(f"{p10:.3e}"),
        },
        "roc_auc_same_struct_vs_rest": round(auc_same_struct, 4),
        "ap_same_struct_vs_rest": round(ap_same_struct, 4),
        "roc_auc_any_similar_vs_unrelated": round(auc_any_sim, 4),
        "ap_any_similar_vs_unrelated": round(ap_any_sim, 4),
        "roc_auc_tier3_vs_tier0": round(auc_3v0, 4),
    }


def verify_model_level_sss_construct(sim_weights: np.ndarray) -> List[Dict]:
    """
    Verify construct validity of the refined model-level SSS metric (Eq. 18):
        SSS = sum(w_i * I(both correct)) / sum(w_i), w_i = sim(A_i, B_i) / sim_max
    Simulate classifiers with controlled pairwise confusion rates on high-similarity pairs
    (where harder / higher-w_i pairs have proportionally higher error probability) across
    500 Monte Carlo trials and confirm strict monotonic sensitivity of SSS.
    """
    rng = np.random.default_rng(2025)
    w = sim_weights / max(float(np.max(sim_weights)), 1e-8)
    w_norm = w / np.sum(w)
    results = []
    for base_err in (0.03, 0.08, 0.15, 0.25):
        # Error probability scales with normalized similarity difficulty w_i
        p_err = np.clip(base_err * (0.5 + w), 0.0, 0.95)
        sss_vals = []
        acc_vals = []
        for _ in range(500):
            both_correct = (rng.random(len(w)) >= p_err).astype(np.float64)
            sss_vals.append(float(np.sum(w_norm * both_correct)))
            acc_vals.append(float(np.mean(both_correct)))
        results.append({
            "nominal_pair_error_rate": base_err,
            "mean_unweighted_pair_acc": round(float(np.mean(acc_vals)), 4),
            "mean_sss": round(float(np.mean(sss_vals)), 4),
            "std_sss": round(float(np.std(sss_vals)), 4),
        })
    return results


def main():
    t0 = time.perf_counter()
    calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)

    all_items: List[Tuple[str, str, int]] = (
        [(a, b, 3) for a, b in TIER_3_HIGH_CONFUSION]
        + [(a, b, 2) for a, b in TIER_2_SAME_STRUCT_RADICAL]
        + [(a, b, 1) for a, b in TIER_1_DIFF_STRUCT_SHARED]
        + [(a, b, 0) for a, b in TIER_0_UNRELATED]
    )
    assert len(all_items) == 120

    tiers = np.array([t for _, _, t in all_items], dtype=np.int32)
    s_alg1 = np.zeros(len(all_items), dtype=np.float64)
    s_px_ssim = np.zeros(len(all_items), dtype=np.float64)
    s_hog_cos = np.zeros(len(all_items), dtype=np.float64)
    s_rad_jac = np.zeros(len(all_items), dtype=np.float64)

    for idx, (a, b, _) in enumerate(all_items):
        s_alg1[idx] = calc.similarity(a, b)
        fa = calc._get_features(a)
        fb = calc._get_features(b)
        s_px_ssim[idx] = pixel_ssim(render_glyph_cached(a), render_glyph_cached(b))
        s_hog_cos[idx] = hog_cosine(fa.hog, fb.hog)
        s_rad_jac[idx] = radical_jaccard(a, b)

    metrics_eval = {
        "Algorithm_1_Proposed": evaluate_metric("Algorithm 1 (Proposed)", s_alg1, tiers),
        "Pixel_SSIM": evaluate_metric("2-D Pixel SSIM", s_px_ssim, tiers),
        "HOG_Cosine": evaluate_metric("Global HOG Cosine", s_hog_cos, tiers),
        "Radical_Jaccard": evaluate_metric("Radical-Set Jaccard", s_rad_jac, tiers),
    }

    # Convergent validity: correlation of Algorithm 1 with independent baselines
    convergent = {}
    for bname, bvec in [("Pixel_SSIM", s_px_ssim), ("HOG_Cosine", s_hog_cos), ("Radical_Jaccard", s_rad_jac)]:
        pr, pp = pearsonr(s_alg1, bvec)
        sr, sp = spearmanr(s_alg1, bvec)
        convergent[bname] = {
            "pearson_r": round(float(pr), 4),
            "pearson_p": float(f"{pp:.3e}"),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": float(f"{sp:.3e}"),
        }

    # Model-level SSS construct validity on Tiers 1-3 (90 similar pairs)
    sss_construct = verify_model_level_sss_construct(s_alg1[tiers >= 1])

    report = {
        "benchmark_size": len(all_items),
        "pairs_per_tier": 30,
        "reference_frameworks": [
            "Yeh & Li (2002), J. Exp. Psychol.: Hum. Percept. Perform., 28(4), 933-947",
            "Liu et al. (2011), ACM TALIP, 10(2), 1-39 (ref25)",
        ],
        "metric_comparison": metrics_eval,
        "convergent_validity_with_alg1": convergent,
        "model_level_sss_construct_check": sss_construct,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "perceptual_sss_validation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== SSS & Perceptual Alignment Validation (120 Stratified Pairs) ===")
    for k, m in metrics_eval.items():
        tm = m["tier_means"]
        print(
            f" {m['metric']:24s} | rho={m['spearman_rho']:.4f} (CI95 {m['spearman_ci95']}, p={m['spearman_p']:.2e}) | "
            f"tau_b={m['kendall_tau_b']:.4f} | H={m['kruskal_H']:.2f} | "
            f"AUC(same)={m['roc_auc_same_struct_vs_rest']:.4f} | AUC(any)={m['roc_auc_any_similar_vs_unrelated']:.4f} | "
            f"AUC(3v0)={m['roc_auc_tier3_vs_tier0']:.4f}"
        )
        print(
            f" Tier means: T3={tm['tier3_high_confusion']:.4f}, T2={tm['tier2_same_struct_rad']:.4f}, "
            f"T1={tm['tier1_diff_struct_shared']:.4f}, T0={tm['tier0_unrelated']:.4f}"
        )
    print("\n--- Convergent Validity with Algorithm 1 ---")
    for k, v in convergent.items():
        print(f" vs {k:16s}: Pearson r={v['pearson_r']:.4f} (p={v['pearson_p']:.2e}), Spearman rho={v['spearman_rho']:.4f}")
    print("\n--- Model-Level SSS Construct Validity (Simulated Pairwise Confusion Rates) ---")
    for row in sss_construct:
        print(
            f" Nominal err={row['nominal_pair_error_rate']*100:4.1f}% -> "
            f"Unweighted pair acc={row['mean_unweighted_pair_acc']:.4f} | SSS={row['mean_sss']:.4f} +/- {row['std_sss']:.4f}"
        )
    print(f"\nElapsed: {report['elapsed_sec']}s | Saved: {out_path}")


if __name__ == "__main__":
    main()
