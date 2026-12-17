"""
Grid Search Space Verification & Local Sensitivity Evaluation.

Explicitly enumerates the 6 x 6 x 6 = 216 Cartesian parameter grid:
    gamma in {0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
    alpha in {0.2, 0.3, 0.4, 0.5, 0.6, 0.7}
    beta in {0.2, 0.3, 0.4, 0.5, 0.6, 0.7}

Filters infeasible combinations (alpha + beta > 1.0) and evaluates all 156 feasible
combinations (and highlights the 126 strictly interior three-cue combinations with
eta = 1 - alpha - beta >= 0.1) using the verified Algorithm 1 implementation on a
multi-level Chinese character similarity pair benchmark.

Outputs:
  - results/grid_search_216_summary.json
  - results/grid_search_156_feasible.csv
"""

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import csv
import itertools
import json
import os
import time
from typing import List, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score

from src.similarity_algorithm import ChineseCharacterSimilarity

GRID_VALUES = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Structured evaluation pairs covering Levels 1-3 vs. Unrelated pairs
POSITIVE_SIMILAR_PAIRS: List[Tuple[str, str, int]] = [
    # Level 1 (visually confusable, same structure, nearly identical components)
    ("晴", "睛", 1), ("请", "清", 1), ("体", "休", 1), ("椅", "倚", 1),
    ("旱", "早", 1), ("菜", "莱", 1), ("问", "间", 1), ("国", "团", 1),
    ("住", "注", 1), ("治", "冶", 1), ("他", "她", 1), ("作", "昨", 1),
    ("识", "织", 1), ("辨", "瓣", 1), ("折", "拆", 1), ("决", "诀", 1),
    ("快", "块", 1), ("倍", "培", 1), ("材", "村", 1), ("防", "访", 1),
    # Level 2 (same structure, shared radical)
    ("晴", "精", 2), ("清", "湖", 2), ("体", "做", 2), ("椅", "机", 2),
    ("菜", "花", 2), ("问", "闹", 2), ("国", "图", 2), ("住", "仿", 2),
    ("地", "块", 2), ("妈", "好", 2), ("访", "诉", 2), ("园", "圆", 2),
    ("病", "痛", 2), ("远", "近", 2), ("架", "驾", 2), ("思", "恩", 2),
    # Level 3 (different structure, shared sub-components)
    ("呆", "杏", 3), ("古", "胡", 3), ("早", "草", 3), ("音", "明", 3),
    ("间", "旱", 3), ("因", "恩", 3), ("加", "架", 3), ("方", "房", 3),
    ("亡", "忙", 3), ("主", "注", 3), ("木", "森", 3), ("日", "晶", 3),
]

NEGATIVE_UNRELATED_PAIRS: List[Tuple[str, str, int]] = [
    ("日", "森", 0), ("七", "国", 0), ("体", "品", 0), ("早", "问", 0),
    ("江", "磊", 0), ("火", "圆", 0), ("女", "鑫", 0), ("口", "懿", 0),
    ("月", "病", 0), ("山", "这", 0), ("人", "图", 0), ("心", "码", 0),
    ("晴", "国", 0), ("休", "旱", 0), ("问", "菜", 0), ("治", "晶", 0),
    ("作", "品", 0), ("妈", "团", 0), ("访", "早", 0), ("远", "林", 0),
    ("识", "森", 0), ("倍", "问", 0), ("材", "病", 0), ("思", "江", 0),
]


def evaluate_grid():
    t0 = time.perf_counter()

    # Shared feature cache across all parameter combinations so HOG/skeleton/DTW
    # extraction runs only once per unique character!
    base_calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6)
    all_pairs = POSITIVE_SIMILAR_PAIRS + NEGATIVE_UNRELATED_PAIRS
    y_true_bin = np.array([1 if lvl > 0 else 0 for _, _, lvl in all_pairs], dtype=np.int32)
    y_true_l12 = np.array([1 if lvl in (1, 2) else 0 for _, _, lvl in all_pairs], dtype=np.int32)

    # Warm up feature cache
    unique_chars = sorted({c for a, b, _ in all_pairs for c in (a, b)})
    for ch in unique_chars:
        base_calc._get_features(ch)

    raw_total = 0
    infeasible_count = 0
    feasible_records = []
    interior_count = 0

    for gamma, alpha, beta in itertools.product(GRID_VALUES, GRID_VALUES, GRID_VALUES):
        raw_total += 1
        eta = round(1.0 - alpha - beta, 4)
        if eta < -1e-9 or beta >= 1.0 - 1e-9:
            infeasible_count += 1
            continue

        is_interior = eta >= 0.1 - 1e-9
        if is_interior:
            interior_count += 1

        # Reuse precomputed non-recursive glyph features
        calc = ChineseCharacterSimilarity(alpha=alpha, beta=beta, gamma=gamma, d_max=5, omega_min=0.1)
        calc._feat_cache = base_calc._feat_cache

        scores = np.array([calc.similarity(a, b) for a, b, _ in all_pairs], dtype=np.float64)
        auc_all = float(roc_auc_score(y_true_bin, scores))
        auc_l12 = float(roc_auc_score(y_true_l12, scores))

        l1_mean = float(np.mean([s for s, (_, _, lv) in zip(scores, all_pairs) if lv == 1]))
        l2_mean = float(np.mean([s for s, (_, _, lv) in zip(scores, all_pairs) if lv == 2]))
        l3_mean = float(np.mean([s for s, (_, _, lv) in zip(scores, all_pairs) if lv == 3]))
        neg_mean = float(np.mean([s for s, (_, _, lv) in zip(scores, all_pairs) if lv == 0]))
        margin_l1_neg = l1_mean - neg_mean

        # Optimal binary threshold accuracy on similar (L1-3) vs unrelated
        best_acc = 0.0
        for thr in np.linspace(0.05, 0.70, 66):
            acc = float(np.mean((scores >= thr) == (y_true_bin == 1)))
            if acc > best_acc:
                best_acc = acc

        feasible_records.append({
            "gamma": gamma,
            "alpha": alpha,
            "beta": beta,
            "eta": eta,
            "strictly_interior": is_interior,
            "auc_all_similar": round(auc_all, 5),
            "auc_l12_same_struct": round(auc_l12, 5),
            "best_binary_acc": round(best_acc * 100.0, 2),
            "l1_mean": round(l1_mean, 4),
            "l2_mean": round(l2_mean, 4),
            "l3_mean": round(l3_mean, 4),
            "neg_mean": round(neg_mean, 4),
            "margin_l1_neg": round(margin_l1_neg, 4),
        })

    # Table 3's 5-point OFAT local perturbation cross around (0.6, 0.4, 0.5)
    table3_tuples = [
        (0.5, 0.4, 0.5),
        (0.6, 0.4, 0.5),
        (0.7, 0.4, 0.5),
        (0.6, 0.3, 0.6),
        (0.6, 0.5, 0.4),
    ]
    rec_map = {(r["gamma"], r["alpha"], r["beta"]): r for r in feasible_records}
    table3_eval = [rec_map[t] for t in table3_tuples]

    # Top-10 overall by AUC (all similar vs unrelated) & margin
    top10 = sorted(
        feasible_records,
        key=lambda r: (r["auc_all_similar"], r["best_binary_acc"], r["margin_l1_neg"]),
        reverse=True,
    )[:10]

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "grid_search_216_summary.json")
    csv_path = os.path.join(out_dir, "grid_search_156_feasible.csv")

    summary = {
        "grid_values": GRID_VALUES,
        "raw_cartesian_combinations": raw_total,
        "infeasible_alpha_plus_beta_gt_1": infeasible_count,
        "feasible_alpha_plus_beta_le_1": len(feasible_records),
        "strictly_interior_three_cue_eta_ge_01": interior_count,
        "boundary_zero_topo_eta_eq_0": len(feasible_records) - interior_count,
        "eval_pair_counts": {
            "total": len(all_pairs),
            "level1": sum(1 for _, _, l in all_pairs if l == 1),
            "level2": sum(1 for _, _, l in all_pairs if l == 2),
            "level3": sum(1 for _, _, l in all_pairs if l == 3),
            "unrelated": len(NEGATIVE_UNRELATED_PAIRS),
        },
        "table3_ofat_5_combinations": table3_eval,
        "top10_feasible_by_auc": top10,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(feasible_records[0].keys()))
        writer.writeheader()
        writer.writerows(feasible_records)

    print("=== Grid Search Verification Summary ===")
    print(f"Grid per parameter: {GRID_VALUES} (step 0.1, 6 values each)")
    print(f"Raw Cartesian combinations: {raw_total} (6 x 6 x 6)")
    print(f"Excluded (alpha + beta > 1.0): {infeasible_count}")
    print(f"Feasible (alpha + beta <= 1.0): {len(feasible_records)}")
    print(f" - Strictly 3-cue (eta >= 0.1): {interior_count}")
    print(f" - Boundary (eta == 0.0): {len(feasible_records) - interior_count}")
    print("\n--- Table 3 OFAT 5-Point Local Cross on Controlled Glyph Pairs ---")
    for r in table3_eval:
        print(
            f" ({r['gamma']:.1f}, {r['alpha']:.1f}, {r['beta']:.1f}) [eta={r['eta']:.1f}] -> "
            f"AUC={r['auc_all_similar']:.4f} | Acc={r['best_binary_acc']:.2f}% | "
            f"L1={r['l1_mean']:.4f}, Neg={r['neg_mean']:.4f} (margin={r['margin_l1_neg']:.4f})"
        )
    print("\n--- Top-5 Feasible Combinations ---")
    for r in top10[:5]:
        print(
            f" ({r['gamma']:.1f}, {r['alpha']:.1f}, {r['beta']:.1f}) [eta={r['eta']:.1f}] -> "
            f"AUC={r['auc_all_similar']:.4f} | Acc={r['best_binary_acc']:.2f}% | margin={r['margin_l1_neg']:.4f}"
        )
    print(f"\nElapsed: {summary['elapsed_sec']}s | Saved: {json_path} & {csv_path}")


if __name__ == "__main__":
    evaluate_grid()
