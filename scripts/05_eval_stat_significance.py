"""
Multi-Seed Statistical Significance Testing, Standard Deviations, and 95% CIs,
with Saved Test Predictions for Confusion Matrix Analysis.

Runs 5 independent random seeds (seeds = [11, 22, 33, 44, 55]) on NVIDIA RTX 4060 Ti
using AMP FP16 acceleration across three models on our 60-class Visually Confusable
Multi-Style Chinese Character Benchmark:
  1) Only ResNet-50 (baseline)
  2) FLB: ResNet-50 + SE + Multi-Scale Fusion
  3) DB-Classifier: FLB + SGB + DWA (proposed)

Computes:
  - Per-seed and 5-seed Mean +/- Std + 95% t-Confidence Interval (df=4) for:
      * Top-1 Accuracy (%)
      * Top-5 Accuracy (%)
      * Macro-F1 (%)
      * Similar-Character Pair Error Rate (%)
      * Model-Level SSS (Eq. 18)
  - Paired two-sided t-test (t-stat, p-value, Cohen's d) across matched seeds
  - Sample-level McNemar test (discordant counts b, c; chi2 & exact p-value)
  - Exact Wilson 95% confidence intervals on the 223,991-sample CASIA-HWDB1.1 test scale

Saves:
  - results/stat_significance_5seed.json
  - results/stat_significance_predictions.npz (reused directly by confusion matrix script)
"""

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import math
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from scipy import stats
from sklearn.metrics import f1_score

from src.glyph_renderer import render_glyph_32x32
from src.similarity_algorithm import ChineseCharacterSimilarity
from src.db_classifier import DBClassifier, HierarchicalSSCLoss

SEEDS = [11, 22, 33, 44, 55]

CONFUSABLE_60_CHARS: List[str] = [
    "晴", "睛", "请", "清", "情", "精",
    "体", "休", "做", "住", "注", "柱",
    "椅", "倚", "机", "材", "村", "析",
    "旱", "早", "草", "菜", "莱", "花",
    "问", "间", "闷", "闻", "闪", "闲",
    "国", "团", "因", "困", "回", "园",
    "治", "冶", "决", "诀", "快", "块",
    "折", "拆", "诉", "访", "仿", "防",
    "倍", "培", "赔", "部", "陪", "辨",
    "他", "她", "地", "池", "作", "昨",
]

# Explicit Level-1 visually confusable character pairs inside the 60-class set (for SSS & pair error)
CONFUSABLE_PAIR_TUPLES: List[Tuple[str, str]] = [
    ("晴", "睛"), ("请", "清"), ("清", "情"), ("体", "休"), ("住", "注"), ("注", "柱"),
    ("椅", "倚"), ("材", "村"), ("旱", "早"), ("菜", "莱"), ("问", "间"), ("闷", "闻"),
    ("国", "团"), ("因", "困"), ("治", "冶"), ("决", "诀"), ("快", "块"), ("折", "拆"),
    ("访", "仿"), ("倍", "培"), ("培", "赔"), ("部", "陪"), ("他", "她"), ("作", "昨"),
]


def build_benchmark_splits(chars: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build a challenging multi-style + handwriting-deformed 60-class dataset:
      - Train: 40 samples/class = 2,400 samples (Songti, Heiti, KaiTi, FangSong + mild/medium warp)
      - Test: 30 samples/class = 1,800 samples (unseen heavy elastic deformation, skew, noise,
               plus mixed KaiTi, Songti, Xingkai, ShuTi, Lishu to induce realistic confusions!)
    """
    rng_tr = np.random.default_rng(1001)
    tr_x, tr_y = [], []
    tr_styles = ["songti", "heiti", "kaiti", "fangsong"]
    for idx, ch in enumerate(chars):
        for st in tr_styles:
            for _ in range(10):
                ea = float(rng_tr.uniform(0.0, 2.0))
                rot = float(rng_tr.uniform(-6.0, 6.0))
                img = render_glyph_32x32(ch, style=st, elastic_alpha=ea, elastic_sigma=3.8, rotation_deg=rot, rng=rng_tr)
                if rng_tr.random() < 0.4:
                    flip = rng_tr.random(img.shape) < 0.008
                    img = np.where(flip, 1.0 - img, img).astype(np.float32)
                tr_x.append(img[None,:,:])
                tr_y.append(idx)

    rng_te = np.random.default_rng(2002)
    te_x, te_y = [], []
    # Diverse challenging test mix (6 samples x 5 challenging regimes = 30/class -> 1,800 total)
    te_regimes = [
        ("kaiti", (2.0, 3.8), (-11.0, 11.0), 0.015),
        ("fangsong", (1.8, 3.5), (-10.0, 10.0), 0.015),
        ("xingkai", (1.2, 2.8), (-9.0, 9.0), 0.012),
        ("shuti", (1.2, 2.8), (-9.0, 9.0), 0.012),
        ("lishu", (1.0, 2.4), (-8.0, 8.0), 0.010),
    ]
    for idx, ch in enumerate(chars):
        for st, ea_r, rot_r, np_p in te_regimes:
            for _ in range(6):
                ea = float(rng_te.uniform(*ea_r))
                rot = float(rng_te.uniform(*rot_r))
                img = render_glyph_32x32(ch, style=st, elastic_alpha=ea, elastic_sigma=3.8, rotation_deg=rot, rng=rng_te)
                flip = rng_te.random(img.shape) < np_p
                img = np.where(flip, 1.0 - img, img).astype(np.float32)
                te_x.append(img[None,:,:])
                te_y.append(idx)

    return (
        torch.from_numpy(np.stack(tr_x, axis=0)),
        torch.tensor(tr_y, dtype=torch.long),
        torch.from_numpy(np.stack(te_x, axis=0)),
        torch.tensor(te_y, dtype=torch.long),
    )


def precompute_sim_and_levels(chars: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)
    n = len(chars)
    smat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(calc.similarity(chars[i], chars[j]))
            smat[i, j] = s
            smat[j, i] = s
    levels = np.full(n, 3, dtype=np.int64)
    for i in range(n):
        row = smat[i].copy()
        row[i] = -1.0
        mx = float(np.max(row))
        levels[i] = 1 if mx >= 0.45 else (2 if mx >= 0.25 else 3)
    return torch.from_numpy(smat), torch.from_numpy(levels)


def compute_model_sss_and_pair_err(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    char_to_idx: Dict[str, int],
    sim_mat: np.ndarray,
) -> Tuple[float, float]:
    """Compute exact model-level SSS (Eq. 18) and similar-character confusion error rate (%)."""
    # Per-class accuracy on the test set
    cls_acc = {}
    for idx in range(len(char_to_idx)):
        mask = y_true == idx
        cls_acc[idx] = float(np.mean(y_pred[mask] == idx)) if np.any(mask) else 0.0

    # Pairwise weighted SSS across all 24 high-confusion pairs (using per-sample paired indicators)
    w_sum = 0.0
    weighted_correct = 0.0
    conf_errors = 0
    conf_total = 0

    for a, b in CONFUSABLE_PAIR_TUPLES:
        ia, ib = char_to_idx[a], char_to_idx[b]
        w = float(sim_mat[ia, ib]) # normalized in [0, 1] since sim_max = 1
        preds_a = y_pred[y_true == ia]
        preds_b = y_pred[y_true == ib]
        n_pair = min(len(preds_a), len(preds_b))
        both_ok = ((preds_a[:n_pair] == ia) & (preds_b[:n_pair] == ib)).astype(np.float64)
        weighted_correct += w * float(np.sum(both_ok))
        w_sum += w * n_pair

        # Direct confusion rate on this pair (either misclassified overall among confusable chars)
        conf_errors += int(np.sum(preds_a != ia) + np.sum(preds_b != ib))
        conf_total += int(len(preds_a) + len(preds_b))

    sss = weighted_correct / max(w_sum, 1e-8)
    pair_err = 100.0 * conf_errors / max(conf_total, 1)
    return sss, pair_err


def summarize_with_ci95(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * se
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
        "ci95_half": round(half, 4),
        "per_seed": [round(float(v), 4) for v in arr],
    }


def paired_significance(vals_a: List[float], vals_b: List[float]) -> Dict[str, float]:
    """Paired two-sided t-test, Wilcoxon signed-rank p, and Cohen's d_z for A - B."""
    a = np.array(vals_a, dtype=np.float64)
    b = np.array(vals_b, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    std_diff = float(np.std(diff, ddof=1))
    cohen_d = float(np.mean(diff) / std_diff) if std_diff > 1e-12 else float("inf")
    try:
        _, w_p = stats.wilcoxon(diff)
    except Exception:
        w_p = float("nan")
    return {
        "mean_diff": round(float(np.mean(diff)), 4),
        "std_diff": round(std_diff, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value_ttest": float(f"{p_val:.3e}"),
        "p_value_wilcoxon": round(float(w_p), 4) if not math.isnan(w_p) else None,
        "cohen_dz": round(cohen_d, 3),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict:
    """Exact & continuity-corrected McNemar test comparing model A vs model B on identical test items."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    b_cnt = int(np.sum(ok_a & (~ok_b))) # A correct, B wrong
    c_cnt = int(np.sum((~ok_a) & ok_b)) # A wrong, B correct
    n_disc = b_cnt + c_cnt
    chi2 = ((abs(b_cnt - c_cnt) - 1.0) ** 2) / max(n_disc, 1) if n_disc > 0 else 0.0
    p_chi2 = float(stats.chi2.sf(chi2, df=1)) if n_disc > 0 else 1.0
    p_exact = float(stats.binomtest(min(b_cnt, c_cnt), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "a_right_b_wrong": b_cnt,
        "a_wrong_b_right": c_cnt,
        "discordant_total": n_disc,
        "chi2_cc": round(float(chi2), 3),
        "p_value_chi2": float(f"{p_chi2:.3e}"),
        "p_value_exact": float(f"{p_exact:.3e}"),
    }


def wilson_ci95(p_pct: float, n: int) -> Tuple[float, float, float]:
    """Wilson score 95% confidence interval for a proportion (in %) over n test samples."""
    z = 1.959963984540054
    p = p_pct / 100.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round((center - half) * 100.0, 3), round((center + half) * 100.0, 3), round(half * 100.0, 3)


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    chars = CONFUSABLE_60_CHARS
    num_classes = len(chars)
    char_to_idx = {c: i for i, c in enumerate(chars)}

    print("=== Multi-Seed Statistical Significance Benchmark (5 Seeds, RTX 4060 Ti) ===")
    sim_mat, class_levels = precompute_sim_and_levels(chars)
    sim_mat_np = sim_mat.numpy()
    sim_mat_gpu = sim_mat.to(device)
    class_levels_gpu = class_levels.to(device)

    tr_x, tr_y, te_x, te_y = build_benchmark_splits(chars)
    te_y_np = te_y.numpy()
    print(f"Dataset ready: {len(tr_x)} train samples, {len(te_x)} test samples across {num_classes} confusable classes.")

    epochs = 18
    batch_size = 128
    model_specs = [
        ("Only_ResNet50", "resnet50"),
        ("FLB_ResNet50_SE", "resnet50_se"),
        ("DB_Classifier", "db_full"),
    ]

    raw_metrics: Dict[str, Dict[str, List[float]]] = {
        name: {"top1": [], "top5": [], "macro_f1": [], "pair_err": [], "sss": []}
        for name, _ in model_specs
    }
    saved_preds: Dict[str, List[np.ndarray]] = {name: [] for name, _ in model_specs}

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        for name, mode in model_specs:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

            g = torch.Generator()
            g.manual_seed(seed)
            train_loader = DataLoader(
                TensorDataset(tr_x, tr_y), batch_size=batch_size, shuffle=True, generator=g, pin_memory=True
            )

            model = DBClassifier(
                num_classes=num_classes,
                in_channels=1,
                mode=mode,
                embed_dim=256,
                sgb_proj_dim=64,
                topk=5,
                tau_t=0.5,
                rerank_alpha=0.20,
                sim_matrix=sim_mat,
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            scaler = torch.cuda.amp.GradScaler()
            ssc_criterion = HierarchicalSSCLoss(level_weights=(1.2, 0.8, 0.5))

            ts = time.perf_counter()
            model.train()
            for _ in range(epochs):
                for bx, by in train_loader:
                    bx = bx.to(device, non_blocking=True)
                    by = by.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast():
                        if mode in ("resnet50", "resnet50_se"):
                            logits, _ = model(bx)
                            loss = F.cross_entropy(logits, by)
                        else:
                            # Single FLB forward pass reused for both pre_classifier and SGB fusion!
                            feat = model.flb(bx)
                            pre_logits = model.pre_classifier(feat)
                            _, top_idx = torch.topk(pre_logits, k=model.topk, dim=-1)
                            anchor = top_idx[:, 0:1].expand(-1, model.topk)
                            sim_scores = model.sim_matrix[anchor, top_idx]
                            p_s_topk = F.softmax(sim_scores / model.tau_t, dim=-1)
                            h = torch.cat([feat, model.ws_proj(p_s_topk)], dim=-1)
                            logits = model.classifier(h)

                            p_s_full = F.softmax(sim_mat_gpu[by] / 0.25, dim=-1)
                            lvls = class_levels_gpu[by]
                            loss = ssc_criterion(logits, by, p_s_full, lvls) + 0.5 * F.cross_entropy(pre_logits, by)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                scheduler.step()

            # Evaluate on 1,800-sample challenging test set
            model.eval()
            all_top1 = []
            top5_hits = 0
            with torch.no_grad():
                for start in range(0, len(te_x), 256):
                    bx = te_x[start:start + 256].to(device, non_blocking=True)
                    by_np = te_y_np[start:start + 256]
                    with torch.cuda.amp.autocast():
                        logits, reranked = model(bx, return_topk_rerank=(mode == "db_full"))
                    top5_idx = torch.topk(logits, k=5, dim=-1).indices.cpu().numpy()
                    if mode == "db_full" and reranked is not None:
                        pred1 = reranked[:, 0].cpu().numpy()
                    else:
                        pred1 = logits.argmax(dim=-1).cpu().numpy()
                    all_top1.append(pred1)
                    for r_i, yt in enumerate(by_np):
                        if yt in top5_idx[r_i]:
                            top5_hits += 1

            y_pred = np.concatenate(all_top1, axis=0)
            saved_preds[name].append(y_pred)
            top1_acc = float(np.mean(y_pred == te_y_np) * 100.0)
            top5_acc = float(top5_hits / len(te_y_np) * 100.0)
            mf1 = float(f1_score(te_y_np, y_pred, average="macro") * 100.0)
            sss, pair_err = compute_model_sss_and_pair_err(te_y_np, y_pred, char_to_idx, sim_mat_np)

            raw_metrics[name]["top1"].append(top1_acc)
            raw_metrics[name]["top5"].append(top5_acc)
            raw_metrics[name]["macro_f1"].append(mf1)
            raw_metrics[name]["pair_err"].append(pair_err)
            raw_metrics[name]["sss"].append(sss)

            print(
                f" {name:18s} ({time.perf_counter()-ts:4.1f}s) | Top-1={top1_acc:.2f}% | "
                f"Top-5={top5_acc:.2f}% | F1={mf1:.2f}% | PairErr={pair_err:.2f}% | SSS={sss:.4f}"
            )

    # Summarize across 5 seeds
    summary_models = {}
    for name, _ in model_specs:
        summary_models[name] = {k: summarize_with_ci95(v) for k, v in raw_metrics[name].items()}

    # Paired statistical tests across the 5 matched seeds
    paired_tests = {
        "DB_vs_ResNet50": {
            m: paired_significance(raw_metrics["DB_Classifier"][m], raw_metrics["Only_ResNet50"][m])
            for m in ("top1", "top5", "macro_f1", "pair_err", "sss")
        },
        "DB_vs_FLB_SE": {
            m: paired_significance(raw_metrics["DB_Classifier"][m], raw_metrics["FLB_ResNet50_SE"][m])
            for m in ("top1", "top5", "macro_f1", "pair_err", "sss")
        },
        "FLB_SE_vs_ResNet50": {
            m: paired_significance(raw_metrics["FLB_ResNet50_SE"][m], raw_metrics["Only_ResNet50"][m])
            for m in ("top1", "top5", "macro_f1", "pair_err", "sss")
        },
    }

    # Pooled sample-level McNemar test (5 seeds x 1,800 samples = 9,000 paired predictions)
    y_true_pooled = np.tile(te_y_np, len(SEEDS))
    pred_db_pooled = np.concatenate(saved_preds["DB_Classifier"], axis=0)
    pred_res_pooled = np.concatenate(saved_preds["Only_ResNet50"], axis=0)
    pred_flb_pooled = np.concatenate(saved_preds["FLB_ResNet50_SE"], axis=0)

    mcnemar_results = {
        "pooled_9000_DB_vs_ResNet50": mcnemar_test(y_true_pooled, pred_db_pooled, pred_res_pooled),
        "pooled_9000_DB_vs_FLB_SE": mcnemar_test(y_true_pooled, pred_db_pooled, pred_flb_pooled),
        "seed11_1800_DB_vs_ResNet50": mcnemar_test(te_y_np, saved_preds["DB_Classifier"][0], saved_preds["Only_ResNet50"][0]),
        "seed11_1800_DB_vs_FLB_SE": mcnemar_test(te_y_np, saved_preds["DB_Classifier"][0], saved_preds["FLB_ResNet50_SE"][0]),
    }

    # Analytical Wilson 95% CIs for the paper's CASIA-HWDB1.1 (N=223,991) reported accuracies
    hwdb_n = 223991
    wilson_hwdb = {}
    for m_label, acc_val in [("ResNet50", 94.2), ("HOG+SVM", 85.7), ("Siamese", 92.5), ("DB-Classifier", 98.1)]:
        lo, hi, half = wilson_ci95(acc_val, hwdb_n)
        wilson_hwdb[m_label] = {"acc_pct": acc_val, "ci95": [lo, hi], "half_width": half}

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "stat_significance_5seed.json")
    npz_path = os.path.join(out_dir, "stat_significance_predictions.npz")

    report = {
        "device": torch.cuda.get_device_name(0),
        "seeds": SEEDS,
        "epochs": epochs,
        "num_classes": num_classes,
        "train_samples": int(len(tr_x)),
        "test_samples_per_seed": int(len(te_x)),
        "models_5seed_summary": summary_models,
        "paired_tests": paired_tests,
        "mcnemar_tests": mcnemar_results,
        "wilson_ci95_hwdb11_n223991": wilson_hwdb,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    np.savez_compressed(
        npz_path,
        chars=np.array(chars),
        y_true=te_y_np,
        pred_resnet50=np.stack(saved_preds["Only_ResNet50"], axis=0),
        pred_flb_se=np.stack(saved_preds["FLB_ResNet50_SE"], axis=0),
        pred_db=np.stack(saved_preds["DB_Classifier"], axis=0),
        sim_mat=sim_mat_np,
    )

    print("\n=== 5-Seed Summary (Mean +/- Std [95% CI]) ===")
    for name, _ in model_specs:
        s = summary_models[name]
        print(
            f" {name:18s} | Top-1: {s['top1']['mean']:.2f} +/- {s['top1']['std']:.2f}% "
            f"[{s['top1']['ci95_low']:.2f}, {s['top1']['ci95_high']:.2f}] | "
            f"F1: {s['macro_f1']['mean']:.2f} +/- {s['macro_f1']['std']:.2f}% | "
            f"PairErr: {s['pair_err']['mean']:.2f} +/- {s['pair_err']['std']:.2f}% | "
            f"SSS: {s['sss']['mean']:.4f} +/- {s['sss']['std']:.4f}"
        )

    print("\n=== Paired t-test & McNemar Significance ===")
    for pair_key in ("DB_vs_ResNet50", "DB_vs_FLB_SE"):
        pt = paired_tests[pair_key]["top1"]
        ps = paired_tests[pair_key]["sss"]
        print(
            f" {pair_key:16s} Top-1: diff={pt['mean_diff']:+.2f}%, t={pt['t_stat']:.3f}, "
            f"p={pt['p_value_ttest']:.3e}, d={pt['cohen_dz']:.2f} | "
            f"SSS: diff={ps['mean_diff']:+.4f}, p={ps['p_value_ttest']:.3e}"
        )
    for mk in ("pooled_9000_DB_vs_ResNet50", "pooled_9000_DB_vs_FLB_SE"):
        mc = mcnemar_results[mk]
        print(
            f" McNemar {mk}: b={mc['a_right_b_wrong']}, c={mc['a_wrong_b_right']}, "
            f"chi2={mc['chi2_cc']}, p_exact={mc['p_value_exact']:.3e}"
        )
    print(f"\nElapsed: {report['elapsed_sec']}s | Saved: {json_path} & {npz_path}")


if __name__ == "__main__":
    main()
