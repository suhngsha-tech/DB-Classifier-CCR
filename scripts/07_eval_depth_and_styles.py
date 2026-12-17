"""
Empirical Evaluation of Deep Decomposition (>5 Levels) and Multi-Style
Writing Robustness (Printed, Regular, Clerical, Semi-Cursive, Cursive-Like,
and Deformed Handwriting).

Part 1 (Depth > 5 Evaluation):
  - Evaluates Algorithm 1 on 24 deep Chinese character pairs (12 similar + 12 unrelated)
    whose true IDS decomposition trees span depths 5 to 7 (e.g., 瀛, 灜, 镶, 攘, 壤, 疆,
    僵, 灌, 罐, 藻, 戆, 爨, 鬱, 齉, 藏, 蘩).
  - Sweeps d_max in {2, 3, 4, 5, 6, 7} with omega_min=0.0 (forcing full recursion beyond
    depth 5) and compares against the default guarded setting (d_max=5, omega_min=0.1).
  - Measures exact score truncation delta vs. full depth-7 expansion, ROC-AUC, and runtime.

Part 2 (Writing Style Robustness on RTX 4060 Ti GPU):
  - Builds a 60-class Visually Confusable Chinese Character Benchmark spanning all
    structural types (Left-Right, Top-Bottom, Enclosure, Triangular, Independent).
  - Trains BOTH Only ResNet-50 and DB-Classifier (FLB + SGB + DWA) from scratch on
    standard printed/regular fonts (Songti, Heiti, KaiTi, FangSong with mild jitter)
    under identical seed, epochs, and optimizer on GPU.
  - Evaluates zero-shot cross-style robustness on 6 distinct writing styles:
      1) Standard Printed (Songti / Heiti / YaHei) [in-domain]
      2) Regular Script (KaiTi / FangSong) [in-domain]
      3) Clerical Script (SimLi / Lishu) [unseen style]
      4) Semi-Cursive (STXingkai / Xingkai) [unseen style]
      5) Cursive-Like (FZShuTi / ShuTi) [unseen style]
      6) Strongly Deformed Handwriting (KaiTi + Xingkai with heavy elastic warp & +-12 deg skew)
  - Also evaluates Algorithm 1's cross-style template similarity stability across styles.

Saves complete report to: results/depth_and_style_robustness.json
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score

from src.ids_dictionary import get_tree_depth
from src.glyph_renderer import render_glyph_32x32, render_glyph_cached
from src.similarity_algorithm import ChineseCharacterSimilarity
from src.db_classifier import DBClassifier, HierarchicalSSCLoss


# ==============================================================================
# PART 1: Part 1: Depth > 5 Evaluation
# ==============================================================================

DEEP_SIMILAR_PAIRS: List[Tuple[str, str]] = [
    ("瀛", "赢"),
    ("灜", "瀛"),
    ("镶", "攘"),
    ("攘", "壤"),
    ("疆", "僵"),
    ("灌", "罐"),
    ("藻", "澡"),
    ("戆", "赣"),
    ("攀", "樊"),
    ("警", "敬"),
    ("蘩", "繁"),
    ("齉", "鼻"),
]

DEEP_UNRELATED_PAIRS: List[Tuple[str, str]] = [
    ("瀛", "爨"),
    ("灜", "僵"),
    ("镶", "灌"),
    ("攘", "藻"),
    ("疆", "鬱"),
    ("罐", "戆"),
    ("藻", "齉"),
    ("戆", "藏"),
    ("攀", "疆"),
    ("警", "爨"),
    ("蘩", "霸"),
    ("齉", "露"),
]


def run_depth_truncation_experiment() -> Dict:
    all_pairs = [(a, b, 1) for a, b in DEEP_SIMILAR_PAIRS] + [(a, b, 0) for a, b in DEEP_UNRELATED_PAIRS]
    y_true = np.array([lbl for _, _, lbl in all_pairs], dtype=np.int32)

    depths_info = []
    for a, b, lbl in all_pairs:
        depths_info.append({
            "pair": f"{a}-{b}",
            "similar": bool(lbl),
            "depth_a": get_tree_depth(a),
            "depth_b": get_tree_depth(b),
            "max_depth": max(get_tree_depth(a), get_tree_depth(b)),
        })
    deep_gt5_count = sum(1 for d in depths_info if d["max_depth"] > 5)

    # Pre-warm feature cache so timing reflects pure recursive similarity calculation
    warm_calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=7, omega_min=0.0)
    for a, b, _ in all_pairs:
        _ = warm_calc.similarity(a, b)
    shared_cache = warm_calc._feat_cache

    # Reference full-depth scores (d_max=7, omega_min=0.0 -> never truncated early)
    ref_scores = np.array([warm_calc.similarity(a, b) for a, b, _ in all_pairs], dtype=np.float64)

    sweep_results = []
    configs = [
        ("d_max=2 (unguarded)", 2, 0.0),
        ("d_max=3 (unguarded)", 3, 0.0),
        ("d_max=4 (unguarded)", 4, 0.0),
        ("d_max=5 (default, omega_min=0.1)", 5, 0.1),
        ("d_max=5 (unguarded)", 5, 0.0),
        ("d_max=6 (unguarded)", 6, 0.0),
        ("d_max=7 (full depth)", 7, 0.0),
    ]

    for label, dmax, omin in configs:
        calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=dmax, omega_min=omin)
        calc._feat_cache = shared_cache

        # Time 10 repeats across all 24 pairs for stable per-pair latency
        t0 = time.perf_counter()
        for _ in range(10):
            scores = np.array([calc.similarity(a, b) for a, b, _ in all_pairs], dtype=np.float64)
        elapsed_ms_per_pair = (time.perf_counter() - t0) * 1000.0 / (10 * len(all_pairs))

        abs_diff = np.abs(scores - ref_scores)
        gt5_mask = np.array([d["max_depth"] > 5 for d in depths_info], dtype=bool)
        auc = float(roc_auc_score(y_true, scores))
        sim_mean = float(np.mean(scores[y_true == 1]))
        unrel_mean = float(np.mean(scores[y_true == 0]))

        sweep_results.append({
            "config": label,
            "d_max": dmax,
            "omega_min": omin,
            "roc_auc": round(auc, 4),
            "similar_mean": round(sim_mean, 4),
            "unrelated_mean": round(unrel_mean, 4),
            "mae_vs_d7_all": round(float(np.mean(abs_diff)), 6),
            "max_err_vs_d7_all": round(float(np.max(abs_diff)), 6),
            "max_err_vs_d7_gt5": round(float(np.max(abs_diff[gt5_mask])) if np.any(gt5_mask) else 0.0, 6),
            "mean_ms_per_pair": round(elapsed_ms_per_pair, 3),
        })

    # Theoretical decay table for d=1..7 under gamma=0.6, beta=0.5
    decay_schedule = []
    for d in range(1, 8):
        w_d = 0.6 ** (d - 1)
        decay_schedule.append({
            "depth": d,
            "omega_d": round(w_d, 4),
            "beta_d": round(0.5 * w_d, 4),
            "below_theta_01": w_d < 0.1,
        })

    return {
        "total_deep_pairs": len(all_pairs),
        "pairs_with_depth_gt_5": deep_gt5_count,
        "max_tree_depth_in_set": max(d["max_depth"] for d in depths_info),
        "decay_schedule": decay_schedule,
        "depth_sweep": sweep_results,
        "pair_depths": depths_info,
    }


# ==============================================================================
# PART 2: Part 2: Writing Style Robustness (GPU Training + Cross-Style Eval)
# ==============================================================================

CONFUSABLE_60_CHARS: List[str] = [
    # Highly confusable families across Left-Right, Top-Bottom, Enclosure, Triangular, Independent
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


def build_style_dataset(
    chars: List[str],
    styles: List[str],
    samples_per_char_style: int,
    elastic_range: Tuple[float, float],
    rot_range: Tuple[float, float],
    noise_prob: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls_idx, ch in enumerate(chars):
        for st in styles:
            for _ in range(samples_per_char_style):
                ea = float(rng.uniform(*elastic_range)) if elastic_range[1] > 0 else 0.0
                rot = float(rng.uniform(*rot_range)) if rot_range[1] > 0 else 0.0
                img = render_glyph_32x32(
                    ch, style=st, elastic_alpha=ea, elastic_sigma=3.8, rotation_deg=rot, rng=rng
                )
                if noise_prob > 0:
                    flip = rng.random(img.shape) < noise_prob
                    img = np.where(flip, 1.0 - img, img).astype(np.float32)
                xs.append(img[None,:,:])
                ys.append(cls_idx)
    return torch.from_numpy(np.stack(xs, axis=0)), torch.tensor(ys, dtype=torch.long)


def precompute_class_sim_matrix(chars: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute real 60x60 class similarity matrix S_mat and pairwise level matrix via Algorithm 1."""
    calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)
    n = len(chars)
    smat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            s = float(calc.similarity(chars[i], chars[j]))
            smat[i, j] = s
            smat[j, i] = s
    # Assign each class its hardest nearest-neighbor similarity level for DWA
    levels = np.full(n, 3, dtype=np.int64)
    for i in range(n):
        row = smat[i].copy()
        row[i] = -1.0
        mx = float(np.max(row))
        if mx >= 0.45:
            levels[i] = 1
        elif mx >= 0.25:
            levels[i] = 2
        else:
            levels[i] = 3
    return torch.from_numpy(smat), torch.from_numpy(levels)


def run_cross_style_experiment() -> Dict:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    chars = CONFUSABLE_60_CHARS
    num_classes = len(chars)

    # 1) Precompute exact 60x60 Algorithm 1 similarity matrix
    sim_mat, class_levels = precompute_class_sim_matrix(chars)
    sim_mat_gpu = sim_mat.to(device)
    class_levels_gpu = class_levels.to(device)

    # 2) Build training set: Standard Printed (Songti, Heiti) + Regular Script (KaiTi, FangSong)
    # with mild geometric variation (unseen styles: Lishu, Xingkai, ShuTi, heavy distortion!)
    train_x, train_y = build_style_dataset(
        chars,
        styles=["songti", "heiti", "kaiti", "fangsong"],
        samples_per_char_style=12, # 60 * 4 * 12 = 2,880 training samples
        elastic_range=(0.0, 1.5),
        rot_range=(-5.0, 5.0),
        noise_prob=0.005,
        seed=100,
    )
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=128, shuffle=True)

    # 3) Build 6 distinct test domains (10 samples/char = 600 samples per domain)
    test_domains = {
        "Printed_Standard": build_style_dataset(
            chars, ["songti", "heiti", "yahei"], 4, (0.0, 0.8), (-3.0, 3.0), 0.002, seed=201
        ),
        "Regular_Script": build_style_dataset(
            chars, ["kaiti", "fangsong"], 5, (0.0, 1.2), (-4.0, 4.0), 0.005, seed=202
        ),
        "Clerical_Unseen": build_style_dataset(
            chars, ["lishu"], 10, (0.5, 1.8), (-6.0, 6.0), 0.005, seed=203
        ),
        "SemiCursive_Unseen": build_style_dataset(
            chars, ["xingkai"], 10, (0.5, 2.0), (-7.0, 7.0), 0.008, seed=204
        ),
        "CursiveLike_Unseen": build_style_dataset(
            chars, ["shuti"], 10, (0.8, 2.2), (-8.0, 8.0), 0.008, seed=205
        ),
        "Deformed_Handwriting": build_style_dataset(
            chars, ["kaiti", "xingkai"], 5, (2.2, 4.2), (-12.0, 12.0), 0.015, seed=206
        ),
    }

    # 4) Train Only ResNet-50 vs. DB-Classifier (FLB + SGB + DWA) with identical seeds/epochs
    epochs = 22
    results_models: Dict[str, Dict] = {}

    for model_name, mode in [("Only_ResNet50", "resnet50"), ("DB_Classifier", "db_full")]:
        torch.manual_seed(42)
        np.random.seed(42)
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
        ssc_criterion = HierarchicalSSCLoss(level_weights=(1.2, 0.8, 0.5))

        t_train = time.perf_counter()
        model.train()
        for ep in range(epochs):
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                if mode == "resnet50":
                    logits, _ = model(bx)
                    loss = F.cross_entropy(logits, by)
                else:
                    logits, _ = model(bx, return_topk_rerank=False)
                    # Ground-truth class similarity distribution p_s from Algorithm 1 S_mat
                    p_s = F.softmax(sim_mat_gpu[by] / 0.25, dim=-1)
                    lvls = class_levels_gpu[by]
                    # Also supervise auxiliary pre_classifier head so Top-K candidates are crisp
                    pre_logits = model.pre_classifier(model.flb(bx))
                    loss = ssc_criterion(logits, by, p_s, lvls) + 0.5 * F.cross_entropy(pre_logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
        train_sec = round(time.perf_counter() - t_train, 2)

        # Evaluate across all 6 writing-style domains
        model.eval()
        domain_metrics = {}
        with torch.no_grad():
            for dname, (tx, ty) in test_domains.items():
                preds = []
                for start in range(0, len(tx), 128):
                    bx = tx[start:start + 128].to(device)
                    logits, reranked = model(bx, return_topk_rerank=(mode == "db_full"))
                    if mode == "db_full" and reranked is not None:
                        pred = reranked[:, 0]
                    else:
                        pred = logits.argmax(dim=-1)
                    preds.append(pred.cpu().numpy())
                y_pred = np.concatenate(preds, axis=0)
                y_true_np = ty.numpy()
                acc = float(np.mean(y_pred == y_true_np) * 100.0)
                mf1 = float(f1_score(y_true_np, y_pred, average="macro") * 100.0)
                domain_metrics[dname] = {
                    "top1_acc": round(acc, 2),
                    "macro_f1": round(mf1, 2),
                    "num_samples": int(len(y_true_np)),
                }

        results_models[model_name] = {
            "train_seconds": train_sec,
            "domains": domain_metrics,
        }

    # 5) Also evaluate Algorithm 1 cross-style self-similarity vs. confusable-pair similarity
    # (query glyph in each style compared against canonical KaiTi template)
    calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)
    style_probe_chars = ["晴", "睛", "体", "休", "旱", "早", "问", "间", "国", "团"]
    style_probe_pairs = [("晴", "睛"), ("体", "休"), ("旱", "早"), ("问", "间"), ("国", "团")]
    alg1_cross_style = {}
    for st_name, st_font, ea in [
        ("Printed_Songti", "songti", 0.0),
        ("Printed_Heiti", "heiti", 0.0),
        ("Clerical_Lishu", "lishu", 0.0),
        ("SemiCursive_Xingkai", "xingkai", 0.0),
        ("CursiveLike_ShuTi", "shuti", 0.0),
        ("Deformed_KaiTi", "kaiti", 3.0),
    ]:
        self_sims = []
        conf_sims = []
        rng_s = np.random.default_rng(77)
        for ch in style_probe_chars:
            q_img = render_glyph_32x32(ch, style=st_font, elastic_alpha=ea, rng=rng_s)
            self_sims.append(calc.similarity(ch, ch, img_a=q_img))
        for a, b in style_probe_pairs:
            q_img = render_glyph_32x32(a, style=st_font, elastic_alpha=ea, rng=rng_s)
            conf_sims.append(calc.similarity(a, b, img_a=q_img))
        alg1_cross_style[st_name] = {
            "same_char_mean_sim": round(float(np.mean(self_sims)), 4),
            "confusable_pair_mean_sim": round(float(np.mean(conf_sims)), 4),
            "separation_margin": round(float(np.mean(self_sims) - np.mean(conf_sims)), 4),
        }

    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "num_confusable_classes": num_classes,
        "train_samples": int(len(train_x)),
        "epochs": epochs,
        "models": results_models,
        "alg1_cross_style_template_stability": alg1_cross_style,
    }


def main():
    t0 = time.perf_counter()
    print("=== Running Part 1: Decomposition Depth > 5 Evaluation ===")
    depth_results = run_depth_truncation_experiment()
    print(f"Deep pairs: {depth_results['total_deep_pairs']} (depth > 5: {depth_results['pairs_with_depth_gt_5']}, max depth: {depth_results['max_tree_depth_in_set']})")
    for row in depth_results["depth_sweep"]:
        print(
            f" {row['config']:34s} | AUC={row['roc_auc']:.4f} | "
            f"MAE vs d=7: {row['mae_vs_d7_all']:.6f} | MaxErr(d>5): {row['max_err_vs_d7_gt5']:.6f} | "
            f"{row['mean_ms_per_pair']:.3f} ms/pair"
        )

    print("\n=== Running Part 2: Multi-Style Writing Robustness on GPU ===")
    style_results = run_cross_style_experiment()
    print(f"Device: {style_results['device']} | Classes: {style_results['num_confusable_classes']} | Train samples: {style_results['train_samples']}")
    r_res = style_results["models"]["Only_ResNet50"]["domains"]
    r_db = style_results["models"]["DB_Classifier"]["domains"]
    print(f"{'Style Domain':22s} | {'ResNet-50 Acc':>14s} | {'DB-Classifier Acc':>17s} | {'Gain':>8s}")
    for dname in r_res:
        a1 = r_res[dname]["top1_acc"]
        a2 = r_db[dname]["top1_acc"]
        print(f" {dname:20s} | {a1:13.2f}% | {a2:16.2f}% | {a2 - a1:+7.2f}%")

    print("\n--- Algorithm 1 Cross-Style Template Matching Margin ---")
    for st, vals in style_results["alg1_cross_style_template_stability"].items():
        print(
            f" {st:22s}: same={vals['same_char_mean_sim']:.4f}, "
            f"confusable={vals['confusable_pair_mean_sim']:.4f}, margin={vals['separation_margin']:+.4f}"
        )

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "depth_and_style_robustness.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"depth_gt5_evaluation": depth_results, "writing_style_robustness": style_results, "total_elapsed_sec": round(time.perf_counter() - t0, 2)},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nTotal elapsed: {time.perf_counter() - t0:.2f}s | Saved: {out_path}")


if __name__ == "__main__":
    main()
