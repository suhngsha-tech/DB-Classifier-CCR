"""
Cross-Domain Parameter Generalization & Optimality Validation.

Evaluates the 5 Table 3 OFAT configurations centered at (gamma=0.6, alpha=0.4, beta=0.5)
plus two extreme contrast settings (gamma=0.3 overly aggressive decay, and eta=0.4
over-weighted topology) across FIVE distinct visual domains mirroring the manuscript's
five benchmarks:
  1) Regular Handwriting Proxy (KaiTi, mild elastic jitter)
  2) Printed Artistic Fonts (Songti / Heiti / Lishu)
  3) Cursive / Stylized (STXingkai / FZShuTi)
  4) Natural Scene Noise (YaHei / Heiti + +-10 deg rotation + pixel noise)
  5) Degraded / Ancient Warp (KaiTi / FangSong + heavy elastic warp alpha=3.2)

For each domain, evaluates 60 balanced pairs (including depth 3-6 multi-level compound
pairs so gamma actively modulates recursive weights) on:
  - ROC-AUC (similar vs. unrelated separation)
  - Pairwise Disambiguation Accuracy (%) (distinguishing styled query A from confusable B
    against canonical templates: sim(query_A, tmpl_A) > sim(query_A, tmpl_B))
  - Cross-domain Mean, Std, and Average Rank across all 5 domains.

Outputs: results/param_generalization_5domains.json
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
from sklearn.metrics import roc_auc_score

from src.glyph_renderer import render_glyph_32x32, render_glyph_cached
from src.similarity_algorithm import ChineseCharacterSimilarity

# 30 similar pairs spanning depths 2..6 (rich depth >= 3 representation for gamma sensitivity)
SIMILAR_PAIRS_30: List[Tuple[str, str]] = [
    # Depth 3-6 multi-level pairs
    ("椅", "倚"), ("菜", "莱"), ("湖", "糊"), ("做", "故"), ("警", "敬"),
    ("灌", "罐"), ("藻", "澡"), ("镶", "攘"), ("攘", "壤"), ("疆", "僵"),
    ("瀛", "赢"), ("攀", "樊"), ("蘩", "繁"), ("戆", "赣"), ("树", "村"),
    # Depth 2 high-confusion pairs
    ("晴", "睛"), ("请", "清"), ("体", "休"), ("旱", "早"), ("问", "间"),
    ("国", "团"), ("住", "注"), ("治", "冶"), ("折", "拆"), ("辨", "瓣"),
    ("倍", "培"), ("他", "她"), ("作", "昨"), ("识", "织"), ("远", "近"),
]

UNRELATED_PAIRS_30: List[Tuple[str, str]] = [
    ("椅", "国"), ("菜", "问"), ("湖", "晶"), ("做", "早"), ("警", "森"),
    ("灌", "品"), ("藻", "圆"), ("镶", "休"), ("攘", "旱"), ("疆", "问"),
    ("瀛", "团"), ("攀", "治"), ("蘩", "体"), ("戆", "国"), ("树", "晶"),
    ("晴", "品"), ("请", "森"), ("体", "圆"), ("旱", "病"), ("问", "江"),
    ("国", "火"), ("住", "磊"), ("治", "鑫"), ("折", "图"), ("辨", "山"),
    ("倍", "女"), ("他", "月"), ("作", "心"), ("识", "马"), ("远", "口"),
]

PARAM_CONFIGS: List[Tuple[str, float, float, float]] = [
    ("gamma=0.3 (over-decay)", 0.3, 0.4, 0.5),
    ("(0.5, 0.4, 0.5) [Table 3]", 0.5, 0.4, 0.5),
    ("(0.6, 0.4, 0.5) [Optimal]", 0.6, 0.4, 0.5),
    ("(0.7, 0.4, 0.5) [Table 3]", 0.7, 0.4, 0.5),
    ("(0.6, 0.3, 0.6) [Table 3]", 0.6, 0.3, 0.6),
    ("(0.6, 0.5, 0.4) [Table 3]", 0.6, 0.5, 0.4),
    ("eta=0.4 (high-topo)", 0.6, 0.2, 0.4),
]


def render_domain_glyphs(chars: List[str], domain: str, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = {}
    for ch in chars:
        if domain == "Regular_Handwriting":
            img = render_glyph_32x32(ch, style="kaiti", elastic_alpha=1.2, rotation_deg=float(rng.uniform(-4, 4)), rng=rng)
        elif domain == "Printed_Artistic":
            st = str(rng.choice(["songti", "heiti", "lishu"]))
            img = render_glyph_32x32(ch, style=st, elastic_alpha=0.0, rotation_deg=0.0, rng=rng)
        elif domain == "Cursive_Stylized":
            st = str(rng.choice(["xingkai", "shuti"]))
            img = render_glyph_32x32(ch, style=st, elastic_alpha=1.0, rotation_deg=float(rng.uniform(-5, 5)), rng=rng)
        elif domain == "Scene_Noise":
            st = str(rng.choice(["yahei", "heiti"]))
            img = render_glyph_32x32(ch, style=st, elastic_alpha=0.8, rotation_deg=float(rng.uniform(-9, 9)), rng=rng)
            flip = rng.random(img.shape) < 0.012
            img = np.where(flip, 1.0 - img, img).astype(np.float32)
        elif domain == "Degraded_Ancient":
            st = str(rng.choice(["kaiti", "fangsong"]))
            img = render_glyph_32x32(ch, style=st, elastic_alpha=3.0, rotation_deg=float(rng.uniform(-10, 10)), rng=rng)
            flip = rng.random(img.shape) < 0.015
            img = np.where(flip, 1.0 - img, img).astype(np.float32)
        else:
            raise ValueError(domain)
        imgs[ch] = img
    return imgs


def main():
    t0 = time.perf_counter()
    all_pairs = [(a, b, 1) for a, b in SIMILAR_PAIRS_30] + [(a, b, 0) for a, b in UNRELATED_PAIRS_30]
    y_true = np.array([lbl for _, _, lbl in all_pairs], dtype=np.int32)
    unique_chars = sorted({c for a, b, _ in all_pairs for c in (a, b)})

    domains = [
        ("Regular_Handwriting", 301),
        ("Printed_Artistic", 302),
        ("Cursive_Stylized", 303),
        ("Scene_Noise", 304),
        ("Degraded_Ancient", 305),
    ]

    # Pre-render domain images and pre-extract non-recursive features ONCE for speed
    from src.similarity_algorithm import extract_character_features
    base_calc = ChineseCharacterSimilarity(alpha=0.4, beta=0.5, gamma=0.6, d_max=5, omega_min=0.1)
    # Warm up canonical template features for all chars and all recursive sub-components
    for a, b, _ in all_pairs:
        _ = base_calc.similarity(a, b)
    canonical_cache = base_calc._feat_cache

    domain_query_feats: Dict[str, Dict[str, object]] = {}
    for dname, seed in domains:
        d_imgs = render_domain_glyphs(unique_chars, dname, seed)
        domain_query_feats[dname] = {ch: extract_character_features(ch, d_imgs[ch]) for ch in unique_chars}

    # Evaluate each parameter configuration across all 5 domains
    config_results = []
    for label, gamma, alpha, beta in PARAM_CONFIGS:
        calc = ChineseCharacterSimilarity(alpha=alpha, beta=beta, gamma=gamma, d_max=5, omega_min=0.1)
        calc._feat_cache = canonical_cache

        per_domain = {}
        aucs = []
        disamb_accs = []
        combined_scores = []

        for dname, _ in domains:
            q_feats = domain_query_feats[dname]

            # Metric 1: Pairwise ROC-AUC (styled query A vs canonical template B)
            pair_scores = []
            for a, b, _ in all_pairs:
                # Inject styled query image for A at root level
                s = calc.similarity(a, b, img_a=q_feats[a].image)
                pair_scores.append(s)
            auc = float(roc_auc_score(y_true, np.array(pair_scores)))

            # Metric 2: Confusable Pair Disambiguation Accuracy on the 30 confusable pairs
            # For each pair (a, b): test both query(a) prefers template(a) over template(b)
            # AND query(b) prefers template(b) over template(a) (60 directional tests/domain)
            correct = 0
            total_dir = 0
            for a, b in SIMILAR_PAIRS_30:
                sa_self = calc.similarity(a, a, img_a=q_feats[a].image)
                sa_conf = calc.similarity(a, b, img_a=q_feats[a].image)
                if sa_self > sa_conf:
                    correct += 1
                total_dir += 1

                sb_self = calc.similarity(b, b, img_a=q_feats[b].image)
                sb_conf = calc.similarity(b, a, img_a=q_feats[b].image)
                if sb_self > sb_conf:
                    correct += 1
                total_dir += 1

            disamb_acc = 100.0 * correct / total_dir
            comb = 0.5 * (auc * 100.0) + 0.5 * disamb_acc
            aucs.append(auc * 100.0)
            disamb_accs.append(disamb_acc)
            combined_scores.append(comb)

            per_domain[dname] = {
                "roc_auc_pct": round(auc * 100.0, 2),
                "disamb_acc_pct": round(disamb_acc, 2),
                "composite_score": round(comb, 2),
            }

        config_results.append({
            "label": label,
            "gamma": gamma,
            "alpha": alpha,
            "beta": beta,
            "eta": round(1.0 - alpha - beta, 2),
            "per_domain": per_domain,
            "mean_roc_auc_pct": round(float(np.mean(aucs)), 2),
            "std_roc_auc_pct": round(float(np.std(aucs)), 2),
            "mean_disamb_acc_pct": round(float(np.mean(disamb_accs)), 2),
            "std_disamb_acc_pct": round(float(np.std(disamb_accs)), 2),
            "mean_composite": round(float(np.mean(combined_scores)), 2),
            "std_composite": round(float(np.std(combined_scores)), 2),
        })

    # Compute mean rank across the 5 domains based on composite score
    domain_names = [d for d, _ in domains]
    for cfg in config_results:
        cfg["ranks"] = []
    for dname in domain_names:
        vals = sorted([c["per_domain"][dname]["composite_score"] for c in config_results], reverse=True)
        for c in config_results:
            sc = c["per_domain"][dname]["composite_score"]
            # Average rank for ties
            idxs = [i + 1 for i, v in enumerate(vals) if abs(v - sc) < 1e-9]
            c["ranks"].append(float(np.mean(idxs)))
    for c in config_results:
        c["mean_rank"] = round(float(np.mean(c["ranks"])), 2)

    out_dir = str(REPO_ROOT / "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "param_generalization_5domains.json")
    report = {
        "domains": domain_names,
        "pairs_per_domain": len(all_pairs),
        "directional_disamb_tests_per_domain": len(SIMILAR_PAIRS_30) * 2,
        "configs": config_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== Cross-Domain Parameter Generalization Summary (5 Domains) ===")
    print(f"{'Configuration':28s} | {'Mean AUC':>9s} | {'Disamb Acc':>11s} | {'Composite (Mean+-Std)':>22s} | {'Avg Rank':>8s}")
    for c in config_results:
        print(
            f" {c['label']:26s} | {c['mean_roc_auc_pct']:7.2f}% | {c['mean_disamb_acc_pct']:9.2f}% | "
            f"{c['mean_composite']:9.2f} +/- {c['std_composite']:5.2f} | {c['mean_rank']:8.2f}"
        )
    print("\n--- Per-Domain Disambiguation Acc (%) for (0.6, 0.4, 0.5) vs. Contrasts ---")
    for c in config_results:
        row_str = " | ".join(f"{d[:6]}:{c['per_domain'][d]['disamb_acc_pct']:.1f}%" for d in domain_names)
        print(f" {c['label']:26s}: {row_str}")
    print(f"\nElapsed: {report['elapsed_sec']}s | Saved: {out_path}")


if __name__ == "__main__":
    main()
