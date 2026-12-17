"""
Confusion Matrix Analysis and Visualization for Most Challenging Character Pairs.

Loads the exact 5-seed paired test predictions saved by 05_eval_stat_significance.py
(results/stat_significance_predictions.npz: 9,000 pooled test predictions per model across
60 visually confusable Chinese character classes, 150 test samples/class).

Generates:
  1) Publication-grade 300-DPI colorblind-safe side-by-side Confusion Matrix Heatmap:
       results/confusion_matrix_fig11.png
     comparing (a) Only ResNet-50 Baseline vs. (b) Proposed DB-Classifier (FLB+SGB+DWA)
     across 12 representative challenging characters (6 canonical confusable pairs spanning
     Left-Right, Top-Bottom, and Enclosure structures), with an explicit 'Other' column so
     every row sums strictly to 100.0%.
  2) Quantitative pair-level and family-level error-reduction statistics:
       results/confusion_matrix_analysis.json
"""

import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import json
import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager

# Canonical 6 pairs (12 characters) for the 12x13 side-by-side confusion matrix heatmap
SELECTED_PAIRS = [
    ("材", "村", "LR"),
    ("体", "休", "LR"),
    ("旱", "早", "TB"),
    ("因", "困", "Enc"),
    ("晴", "睛", "LR"),
    ("治", "冶", "LR"),
]

# Full 24 canonical Level-1 confusable pairs embedded in the 60-class benchmark
ALL_24_PAIRS = [
    ("晴", "睛"), ("请", "清"), ("清", "情"), ("体", "休"), ("住", "注"), ("注", "柱"),
    ("椅", "倚"), ("材", "村"), ("旱", "早"), ("菜", "莱"), ("问", "间"), ("闷", "闻"),
    ("国", "团"), ("因", "困"), ("治", "冶"), ("决", "诀"), ("快", "块"), ("折", "拆"),
    ("访", "仿"), ("倍", "培"), ("培", "赔"), ("部", "陪"), ("他", "她"), ("作", "昨"),
]

PINYIN_MAP = {
    "材": "cai", "村": "cun", "体": "ti", "休": "xiu",
    "旱": "han", "早": "zao", "因": "yin", "困": "kun",
    "晴": "qing", "睛": "jing", "治": "zhi", "冶": "ye",
    "作": "zuo", "昨": "zuo2", "椅": "yi", "倚": "yi2",
    "快": "kuai", "块": "kuai2", "访": "fang", "仿": "fang2",
    "国": "guo", "团": "tuan", "菜": "cai2", "莱": "lai",
}


def build_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    return cm


def build_subset_row_norm_cm(cm_full: np.ndarray, subset_indices: list) -> np.ndarray:
    """
    Build a (K x (K+1)) row-normalized percentage matrix:
      - First K columns: predictions within the K selected classes
      - Final column K ("Other"): all predictions outside the K selected classes
    Each row sums strictly to 100.0%.
    """
    k = len(subset_indices)
    out = np.zeros((k, k + 1), dtype=np.float64)
    for r, idx_r in enumerate(subset_indices):
        row_total = float(cm_full[idx_r].sum())
        in_sum = 0.0
        for c, idx_c in enumerate(subset_indices):
            val = float(cm_full[idx_r, idx_c])
            out[r, c] = 100.0 * val / row_total
            in_sum += val
        out[r, k] = 100.0 * (row_total - in_sum) / row_total
    return out


def find_cjk_font() -> font_manager.FontProperties:
    candidates = [
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simkai.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return font_manager.FontProperties(fname=path)
    return font_manager.FontProperties()


def plot_confusion_matrices(
    mat_res: np.ndarray,
    mat_db: np.ndarray,
    sel_chars: list,
    diag_res_mean: float,
    diag_db_mean: float,
    other_res_mean: float,
    other_db_mean: float,
    out_png: str,
) -> None:
    cjk_fp = find_cjk_font()
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=300, gridspec_kw={"wspace": 0.16})
    cmap = plt.cm.Blues # Colorblind-safe sequential luminance palette

    k = len(sel_chars)
    x_labels = sel_chars + ["Other"]
    y_labels = sel_chars

    panels = [
        (
            axes[0],
            mat_res,
            f"(a) Only ResNet-50 Baseline\n(12-Class Mean Acc: {diag_res_mean:.1f}%, Out-of-Set Error: {other_res_mean:.1f}%)",
        ),
        (
            axes[1],
            mat_db,
            f"(b) Proposed DB-Classifier (FLB+SGB+DWA)\n(12-Class Mean Acc: {diag_db_mean:.1f}%, Out-of-Set Error: {other_db_mean:.1f}%)",
        ),
    ]

    im = None
    for ax_idx, (ax, mat, title) in enumerate(panels):
        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10, color="#1B2A4A")

        ax.set_xticks(range(k + 1))
        ax.set_yticks(range(k))
        ax.set_xticklabels(x_labels, fontsize=10.5)
        ax.set_yticklabels(y_labels, fontsize=10.5)

        # Apply CJK font to Chinese tick labels, keep English font for "Other"
        for i, lbl in enumerate(ax.get_xticklabels()):
            if i < k:
                lbl.set_fontproperties(cjk_fp)
                lbl.set_fontsize(11.5)
            else:
                lbl.set_fontsize(9.0)
                lbl.set_fontweight("bold")
                lbl.set_color("#8B2635")
        for lbl in ax.get_yticklabels():
            lbl.set_fontproperties(cjk_fp)
            lbl.set_fontsize(11.5)

        ax.set_xlabel("Predicted Character (and Out-of-Subset 'Other')", fontsize=9.8, fontweight="bold", labelpad=6)
        if ax_idx == 0:
            ax.set_ylabel("True Character (Grouped by Confusable Pair)", fontsize=9.8, fontweight="bold", labelpad=6)

        # Subtle cell gridlines
        ax.set_xticks(np.arange(-0.5, k + 1, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
        ax.grid(which="minor", color="#D9E2EC", linestyle="-", linewidth=0.55)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Strong vertical separator before the 'Other' column
        ax.axvline(k - 0.5, color="#8B2635", linestyle="--", linewidth=1.6)

        # Highlight each 2x2 canonical confusable pair block along the diagonal
        pair_color = "#D55E00" # Okabe-Ito vermilion (colorblind-safe high contrast on Blues)
        for p_idx in range(0, k, 2):
            rect = patches.Rectangle(
                (p_idx - 0.5, p_idx - 0.5),
                2.0,
                2.0,
                linewidth=1.7,
                edgecolor=pair_color,
                facecolor="none",
                zorder=4,
            )
            ax.add_patch(rect)

        # Annotate cell values (show >= 0.5% or diagonal / 'Other' column)
        for r in range(k):
            for c in range(k + 1):
                v = mat[r, c]
                is_diag = (r == c)
                is_other = (c == k)
                if is_diag or is_other or v >= 0.5:
                    txt_color = "white" if v >= 52.0 else "#102A43"
                    if is_other and v < 52.0:
                        txt_color = "#7B1E26"
                    weight = "bold" if (is_diag or (is_other and v >= 25.0) or (not is_diag and not is_other and v >= 10.0)) else "normal"
                    ax.text(
                        c,
                        r,
                        f"{v:.0f}" if v >= 9.95 else (f"{v:.1f}" if v >= 0.5 else "0"),
                        ha="center",
                        va="center",
                        fontsize=7.8 if not is_diag else 8.4,
                        fontweight=weight,
                        color=txt_color,
                        zorder=5,
                    )

    # Shared colorbar on the right
    cbar_ax = fig.add_axes([0.925, 0.14, 0.016, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Row-Normalized Prediction Rate (%)", fontsize=9.8, fontweight="bold", labelpad=6)
    cbar.ax.tick_params(labelsize=8.8)

    # Footer legend note explaining the vermilion 2x2 boxes and Other column
    fig.text(
        0.48,
        0.018,
        "Orange 2x2 boxes mark the six canonical confusable pairs (Left-Right: cai/cun, ti/xiu, qing/jing, zhi/ye; Top-Bottom: han/zao; Enclosure: yin/kun).\n"
        "Each row sums to 100% across the 12 target classes plus the 'Other' column (predictions into any of the remaining 48 classes; N = 150 pooled test glyphs/class across 5 seeds).",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#334E68",
    )

    fig.subplots_adjust(left=0.055, right=0.905, top=0.87, bottom=0.145)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    npz_path = str(REPO_ROOT / "results" / "stat_significance_predictions.npz")
    json_path = str(REPO_ROOT / "results" / "confusion_matrix_analysis.json")
    fig_path = str(REPO_ROOT / "results" / "confusion_matrix_fig11.png")

    d = np.load(npz_path, allow_pickle=True)
    chars = list(d["chars"])
    c2i = {c: i for i, c in enumerate(chars)}
    n_classes = len(chars)
    y_true = np.tile(d["y_true"], 5)
    pred_res = d["pred_resnet50"].reshape(-1)
    pred_flb = d["pred_flb_se"].reshape(-1)
    pred_db = d["pred_db"].reshape(-1)
    sim_mat = d["sim_mat"]

    cm_res = build_confusion_matrix(y_true, pred_res, n_classes)
    cm_flb = build_confusion_matrix(y_true, pred_flb, n_classes)
    cm_db = build_confusion_matrix(y_true, pred_db, n_classes)

    sel_chars = []
    for a, b, _ in SELECTED_PAIRS:
        sel_chars.extend([a, b])
    sel_indices = [c2i[c] for c in sel_chars]

    mat_res = build_subset_row_norm_cm(cm_res, sel_indices)
    mat_flb = build_subset_row_norm_cm(cm_flb, sel_indices)
    mat_db = build_subset_row_norm_cm(cm_db, sel_indices)

    diag_res_mean = float(np.mean(np.diag(mat_res[:,: len(sel_chars)])))
    diag_flb_mean = float(np.mean(np.diag(mat_flb[:,: len(sel_chars)])))
    diag_db_mean = float(np.mean(np.diag(mat_db[:,: len(sel_chars)])))
    other_res_mean = float(np.mean(mat_res[:, -1]))
    other_flb_mean = float(np.mean(mat_flb[:, -1]))
    other_db_mean = float(np.mean(mat_db[:, -1]))

    plot_confusion_matrices(
        mat_res=mat_res,
        mat_db=mat_db,
        sel_chars=sel_chars,
        diag_res_mean=diag_res_mean,
        diag_db_mean=diag_db_mean,
        other_res_mean=other_res_mean,
        other_db_mean=other_db_mean,
        out_png=fig_path,
    )

    # Detailed pair-level stats across all 24 canonical pairs and the 6 plotted pairs
    pair_stats = []
    for a, b in ALL_24_PAIRS:
        ia, ib = c2i[a], c2i[b]
        n_pair = int(cm_res[ia].sum() + cm_res[ib].sum()) # 300
        acc_r = 100.0 * (cm_res[ia, ia] + cm_res[ib, ib]) / n_pair
        acc_f = 100.0 * (cm_flb[ia, ia] + cm_flb[ib, ib]) / n_pair
        acc_d = 100.0 * (cm_db[ia, ia] + cm_db[ib, ib]) / n_pair
        mut_r = int(cm_res[ia, ib] + cm_res[ib, ia])
        mut_d = int(cm_db[ia, ib] + cm_db[ib, ia])
        out_r = int(n_pair - cm_res[ia, ia] - cm_res[ib, ib] - mut_r)
        out_d = int(n_pair - cm_db[ia, ia] - cm_db[ib, ib] - mut_d)
        pair_stats.append({
            "pair": f"{a}-{b}",
            "sim": round(float(sim_mat[ia, ib]), 4),
            "resnet50_acc_pct": round(acc_r, 2),
            "flb_se_acc_pct": round(acc_f, 2),
            "db_acc_pct": round(acc_d, 2),
            "db_minus_res_acc_pct": round(acc_d - acc_r, 2),
            "resnet50_mutual_err_cnt": mut_r,
            "db_mutual_err_cnt": mut_d,
            "resnet50_out_of_pair_err_cnt": out_r,
            "db_out_of_pair_err_cnt": out_d,
            "resnet50_total_err_pct": round(100.0 - acc_r, 2),
            "db_total_err_pct": round(100.0 - acc_d, 2),
        })

    pair_stats_sorted = sorted(pair_stats, key=lambda x: x["db_minus_res_acc_pct"], reverse=True)
    pairs_improved = sum(1 for p in pair_stats if p["db_minus_res_acc_pct"] > 0)

    # Exact 6 plotted pairs summary
    plotted_keys = {f"{a}-{b}" for a, b, _ in SELECTED_PAIRS}
    plotted_stats = [p for p in pair_stats if p["pair"] in plotted_keys]

    # Overall 60-class error decomposition (same-family vs out-of-family)
    families = [
        ["晴", "睛", "请", "清", "情", "精"],
        ["体", "休", "做", "住", "注", "柱"],
        ["椅", "倚", "机", "材", "村", "析"],
        ["旱", "早", "草", "菜", "莱", "花"],
        ["问", "间", "闷", "闻", "闪", "闲"],
        ["国", "团", "因", "困", "回", "园"],
        ["治", "冶", "决", "诀", "快", "块"],
        ["折", "拆", "诉", "访", "仿", "防"],
        ["倍", "培", "赔", "部", "陪", "辨"],
        ["他", "她", "地", "池", "作", "昨"],
    ]
    char_to_fam = {c: fi for fi, fam in enumerate(families) for c in fam}

    def err_breakdown(cm):
        total = int(cm.sum())
        correct = int(np.trace(cm))
        in_fam = 0
        out_fam = 0
        for i in range(n_classes):
            for j in range(n_classes):
                if i == j:
                    continue
                if char_to_fam[chars[i]] == char_to_fam[chars[j]]:
                    in_fam += int(cm[i, j])
                else:
                    out_fam += int(cm[i, j])
        return {
            "correct_pct": round(100.0 * correct / total, 2),
            "in_family_err_pct": round(100.0 * in_fam / total, 2),
            "out_of_family_err_pct": round(100.0 * out_fam / total, 2),
            "in_family_err_cnt": in_fam,
            "out_of_family_err_cnt": out_fam,
        }

    report = {
        "source_predictions": "results/stat_significance_predictions.npz",
        "pooled_samples_total": int(len(y_true)),
        "samples_per_class": int(len(y_true) // n_classes),
        "selected_12_chars": sel_chars,
        "selected_12_summary": {
            "resnet50_mean_acc_pct": round(diag_res_mean, 2),
            "flb_se_mean_acc_pct": round(diag_flb_mean, 2),
            "db_mean_acc_pct": round(diag_db_mean, 2),
            "db_minus_res_acc_pct": round(diag_db_mean - diag_res_mean, 2),
            "resnet50_out_of_subset_err_pct": round(other_res_mean, 2),
            "flb_se_out_of_subset_err_pct": round(other_flb_mean, 2),
            "db_out_of_subset_err_pct": round(other_db_mean, 2),
            "out_of_subset_rel_reduction_pct": round(100.0 * (other_res_mean - other_db_mean) / other_res_mean, 2),
        },
        "plotted_6_pairs": plotted_stats,
        "all_24_pairs_improved_count": pairs_improved,
        "all_24_pairs_total": len(ALL_24_PAIRS),
        "all_24_pairs_sorted_by_gain": pair_stats_sorted,
        "full_60_class_error_decomposition": {
            "Only_ResNet50": err_breakdown(cm_res),
            "FLB_ResNet50_SE": err_breakdown(cm_flb),
            "DB_Classifier": err_breakdown(cm_db),
        },
        "figure_path": "results/confusion_matrix_fig11.png",
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== Confusion Matrix Analysis Complete ===")
    print(f"12-Class Mean Acc: ResNet-50={diag_res_mean:.2f}% | FLB={diag_flb_mean:.2f}% | DB={diag_db_mean:.2f}% (Gain={diag_db_mean-diag_res_mean:+.2f}%)")
    print(f"12-Class Out-of-Subset Error: ResNet-50={other_res_mean:.2f}% -> DB={other_db_mean:.2f}% (RelRed={100*(other_res_mean-other_db_mean)/other_res_mean:.1f}%)")
    print(f"60-Class Full Breakdown:")
    for k_m, v_m in report["full_60_class_error_decomposition"].items():
        print(f" {k_m:16s}: Correct={v_m['correct_pct']:.2f}% | In-Family Err={v_m['in_family_err_pct']:.2f}% ({v_m['in_family_err_cnt']}) | Out-of-Family Err={v_m['out_of_family_err_pct']:.2f}% ({v_m['out_of_family_err_cnt']})")
    print(f"Canonical 24 Pairs Improved: {pairs_improved}/{len(ALL_24_PAIRS)}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Fig: {fig_path}")


if __name__ == "__main__":
    main()
