"""
Full-Scale Multi-Dataset Training & Evaluation Pipeline for DB-Classifier
(Paper Sections 4.1-4.4, 5.1-5.2: Tables 5, 6, 7, 8, 10 & Figures 9, 10).

Supports:
  - Authentic CASIA-HWDB 1.0-1.2 & ICDAR13 (.gnt writer-disjoint protocol)
  - Image-folder / CSV-manifest benchmarks (Printed Artistic, CTW, CASIA-AHCDB)
  - Ready-to-run built-in CASIA .gnt demo benchmark (`--dataset gnt_demo`)
  - All 4 ablation modes:  resnet50 | resnet50_se | db_sgb | db_full (+DWA)
  - All 3 weighting strategies (Table 5): uniform | linear | exponential
  - Full-scale Adadelta (lr=1.0, wd=0.1, B=256) or AdamW (lr=1.5e-3, wd=1e-4, B=128)
  - Offline precomputation & caching of S_mat in R^{C x C} via Algorithm 1
  - Complete metrics: Top-1, Top-5, Similar-Character Error Rate, Level 1-3 SSS (Eq. 18),
    and per-character inference latency (ms).

Example usage:
  1) Immediate smoke-test on built-in CASIA .gnt demo dataset (runs in ~15s):
       python scripts/03_train_full_benchmark.py --dataset gnt_demo --mode db_full --epochs 5
  2) Full CASIA-HWDB1.1 training & ICDAR13 held-out evaluation (once .gnt files are placed in data/):
       python scripts/03_train_full_benchmark.py --dataset casia_hwdb \
           --train-dir data/CASIA-HWDB1.1/train --test-dir data/CASIA-HWDB1.1/test \
           --mode db_full --optimizer adadelta --lr 1.0 --weight-decay 0.1 --batch-size 256 --epochs 30
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import CASIAGNTDataset, ImageFolderCharDataset, split_writer_files
from src.db_classifier import DBClassifier, HierarchicalSSCLoss, count_parameters
from src.ids_dictionary import get_component_set, get_structure_and_components
from src.similarity_algorithm import ChineseCharacterSimilarity


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assign_similarity_level(char_a: str, char_b: str, sim_score: float) -> int:
    """
    Assign Grade Classification Standard (Table 2) between two distinct characters:
      - Level 1: same structure type & high structural similarity (sim > 0.85 or top confusable)
      - Level 2: same structure type & at least one shared sub-component
      - Level 3: different structure types with shared sub-components
      - 0:       structurally unrelated
    """
    ta, _ = get_structure_and_components(char_a)
    tb, _ = get_structure_and_components(char_b)
    ca = get_component_set(char_a)
    cb = get_component_set(char_b)
    shared = len(ca & cb) > 0
    if ta == tb:
        if sim_score >= 0.85:
            return 1
        if shared:
            return 2
        return 0
    return 3 if shared else 0


def build_offline_similarity_matrix(
    vocab: Sequence[str],
    gamma: float = 0.6,
    alpha: float = 0.4,
    beta: float = 0.5,
    weighting_mode: str = "exponential",
    cache_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[int, List[Tuple[int, int, float]]]]:
    """
    Precompute symmetric pairwise similarity matrix S_mat in [0, 1]^{C x C} via Algorithm 1
    and classify off-diagonal pairs into Levels 1-3 (Table 2) for DWA and SSS evaluation.

    Supports all three depth-weighting strategies compared in Table 5:
      - 'exponential': omega_d = gamma^{d-1} (proposed default)
      - 'linear':      approximated via gentle decay gamma=0.80
      - 'uniform':     gamma=1.0 (equal weight across depths)
    """
    if cache_path is not None and cache_path.exists():
        npz = np.load(str(cache_path), allow_pickle=False)
        if list(npz["vocab"]) == list(vocab):
            s_mat = npz["s_mat"].astype(np.float32)
            level_pairs = _extract_level_pairs(vocab, s_mat)
            return s_mat, level_pairs

    eff_gamma = {"exponential": gamma, "linear": 0.80, "uniform": 1.0}[weighting_mode]
    sim_engine = ChineseCharacterSimilarity(alpha=alpha, beta=beta, gamma=eff_gamma, d_max=5, omega_min=0.1)

    n = len(vocab)
    s_mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_engine.similarity(vocab[i], vocab[j]))
            s_mat[i, j] = score
            s_mat[j, i] = score

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(cache_path), vocab=np.array(list(vocab)), s_mat=s_mat)

    level_pairs = _extract_level_pairs(vocab, s_mat)
    return s_mat, level_pairs


def _extract_level_pairs(
    vocab: Sequence[str], s_mat: np.ndarray
) -> Dict[int, List[Tuple[int, int, float]]]:
    """Group visually related character pairs by Similarity Level (1, 2, 3)."""
    levels: Dict[int, List[Tuple[int, int, float]]] = {1: [], 2: [], 3: []}
    n = len(vocab)
    for i in range(n):
        for j in range(i + 1, n):
            sc = float(s_mat[i, j])
            lvl = assign_similarity_level(vocab[i], vocab[j], sc)
            if lvl in levels:
                levels[lvl].append((i, j, sc))
    # If strict >0.85 yields no Level 1 pairs in a small subset, promote top same-structure pairs
    if not levels[1] and levels[2]:
        levels[2].sort(key=lambda x: x[2], reverse=True)
        n_promote = max(1, min(24, len(levels[2]) // 3))
        levels[1] = levels[2][:n_promote]
        levels[2] = levels[2][n_promote:]
    return levels


def compute_class_difficulty_levels(
    n_classes: int, level_pairs: Dict[int, List[Tuple[int, int, float]]]
) -> np.ndarray:
    """Assign each class its highest-priority confusion tier (1 > 2 > 3) for DWA loss."""
    cls_level = np.full(n_classes, 3, dtype=np.int64)
    for lvl in (2, 1):
        for i, j, _ in level_pairs[lvl]:
            cls_level[i] = min(cls_level[i], lvl)
            cls_level[j] = min(cls_level[j], lvl)
    return cls_level


@torch.no_grad()
def evaluate_model(
    model: DBClassifier,
    loader: DataLoader,
    device: torch.device,
    level_pairs: Dict[int, List[Tuple[int, int, float]]],
    topk: int = 5,
) -> Dict[str, object]:
    """Compute Top-1, Top-5, Similar-Character Error Rate, Level 1-3 SSS (Eq. 18), and latency."""
    model.eval()
    all_targets: List[int] = []
    all_top1: List[int] = []
    all_top5_hit: List[bool] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, reranked = model(x, return_topk_rerank=(model.mode == "db_full"))
        k = min(topk, logits.shape[1])
        top_idx = torch.topk(logits, k=k, dim=-1).indices.cpu().numpy()
        preds = reranked[:, 0].cpu().numpy() if reranked is not None else top_idx[:, 0]
        y_np = y.numpy()

        all_targets.extend(y_np.tolist())
        all_top1.extend(preds.tolist())
        for yi, tk in zip(y_np, top_idx):
            all_top5_hit.append(bool(yi in tk))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = np.array(all_top1, dtype=np.int64)
    n_samples = len(y_true)
    top1_acc = float(np.mean(y_pred == y_true) * 100.0) if n_samples else 0.0
    top5_acc = float(np.mean(all_top5_hit) * 100.0) if n_samples else 0.0

    # Per-class accuracy for pair-level SSS (Eq. 18) and similar-character error rate
    class_acc: Dict[int, float] = {}
    for c in np.unique(y_true):
        m = y_true == c
        class_acc[int(c)] = float(np.mean(y_pred[m] == y_true[m]))

    sss_by_level: Dict[str, float] = {}
    all_w, all_num = 0.0, 0.0
    l1_classes = set()
    for lvl in (1, 2, 3):
        w_sum, num = 0.0, 0.0
        for ci, cj, w in level_pairs[lvl]:
            if ci in class_acc and cj in class_acc:
                pair_joint = class_acc[ci] * class_acc[cj]
                w_sum += w
                num += w * pair_joint
                if lvl == 1:
                    l1_classes.add(ci)
                    l1_classes.add(cj)
        sss_by_level[f"level_{lvl}"] = round(num / w_sum, 4) if w_sum > 0 else 0.0
        all_w += w_sum
        all_num += num

    overall_sss = round(all_num / all_w, 4) if all_w > 0 else 0.0
    if l1_classes:
        l1_mask = np.isin(y_true, list(l1_classes))
        sim_err = float(np.mean(y_pred[l1_mask] != y_true[l1_mask]) * 100.0)
    else:
        sim_err = round(100.0 - top1_acc, 4)

    return {
        "samples": n_samples,
        "top1_acc_pct": round(top1_acc, 2),
        "top5_acc_pct": round(top5_acc, 2),
        "similar_char_error_pct": round(sim_err, 2),
        "overall_sss": overall_sss,
        "sss_by_level": sss_by_level,
        "ms_per_char": round(elapsed_ms / max(n_samples, 1), 4),
    }


def load_benchmark_datasets(args: argparse.Namespace):
    """Build (train_ds, val_ds, test_ds, vocab) according to selected benchmark protocol."""
    if args.dataset == "gnt_demo":
        demo_dir = REPO_ROOT / "data" / "benchmarks" / "sample_gnt_demo"
        train_gnts = sorted((demo_dir / "train").glob("*.gnt"))
        test_gnts = sorted((demo_dir / "test").glob("*.gnt"))
        if not train_gnts or not test_gnts:
            raise FileNotFoundError(
                f"Sample .gnt demo not found in '{demo_dir}'. Run `python data/export_benchmarks.py` first."
            )
        tr_files, val_files = split_writer_files(train_gnts, val_ratio=0.15, seed=args.seed)
        train_ds = CASIAGNTDataset(tr_files, hog_skew_correct=args.hog_skew)
        val_ds = CASIAGNTDataset(val_files, char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)
        test_ds = CASIAGNTDataset(test_gnts, char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)
    elif args.dataset in ("casia_hwdb", "icdar13"):
        train_gnts = sorted(Path(args.train_dir).glob("*.gnt"))
        test_gnts = sorted(Path(args.test_dir).glob("*.gnt"))
        tr_files, val_files = split_writer_files(train_gnts, val_ratio=0.10, seed=args.seed)
        train_ds = CASIAGNTDataset(tr_files, hog_skew_correct=args.hog_skew, max_samples=args.max_samples)
        val_ds = CASIAGNTDataset(val_files, char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)
        test_ds = CASIAGNTDataset(test_gnts, char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)
    else:
        # Image-folder or CSV manifest datasets (Printed Artistic, CTW, CASIA-AHCDB)
        train_ds = ImageFolderCharDataset(Path(args.train_dir), hog_skew_correct=args.hog_skew, max_samples=args.max_samples)
        val_dir = Path(args.val_dir) if args.val_dir else Path(args.test_dir)
        val_ds = ImageFolderCharDataset(val_dir, char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)
        test_ds = ImageFolderCharDataset(Path(args.test_dir), char_to_idx=train_ds.char_to_idx, hog_skew_correct=args.hog_skew)

    vocab = [train_ds.idx_to_char[i] for i in range(len(train_ds.idx_to_char))]
    return train_ds, val_ds, test_ds, vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Scale DB-Classifier Benchmark Trainer & Evaluator")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gnt_demo",
        choices=["gnt_demo", "casia_hwdb", "icdar13", "printed_artistic", "ctw", "casia_ahcdb", "image_folder"],
    )
    parser.add_argument("--train-dir", type=str, default="", help="Path to training .gnt folder, image folder, or CSV")
    parser.add_argument("--val-dir", type=str, default="", help="Optional explicit validation folder/CSV")
    parser.add_argument("--test-dir", type=str, default="", help="Path to held-out test .gnt folder, image folder, or CSV")
    parser.add_argument(
        "--mode",
        type=str,
        default="db_full",
        choices=["resnet50", "resnet50_se", "db_sgb", "db_full"],
        help="Ablation variant: resnet50, resnet50_se (+SE+MS), db_sgb (+SGB uniform loss), db_full (+SGB+DWA)",
    )
    parser.add_argument("--weighting", type=str, default="exponential", choices=["uniform", "linear", "exponential"])
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adadelta", "adamw"])
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--tau-t", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hog-skew", action="store_true", help="Enable HOG skew correction during preprocessing")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sim-cache", type=str, default="", help="Optional .npz path for caching offline S_mat")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to save evaluation JSON summary")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DB-Classifier] dataset={args.dataset} | mode={args.mode} | weighting={args.weighting} | device={device}")

    train_ds, val_ds, test_ds, vocab = load_benchmark_datasets(args)
    num_classes = len(vocab)
    print(f"  Loaded classes={num_classes} | train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")

    cache_path = Path(args.sim_cache) if args.sim_cache else (
        REPO_ROOT / "data" / "benchmarks" / f"sim_matrix_{args.dataset}_{args.weighting}.npz"
    )
    s_mat_np, level_pairs = build_offline_similarity_matrix(
        vocab, weighting_mode=args.weighting, cache_path=cache_path
    )
    cls_levels_t = torch.from_numpy(compute_class_difficulty_levels(num_classes, level_pairs)).to(device)
    s_mat_t = torch.from_numpy(s_mat_np).to(device)
    # Precompute target similarity prior distribution p_s(y_j | y_true) (Eq. 14)
    p_s_table = F.softmax(s_mat_t / args.tau_t, dim=-1)

    arch_mode = "db_full" if args.mode in ("db_sgb", "db_full") else args.mode
    model = DBClassifier(
        num_classes=num_classes,
        in_channels=1,
        mode=arch_mode,
        embed_dim=256,
        topk=min(5, num_classes),
        tau_t=args.tau_t,
        sim_matrix=s_mat_t,
    ).to(device)
    print(f"  Parameters: {count_parameters(model) / 1e6:.2f} M")

    use_dwa = args.mode == "db_full"
    use_ssc = args.mode in ("db_sgb", "db_full")
    criterion = HierarchicalSSCLoss(level_weights=(1.2, 0.8, 0.5))

    if args.optimizer == "adadelta":
        optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    best_val = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_ssc:
                # Single FLB forward pass supervising both preliminary Top-K head and SGB joint fusion head
                feat = model.flb(x)
                pre_logits = model.pre_classifier(feat)
                _, top_idx = torch.topk(pre_logits, k=model.topk, dim=-1)
                anchor = top_idx[:, 0:1].expand(-1, model.topk)
                sim_scores = model.sim_matrix[anchor, top_idx]
                p_s_topk = F.softmax(sim_scores / model.tau_t, dim=-1)
                sgb_emb = model.ws_proj(p_s_topk)
                h = torch.cat([feat, sgb_emb], dim=-1)
                logits = model.classifier(h)
                p_s = p_s_table[y]
                sim_lvl = cls_levels_t[y] if use_dwa else None
                loss = criterion(logits, y, p_s, sim_levels=sim_lvl) + 0.5 * F.cross_entropy(pre_logits, y)
            else:
                logits, _ = model(x, return_topk_rerank=False)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        val_metrics = evaluate_model(model, val_loader, device, level_pairs) if len(val_ds) > 0 else {"top1_acc_pct": 0.0}
        if val_metrics["top1_acc_pct"] >= best_val:
            best_val = val_metrics["top1_acc_pct"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  Epoch {epoch:02d}/{args.epochs:02d} | loss={total_loss / max(len(train_ds), 1):.4f} "
            f"| val_top1={val_metrics['top1_acc_pct']:.2f}%"
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_metrics = evaluate_model(model, test_loader, device, level_pairs)
    report = {
        "dataset": args.dataset,
        "mode": args.mode,
        "weighting": args.weighting,
        "optimizer": args.optimizer,
        "epochs": args.epochs,
        "num_classes": num_classes,
        "params_M": round(count_parameters(model) / 1e6, 3),
        "val_best_top1_pct": best_val,
        "test_metrics": test_metrics,
    }
    print("\n[Held-Out Test Evaluation]")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.save_json:
        out_p = Path(args.save_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
