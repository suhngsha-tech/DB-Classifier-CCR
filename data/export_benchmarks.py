"""
Export Self-Contained Cross-Platform Benchmark Data & CASIA .gnt Demo Pack.

Creates inside `data/benchmarks/`:
  1) perceptual_120_pairs.json    - 120-pair four-tier psycholinguistic benchmark (Table 9)
  2) deep_ids_24_pairs.json       - 24 deep recursive IDS character pairs, depths 5-7 (Section 5.5)
  3) confusable_60_classes.json   - 60 visually confusable classes & 24 canonical Level-1 pairs (Tables 11, 13, Fig. 11)
  4) rendered_glyphs_cache.npz    - Pre-rendered 32x32 binary glyphs across 8 styles for cross-platform execution
  5) sample_gnt_demo/             - Genuine CASIA-HWDB binary .gnt format writer-disjoint demo (8 train / 2 test writers)
"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import write_gnt_file
from src.glyph_renderer import FONT_CANDIDATES, invalidate_precomputed_cache, render_glyph_32x32
from src.ids_dictionary import IDS_MAP, get_component_set, get_tree_depth


def _load_script_module(script_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    out_dir = REPO_ROOT / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    mod_sss = _load_script_module(REPO_ROOT / "scripts" / "04_validate_perceptual_sss.py", "mod_sss")
    mod_ds = _load_script_module(REPO_ROOT / "scripts" / "07_eval_depth_and_styles.py", "mod_ds")
    mod_cm = _load_script_module(REPO_ROOT / "scripts" / "09_plot_confusion_matrix.py", "mod_cm")
    mod_pg = _load_script_module(REPO_ROOT / "scripts" / "08_validate_param_generalization.py", "mod_pg")
    mod_v1 = _load_script_module(REPO_ROOT / "scripts" / "01_verify_algorithm.py", "mod_v1")

    # 1. Export 120-pair four-tier psycholinguistic benchmark
    perceptual_records = []
    tier_lists = [
        (3, "Same structure + near-identical components (Level 1)", mod_sss.TIER_3_HIGH_CONFUSION),
        (2, "Same structure + shared radical (Level 2)", mod_sss.TIER_2_SAME_STRUCT_RADICAL),
        (1, "Different structure + shared sub-components (Level 3)", mod_sss.TIER_1_DIFF_STRUCT_SHARED),
        (0, "Unrelated control pairs", mod_sss.TIER_0_UNRELATED),
    ]
    all_chars: Set[str] = set()
    for tier_id, desc, pairs in tier_lists:
        for a, b in pairs:
            perceptual_records.append({"tier": tier_id, "tier_description": desc, "char_a": a, "char_b": b})
            all_chars.update([a, b])

    (out_dir / "perceptual_120_pairs.json").write_text(
        json.dumps(
            {
                "description": "120-pair four-tier psycholinguistic visual-similarity benchmark (30 pairs/tier)",
                "references": ["Yeh & Li (2002)", "Liu et al. (2011)"],
                "total_pairs": len(perceptual_records),
                "pairs": perceptual_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Export 24 deep IDS character pairs (depths 5-7)
    deep_records = []
    for a, b in mod_ds.DEEP_SIMILAR_PAIRS:
        deep_records.append(
            {"label": "similar", "char_a": a, "char_b": b, "depth_a": get_tree_depth(a), "depth_b": get_tree_depth(b)}
        )
        all_chars.update([a, b])
    for a, b in mod_ds.DEEP_UNRELATED_PAIRS:
        deep_records.append(
            {"label": "unrelated", "char_a": a, "char_b": b, "depth_a": get_tree_depth(a), "depth_b": get_tree_depth(b)}
        )
        all_chars.update([a, b])

    (out_dir / "deep_ids_24_pairs.json").write_text(
        json.dumps(
            {
                "description": "24 deep Chinese character pairs (12 similar, 12 unrelated) spanning IDS depths 5-7",
                "total_pairs": len(deep_records),
                "pairs": deep_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Export 60-class confusable multi-style benchmark specification
    confusable_chars = list(mod_ds.CONFUSABLE_60_CHARS)
    all_chars.update(confusable_chars)
    for a, b in mod_cm.ALL_24_PAIRS:
        all_chars.update([a, b])

    (out_dir / "confusable_60_classes.json").write_text(
        json.dumps(
            {
                "description": "60 visually confusable Chinese character classes across 10 structural families with 24 canonical Level-1 twin pairs",
                "num_classes": len(confusable_chars),
                "classes": confusable_chars,
                "canonical_24_level1_pairs": [[a, b] for a, b in mod_cm.ALL_24_PAIRS],
                "plotted_6_confusion_matrix_pairs": [
                    {"char_a": a, "char_b": b, "structure": st} for a, b, st in mod_cm.SELECTED_PAIRS
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Collect all characters and recursive sub-components referenced anywhere across scripts
    for k, (_, comps) in IDS_MAP.items():
        all_chars.add(k)
        all_chars.update(comps)
    for attr in ("SIMILAR_PAIRS_30", "UNRELATED_PAIRS_30"):
        if hasattr(mod_pg, attr):
            for pair in getattr(mod_pg, attr):
                all_chars.update(pair[:2])
    # Expand recursive component sets so every leaf/sub-component is cached too
    expanded: Set[str] = set(all_chars)
    for ch in list(all_chars):
        expanded.update(get_component_set(ch))
    sorted_chars = sorted(expanded)

    # 4. Pre-render 32x32 canonical binary glyphs across all 8 styles for cross-platform use
    styles = list(FONT_CANDIDATES.keys())
    keys = []
    glyph_list = []
    for st in styles:
        for ch in sorted_chars:
            arr = render_glyph_32x32(ch, style=st, use_precomputed=False)
            keys.append(f"{st}:{ch}")
            glyph_list.append((arr >= 0.5).astype(np.uint8))

    cache_path = out_dir / "rendered_glyphs_cache.npz"
    np.savez_compressed(
        str(cache_path),
        keys=np.array(keys),
        glyphs=np.stack(glyph_list, axis=0),
    )
    invalidate_precomputed_cache()

    # 5. Export genuine CASIA .gnt writer-disjoint demo pack (8 train writers + 2 test writers)
    demo_dir = out_dir / "sample_gnt_demo"
    rng = np.random.default_rng(2025)
    train_styles = ["kaiti", "songti", "heiti", "fangsong"]
    test_styles = ["kaiti", "fangsong", "xingkai"]

    for w_idx in range(1, 9):
        samples = []
        base_style = train_styles[(w_idx - 1) % len(train_styles)]
        for ch in confusable_chars:
            for _ in range(3):
                rot = float(rng.uniform(-5.0, 5.0))
                alpha = float(rng.uniform(0.4, 1.4))
                glyph = render_glyph_32x32(
                    ch, style=base_style, rotation_deg=rot, elastic_alpha=alpha, rng=rng, use_precomputed=True
                )
                # Store in authentic CASIA .gnt convention: uint8 grayscale (255=bg, 0=ink)
                gnt_img = ((1.0 - glyph) * 255.0).astype(np.uint8)
                samples.append((ch, gnt_img))
        write_gnt_file(demo_dir / "train" / f"writer_{w_idx:03d}.gnt", samples)

    for w_idx in range(9, 11):
        samples = []
        base_style = test_styles[(w_idx - 9) % len(test_styles)]
        for ch in confusable_chars:
            for _ in range(3):
                rot = float(rng.uniform(-7.0, 7.0))
                alpha = float(rng.uniform(0.8, 1.8))
                glyph = render_glyph_32x32(
                    ch, style=base_style, rotation_deg=rot, elastic_alpha=alpha, rng=rng, use_precomputed=True
                )
                gnt_img = ((1.0 - glyph) * 255.0).astype(np.uint8)
                samples.append((ch, gnt_img))
        write_gnt_file(demo_dir / "test" / f"writer_{w_idx:03d}.gnt", samples)

    print(f"Exported {len(perceptual_records)} perceptual pairs -> perceptual_120_pairs.json")
    print(f"Exported {len(deep_records)} deep IDS pairs       -> deep_ids_24_pairs.json")
    print(f"Exported {len(confusable_chars)} confusable classes   -> confusable_60_classes.json")
    print(f"Exported {len(keys)} cached glyphs ({len(sorted_chars)} chars x {len(styles)} styles) -> {cache_path.name} ({cache_path.stat().st_size / 1024:.1f} KB)")
    print(f"Exported CASIA .gnt demo (8 train writers, 2 test writers) -> {demo_dir}")


if __name__ == "__main__":
    main()
