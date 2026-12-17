# Similarity-Guided Double-Branch Classifier with Multi-Level Recursive Decomposition for Chinese Character Recognition

Official reproducible code and benchmark data repository for the paper:

> **Similarity-Guided Double-Branch Classifier with Multi-Level Recursive Decomposition for Chinese Character Recognition**  
> Li Zhao, Suhang Sha, Syed Baqar Hussain, and Amber Sultan

This repository consolidates **both the complete source code and the benchmark data/preparation scripts in one location** to ensure full experimental replicability across Linux, macOS, and Windows.

---

## 1. Repository Structure

```text
DB-Classifier-CCR/
├── README.md                                # Overview & step-by-step reproduction guide
├── LICENSE                                  # MIT License
├── requirements.txt                         # Python package dependencies
├── src/                                     # Core reusable library
│   ├── __init__.py
│   ├── ids_dictionary.py                    # Six-category structure taxonomy & recursive IDS dictionary
│   ├── glyph_renderer.py                    # Cross-platform 32x32 glyph renderer (uses pre-rendered cache)
│   ├── similarity_algorithm.py              # Algorithm 1: multi-level recursive similarity (HOG/DTW/MWM)
│   ├── db_classifier.py                     # PyTorch DB-Classifier (FLB + SGB Eq. 17 + DWA Eqs. 14-16)
│   └── datasets.py                          # CASIA .gnt binary loader, image-folder loader & preprocessing
├── scripts/                                 # Ordered, self-contained experiment scripts
│   ├── 01_verify_algorithm.py               # Algorithm 1 mathematical invariant & unit-test suite
│   ├── 02_grid_search_parameters.py         # 6^3=216 -> 156 feasible simplex grid search (Table 3)
│   ├── 03_train_full_benchmark.py           # Full-scale benchmark trainer/evaluator (Tables 5-8, 10)
│   ├── 04_validate_perceptual_sss.py        # 120-pair psycholinguistic SSS validation (Table 9)
│   ├── 05_eval_stat_significance.py         # Five-seed paired t-test & McNemar significance (Table 11)
│   ├── 06_benchmark_inference.py            # Controlled GPU (FP32/FP16) & CPU SGB overhead (Table 12)
│   ├── 07_eval_depth_and_styles.py          # >5-level depth sweep & 6-style zero-shot test (Table 13)
│   ├── 08_validate_param_generalization.py  # Cross-domain parameter generalization (Section 5.5)
│   └── 09_plot_confusion_matrix.py          # Challenging-pair confusion matrix & figure (Fig. 11)
├── data/                                    # Data & dataset access protocols
│   ├── README.md                            # Self-contained data guide & official 5-benchmark links
│   ├── export_benchmarks.py                 # Re-generates all self-contained packs in data/benchmarks/
│   └── benchmarks/                          # Ready-to-run cross-platform benchmark data (included)
│       ├── perceptual_120_pairs.json        # 120 four-tier psycholinguistic pairs (Table 9)
│       ├── deep_ids_24_pairs.json           # 24 deep recursive IDS pairs, depths 5-7 (Section 5.5)
│       ├── confusable_60_classes.json       # 60 confusable classes & 24 Level-1 twin pairs
│       ├── rendered_glyphs_cache.npz        # 3,528 pre-rendered 32x32 glyphs (441 chars x 8 styles)
│       └── sample_gnt_demo/                 # Writer-disjoint CASIA .gnt demo dataset (8 train / 2 test)
└── results/                                 # Archived JSON/CSV/NPZ experimental outputs
```

---

## 2. Environment Setup

Tested with **Python 3.12**, **PyTorch 2.2.2 + CUDA 11.8** (also runs on CPU for non-training or demo runs):

```bash
pip install -r requirements.txt
```

Because `data/benchmarks/rendered_glyphs_cache.npz` pre-caches all 32×32 canonical binary glyph tensors across all 8 font styles, **no local Chinese system fonts are required on Linux, macOS, or Windows** to reproduce the benchmarks.

---

## 3. Reproducing Paper Results (Table & Figure Map)

| Paper Section / Artifact | Script Command | Primary Output |
| :--- | :--- | :--- |
| **Algorithm 1 invariants** (Section 3.2.2) | `python scripts/01_verify_algorithm.py` | `results/algorithm_verification.json` |
| **Grid search & sensitivity** (Section 3.2.2, Table 3) | `python scripts/02_grid_search_parameters.py` | `results/grid_search_156_feasible.csv`, `results/grid_search_216_summary.json` |
| **Full-scale .gnt pipeline demo** (Tables 5–8, 10) | `python scripts/03_train_full_benchmark.py --dataset gnt_demo --mode db_full --epochs 5` | Console JSON / `--save-json` |
| **Perceptual & SSS validation** (Section 5.2, Table 9) | `python scripts/04_validate_perceptual_sss.py` | `results/perceptual_sss_validation.json` |
| **Five-seed statistical significance** (Section 5.3, Table 11) | `python scripts/05_eval_stat_significance.py` | `results/stat_significance_5seed.json`, `results/stat_significance_predictions.npz` |
| **Controlled GPU/CPU SGB latency** (Section 5.4, Table 12) | `python scripts/06_benchmark_inference.py` | `results/inference_overhead_benchmark.json` |
| **Depth >5 & 6-style robustness** (Section 5.5, Table 13) | `python scripts/07_eval_depth_and_styles.py` | `results/depth_and_style_robustness.json` |
| **Cross-domain parameter generalization** (Section 5.5) | `python scripts/08_validate_param_generalization.py` | `results/param_generalization_5domains.json` |
| **Confusion-matrix error analysis** (Section 5.6, Fig. 11) | `python scripts/09_plot_confusion_matrix.py` | `results/confusion_matrix_analysis.json`, `results/confusion_matrix_fig11.png` |

---

## 4. Running on Full-Scale Public Datasets

All five public benchmarks evaluated in the paper (**CASIA-HWDB 1.0–1.2**, **ICDAR13**, **Printed Artistic**, **CTW**, and **CASIA-AHCDB**) follow their official writer-, street-, or book-/period-disjoint protocols (Table 4). See [`data/README.md`](data/README.md) for official download links, folder layouts, and exact commands for `scripts/03_train_full_benchmark.py` across all four ablation variants (`resnet50`, `resnet50_se`, `db_sgb`, `db_full`) and all three weighting strategies (`uniform`, `linear`, `exponential`).

---

## 5. License

This project is released under the [MIT License](LICENSE).
