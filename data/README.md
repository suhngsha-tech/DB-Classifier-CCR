# Benchmark Data Directory

To facilitate full experimental replicability in a single repository, this directory contains both **(A) self-contained cross-platform benchmark datasets ready for immediate execution** and **(B) official access links and split protocols for the five large-scale third-party public benchmarks** evaluated in the paper (Table 4).

---

## A. Self-Contained Data Included Directly in This Repository (`data/benchmarks/`)

All files below are already included in `data/benchmarks/` so reviewers can run the verification, perceptual validation, statistical significance, inference overhead, depth/cross-style robustness, confusion-matrix, and `.gnt` pipeline demo scripts immediately on **Linux, macOS, or Windows** without installing Chinese system fonts or downloading multi-gigabyte archives:

| File / Folder | Description | Used By |
| :--- | :--- | :--- |
| `perceptual_120_pairs.json` | 120 stratified Chinese character pairs (30 pairs/tier across Tiers 0–3) following Yeh & Li (2002) and Liu et al. (2011) | `scripts/04_validate_perceptual_sss.py` (Table 9) |
| `deep_ids_24_pairs.json` | 24 deep Chinese character pairs (12 similar, 12 unrelated) spanning IDS nesting depths 5–7 | `scripts/07_eval_depth_and_styles.py` (Section 5.5) |
| `confusable_60_classes.json` | 60 visually confusable Chinese characters across 10 structural families and 24 canonical Level-1 twin pairs | `scripts/05_eval_stat_significance.py`, `scripts/07_eval_depth_and_styles.py`, `scripts/09_plot_confusion_matrix.py` (Tables 11, 13, Fig. 11) |
| `rendered_glyphs_cache.npz` | Pre-rendered 32×32 normalized binary glyph tensors across 8 writing styles (KaiTi, Songti, Heiti, FangSong, Xingkai, ShuTi, Lishu, YaHei) for bit-for-bit cross-platform reproducibility | `src/glyph_renderer.py` (all scripts) |
| `sample_gnt_demo/` | Genuine CASIA-HWDB binary `.gnt` format writer-disjoint demo dataset (8 training writers / 2 held-out test writers × 60 confusable classes) | `scripts/03_train_full_benchmark.py --dataset gnt_demo` |

To regenerate or verify all files above from scratch:
```bash
python data/export_benchmarks.py
```

---

## B. Five Large-Scale Public Benchmarks (Paper Table 4)

Because the five full-scale third-party benchmarks total >25 GB and are distributed under their respective institutional licenses, please obtain the original files from their official repositories and place them under `data/` using the layout below. Every split strictly follows each dataset's official disjoint partitioning protocol (zero writer/street/book leakage):

1. **CASIA-HWDB 1.0–1.2** (Liu et al., ICDAR 2011)
   - Official source: [CASIA-HWDB Database (NLPR, CASIA)](http://www.nlpr.ia.ac.cn/databases/handwriting/Download.html)
   - Expected layout: `data/CASIA-HWDB1.1/train/*.gnt` (240 official training writers; 10% carved out automatically as writer-disjoint validation by `split_writer_files`) and `data/CASIA-HWDB1.1/test/*.gnt` (60 held-out test writers, 223,991 Level-1 Chinese samples).
2. **ICDAR13 Offline Isolated Chinese Competition Dataset** (Yin et al., ICDAR 2013)
   - Official source: [NLPR CASIA Competition Data](http://www.nlpr.ia.ac.cn/databases/handwriting/Download.html)
   - Expected layout: `data/ICDAR13/test/*.gnt` (60 unseen competition writers, 224,419 samples, reserved strictly as 100% held-out test).
3. **Printed Artistic** (Chen et al., IJCAI 2021)
   - Official source: [Zero-Shot Chinese Character Recognition (Stroke-Level Decomposition)](https://github.com/FudanVI/FudanOCR)
   - Expected layout: class-folder `data/PrintedArtistic/<char>/*.png` or CSV manifest `path,label` (105 stylized fonts × 3,755 Level-1 classes = 394,275 samples, 100% held-out cross-domain test).
4. **CTW (Chinese Text in the Wild)** (Yuan et al., JCST 2019)
   - Official source: [CTW Dataset Official Portal](https://ctwdataset.github.io/)
   - Expected layout: cropped character images under `data/CTW/train.csv` and `data/CTW/test.csv` (`path,label`), following the official street-disjoint 8:1:1 partition.
5. **CASIA-AHCDB (Ancient Handwritten Chinese Database)** (Xu et al., ICDAR 2019)
   - Official source: [CASIA-AHCDB (NLPR, CASIA)](http://www.nlpr.ia.ac.cn/databases/handwriting/Home.html)
   - Expected layout: `data/CASIA-AHCDB/train/` and `data/CASIA-AHCDB/test/` following the official book-disjoint (Style1) and period-disjoint (Style2) Basic/Enhanced splits.

### Running Full-Scale Training & Evaluation on Downloaded Public Datasets
```bash
# Example: Full-scale CASIA-HWDB1.1 training with Adadelta (Table 6 / Table 10)
python scripts/03_train_full_benchmark.py \
    --dataset casia_hwdb \
    --train-dir data/CASIA-HWDB1.1/train \
    --test-dir data/CASIA-HWDB1.1/test \
    --mode db_full \
    --weighting exponential \
    --optimizer adadelta --lr 1.0 --weight-decay 0.1 \
    --batch-size 256 --epochs 30 \
    --save-json results/casia_hwdb_run.json
```
