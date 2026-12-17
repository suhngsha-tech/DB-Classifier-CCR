"""
Similarity-Guided Double-Branch Classifier (DB-Classifier) with Multi-Level
Recursive Decomposition for Chinese Character Recognition.

Core library package:
  - ids_dictionary:       Six-category Chinese character structural taxonomy & recursive IDS dictionary
  - glyph_renderer:       Cross-platform 32x32 normalized binary glyph renderer & pre-rendered cache loader
  - similarity_algorithm: Multi-level recursive Chinese character similarity algorithm (Algorithm 1)
  - db_classifier:        PyTorch DB-Classifier architecture (FLB + SGB + HierarchicalSSCLoss / DWA)
  - datasets:             CASIA-HWDB/ICDAR13 .gnt loader, image-folder benchmark loaders & preprocessing
"""
