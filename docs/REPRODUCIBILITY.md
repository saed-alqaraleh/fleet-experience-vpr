# Reproducibility

## 1. Archived numerical evidence

Run the commands in the root README. The independent verifier operates read-only on the supplied records. It computes the following checks:

- Source and release SHA-256 checks; 336 main comparison rows and 72,924 April descriptor-frame rows.
- All 112 April accuracy vectors; 16 B1 witness configurations with fixed position errors, reconstructed from rank traces and geographic coordinates, using the original 100-quantile reporting sweep.
- 720 detour records and 20 aggregate groups with attainable-case counts preserved; selection means from the reconciled six-query results.
- All 208 primary replay summaries from individual drive values, and prior-only reference availability over the 2,288 replay records.
- Eighteen matched-position controls and the two primary paired effect estimates; score and threshold-transfer summaries.
- Six Industrial anchor/witness reporting pairs directly from stored scores and geographic errors, plus twenty-four accuracy entries from stored per-frame outputs.
- IDD summary checks, including the ResNet-101 two-reference disagreement comparison.

The verifier reads recorded bootstrap interval bounds; it does not regenerate P36 spatial bootstrap draws from unavailable chronological traces. Timing checks aggregate original measurements, not fresh profiling. The original scripts are kept separately from the independent verifier.

Generate the README figure with:

    python -m pip install -r requirements-figures.txt
    python scripts/plot_replay.py

Generated files go to outputs/ and do not replace frozen evidence.

## 2. Original experimental configuration

| Component | Configuration |
|---|---|
| Glen Shields imagery | 5 Hz, speed > 1 m/s; bottom 500 pixel rows removed; GNSS–INS poses |
| HOG | 960 × 540; 30-pixel cells; 1024-D PCA, reference imagery only |
| ResNet-101 | 2048-D pooled ImageNet features |
| MixVPR | official GSV-Cities ResNet-50, 4096-D |
| MegaLoc | official weights, 322 × 322 inputs, 8448-D |
| Single-frame prior | proportional diagonal ±300 frames; outside-band cost 3 |
| Forward path | F=2, h=∞; prior ±300 frames, forbidden cost ∞ |
| Windowed cut | eta=0.1, fine band K=30, coarse factor 3, coarse band 100, window 300, overlap 50 |
| Reporting | lambda=0.5, spread scale 25 m; weight 1; precision target 0.99 |
| Boreas / IDD geographic tolerance | 25 m / 10 m |
| Uncertainty | P36: consecutive 500 m blocks, 2,000 paired draws, seed 20261214 |
| CPU extraction | AMD EPYC 7B12; two threads; 200 April frames, batch four |
| CPU matching | recorded separate Intel Xeon two-thread workload; see environment record |

Boreas uses the study-specific route split, not the official localisation split. IDD keeps uncropped images and fits shared HOG PCA on d0. The June 17 traversal used to select the coarse factor also appears in the fixed-configuration replay. Reference availability, rather than alignment tuning, is chronological.

The 100-quantile sweep is used for clean selection/B1, IDD and Industrial. Replay and detours use the fuller archived segmentation frontier. Recall divides correct accepted frames by geographically eligible on-route frames; reporting decisions use visual cost and reference geotags, not query ground truth. Precision is evaluated using labels, and no reports correspond to zero recall. Threshold transfer is separately evaluated with earlier labels only.

## 3. Research code and authorized inputs

The source snapshots retain their original directory structure beneath source/core/, source/industrial/ and source/verification/. Multiple stage-specific mfvl modules are intentionally preserved; do not substitute one for another. They include historical matching, selection, detour, storage and extraction implementations, and P36 reporting analysis.

These are archival source snapshots, not an independently verified end-to-end installation. The original Colab-oriented entry points assume historical input layouts and archives. Their input manifests and hash checks specify expected bytes where available. Obtain authorized dataset inputs and official checkpoints separately (see DATA.md); use an isolated working directory for execution. Original benchmark images, full descriptor caches, raw IDD archives, and complete chronological pair/detour traces are not bundled here. Full reruns require those files or compatible regeneration. The checksum inventory concerns supplied files only.

For the original P36 analysis, the preserved source/verification/scripts/run.sh takes a local mounted Boreas_AutoRun root, stages input files specified in inputs.sha256, and writes results in an empty work directory. The original workflow requires Python 3.10+, NumPy, pandas, SciPy, libproj and a C compiler. This is distinct from the standalone CPU quick start.

For stage-specific execution, consult the preserved entry point arguments and input manifests in the respective source directories. No fresh descriptor extraction, GPU inference, full sequence matching run or wall-clock benchmark is needed to verify supplied numerical evidence.
