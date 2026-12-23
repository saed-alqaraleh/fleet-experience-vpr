# Descriptor, alignment or stored experience?
### Engineering decisions for visual localisation of fleet vehicles on fixed routes

**Route knowledge bases · Evidence-based position reporting · Descriptor-aware experience retention**

Fixed-route fleets accumulate visual experience with every traversal. The engineering challenge is to decide how that experience should be represented, consulted and retained. This research separates **position estimation** from **verification**: a designated anchor supplies the position estimate, while witness drives contribute evidence to the reporting decision. The resulting architecture enables verification and storage policies to be compared under identical position estimates.

The research evaluates HOG, ResNet-101, MixVPR and MegaLoc on two Toronto routes and in dense Hyderabad traffic. It connects representation cost, sequence alignment, high-precision reporting, off-route rejection and chronological experience retention under a common experimental framework.

## Research at a glance

| Engineering decision | Measured evidence |
|---|---|
| Retain one recent witness with the April anchor | Mean recall at 99% precision increases from **65.45% to 85.35%** for HOG and **39.51% to 75.54%** for ResNet-101, with identical position estimates. |
| Allocate matching computation to a two-drive store | Matching time decreases by **70.8%** (HOG) and **75.8%** (ResNet-101) relative to retaining all preceding drives and selecting two ranked witnesses. |
| Use same-evening experience under demanding appearance change | On the more challenging Industrial night-snow traversal, two witnesses increase recall from **68.1% to 84.3%** for MixVPR and **86.1% to 90.0%** for MegaLoc. |
| Keep alternative verification scores separable from localisation | Seven scores are compared under matched positions and witness identities; the relative benefit of retention policies depends on the agreement score. |

The replay results average nine consecutive Glen Shields traversals. Recall denotes the attainable correct-reporting fraction at **99% empirical precision**, not a deployment-time guarantee. The same-evening results use the screened 17:18 traversal; the supplementary 17:01 traversal is also included.

![Matched-position verification and matching computation](figures/replay.png)

*The same April anchor supplies positions in the reporting comparison. Matching times compare the complete retention policies over replay drives 4–12; descriptor extraction and reporting evaluation are excluded.*

## Framework

```mermaid
flowchart LR
 Q[New traversal] --> A[Align to designated anchor]
 Q --> W[Align to selected witnesses]
 K[Stored experience] --> A
 K --> W
 A --> P[Anchor positions and costs]
 P --> V[Verification score]
 W --> V
 V --> C[Binary-chain reporting decision]
 P --> C
 C --> E[Report or withhold anchor position]
 Q --> R[Chronological retention policy]
 R --> K
```

An anchor's matched frame and matching cost define the position estimate. Witness geotags contribute to the agreement score without replacing that position. The primary verification score adds the clipped anchor cost to the median distance from the matched positions to their medoid, scaled by 25 m and capped at two. A binary-chain objective trades reporting cost against a threshold and a transition penalty (0.5). The ordered evidence supports drive-level decision reconstruction and independent reassessment of reporting rules.

The position-estimation configuration uses windowed minimum-cut alignment with coarse-to-fine centring (300-frame windows, 50-frame overlap). It is held fixed across the principal verification and retention comparisons. The study concerns the engineering role of stored experience, distinct from the companion study's whole-drive alignment optimization.

## Quick start — verify the archived evidence

From the repository root, use Python 3.11+ and the pinned numerical dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify.py
python -m unittest discover -s tests -v
```

The CPU workflow checks the released SHA-256 inventory and source fingerprints, reconstructs the April-reference accuracy vectors, replays four-query witness scores from saved match indices and geotags, aggregates stored-drive selection, detour and chronological replay records, checks threshold-transfer summaries, and recomputes Industrial reporting decisions from stored per-frame scores. It requires no dataset download, pretrained checkpoint or GPU. Full input-to-descriptor and matching replication is a separate workflow; see [reproducibility](docs/REPRODUCIBILITY.md).

## Experiments

| Evaluation | Protocol | Evidence |
|---|---|---|
| Glen Shields descriptor and alignment | Four queries × three sunny references; 25 m tolerance | [Matching records](results/core/A_main.csv) · [April frame errors](results/core/A_perframe_april.csv) |
| Offline stored-drive selection | Six queries, eleven candidates each | [Reconciled selection](evidence/selection/D2_selection_reconciled.csv) |
| Witness verification and route departures | Four clean queries; 36 spliced detours | [Verification](results/core/B1_trust.csv) · [Detours](results/core/B2_detours.csv) |
| Chronological experience retention | Drives 4–12; only preceding drives available for matching | [Per-drive replay](results/core/D3_replay_per_drive.csv) · [Matched-position control](results/verification/P36_control_per_drive.csv) |
| Threshold transfer | Eight target drives; thresholds estimated using earlier drives | [Transfer records](results/verification/P36_transfer.csv) |
| Hyderabad, IDD Multimodal | Three same-day traversals; 10 m tolerance | [Evaluation records](results/core/C_idd.csv) |
| Industrial night snowfall | Two traversals; 25 m tolerance | [Accuracy](evidence/industrial/hard_main_combined.csv) · [Verification](evidence/industrial/hard_trust_combined.csv) |

### Chronological retention: positions held fixed

| Descriptor | April anchor | Anchor + recent witness | Gain (percentage points) | 95% paired spatial interval | Matching time: retain all → two drives |
|---|---:|---:|---:|---:|---:|
| HOG | 65.45% | 85.35% | **19.90** | [7.18, 27.60] | 196.90 → 57.46 s |
| ResNet-101 | 39.51% | 75.54% | **36.03** | [19.14, 38.46] | 325.86 → 78.88 s |

Intervals are conditional on observed drives and saved matches, using 2,000 paired resamples of 500 m spatial blocks. MixVPR and MegaLoc attain their aligned accuracy ceilings with the April anchor alone on this replay. The HOG interval comparing the two-drive policy against retaining all drives includes zero; the computational saving is measured separately. The chronological replay holds alignment settings fixed, including a June traversal used to select the coarse subsampling factor.

### Threshold transfer

Using all earlier replay drives to choose an unchanged threshold for the next traversal, anchor plus recent witness achieves 79.38% (HOG) and 73.54% (ResNet-101) mean recall, reporting positions on all eight target drives. The 99% empirical precision target is retained on six and five drives respectively. This evaluates historical calibration separately from target-specific attainable recall.

### Night in falling snow

| Descriptor | 17:01 anchor → witnesses | 17:18 anchor → witnesses |
|---|---:|---:|
| MegaLoc | 99.8% → 99.8% | 86.1% → 90.0% |
| MixVPR | 88.5% → 87.1% | 68.1% → 84.3% |

The 17:18 witnesses precede the query, whereas the 17:01 witness pool includes a subsequent traversal, consistent with offline processing. Anchor positions remain fixed.

## Repository guide

| Path | Contents |
|---|---|
| `results/core/` | Frozen matching, detour, IDD, replay and extraction-timing records |
| `results/verification/` | Matched-position controls, agreement-score comparisons, paired intervals and threshold-transfer records |
| `evidence/` | Boreas match indices, geographic records, selection audits, Industrial traces, qualitative frame inventory and protocol evidence |
| `source/` | Preserved historical study implementations and input manifests |
| `scripts/`, `tests/` | Independent archived-evidence verification, figure generation and chain optimization regression tests |
| `docs/` | Protocol, provenance, data access and manuscript-to-evidence correspondence |

- [Reproducibility instructions](docs/REPRODUCIBILITY.md)
- [Manuscript evidence map](docs/PAPER_MAP.md)
- [Data and third-party rights](docs/DATA.md)
- [File-level source provenance](docs/SOURCE_PROVENANCE.csv)

## Citation

Saed Alqaraleh and A. H. Abdul Hafez. *Descriptor, alignment or stored experience? Engineering decisions for visual localisation of fleet vehicles on fixed routes.* Research software and reproducibility evidence, version 1.0.0.

Citation metadata is supplied in [CITATION.cff](CITATION.cff). The authors' original research software is available under the [MIT License](LICENSE). See [dataset provenance](docs/DATA.md) for the separate terms applying to third-party material.
