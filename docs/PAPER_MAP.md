# Manuscript-to-evidence map

The labels correspond to *Descriptor, alignment or stored experience? Engineering decisions for visual localisation of fleet vehicles on fixed routes*.

| Manuscript evidence | Frozen inputs | Reconstruction scope |
|---|---|---|
| Descriptor / alignment comparison; fig:cost | results/core/A_main.csv, A_perframe_april.csv, E_cpu_timing.csv | Aggregate four queries and three references; April error vectors checked independently |
| Stored-drive selection; tab:select | evidence/selection/D2_selection_reconciled.csv; evidence/Task2/D2_reconciled_means.csv beneath selection | Six-query accuracy and trust for respective rules; original D2 retained separately |
| Witness and detour trust; tab:trust | results/core/B1_trust.csv, B2_detours.csv, B2_detours_summary.csv; evidence/core/supporting/B1_recovery_evidence/ | Reconstruct B1 scores from saved matches; aggregate B2 with attainable R80 only |
| Seven agreement scores; tab:scores | results/verification/P36_scores.csv, P36_scores_summary.csv | S1 anchor cost; S0 medoid; S2 mean; S3 max; S4 min; S5 vote; S6 spread |
| Chronological retention; tab:keep, fig:storage | results/core/D3_replay_per_drive.csv, D3_replay_summary.csv; results/verification/P36_control_per_drive.csv | primary_4_12, L4 for April-anchor policies, M1-C2-R-age one recent, M1-C3-R-age two recent, M1 retain all, M3 condition |
| Spatial intervals for witness contrasts | results/verification/P36_bootstrap.csv | C2 one recent vs same anchor; C3 one recent vs full store; C4 paired Industrial contrast |
| Threshold transfer | results/verification/P36_transfer.csv, P36_transfer_summary.csv | Historical calibration separate from target-specific optimum; empty decisions recorded separately |
| IDD; tab:idd | results/core/C_idd.csv | Single-reference pairs and multi-reference configurations; 10 m geographic threshold |
| Industrial; tab:snow, fig:truststrips | evidence/industrial/hard_main_combined.csv, hard_trust_combined.csv, corresponding NPZ match records | Both traversals' reporting decisions and matching accuracies |
| Qualitative reporting cases; fig:trustex | evidence/qualitative/P35_cases.csv, image_manifest.csv, P35_R*.csv | Exact frame inventory and selection metadata; imagery not supplied |
| Decision guide; tab:guide | extraction timing, retention summaries, matched-position control, Industrial verification | Distinct measurement scopes; storage estimated from components and two bytes/component |

**Decision-guide timing provenance (Table 9).** The recommended-store matching times of 6.3 s (MegaLoc) and 3.8 s (MixVPR) are the recorded first-drive-only December measurements, not April-anchor timings. The HOG and ResNet-101 entries describe their respective two-drive policies. These measurement scopes are distinct from the mean matching times over replay drives 4–12.

Paths refer to the original file names. All source-member fingerprints are in SOURCE_PROVENANCE.csv.
