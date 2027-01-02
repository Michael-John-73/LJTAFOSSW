# Data and code for the Scientific Reports manuscript

[Combined supplementary material on Zenodo](https://zenodo.org/records/25434476) · [GitHub repository](https://github.com/Michael-John-73/LVITABSSI)

## FI3

We use the same 45,000 G2 source pairs for all three training seeds. Under matched calibration, mean exact recovery was 6.752% for learned pair verification (B), 5.452% for joint scoring (J) and 4.280% for the unpenalized residual margin (R0). B and R0 saw identical candidates. They retained 36.71% and 23.27% of the 8,276 correct candidates, respectively, with B averaged across seeds. All 44 adjusted upper bounds on false attribution were below 0.1%. B abstained on 93.234% of queries on average and recovered 2.354% of pairs after compression or resizing.

| Result in the manuscript | FI3 records in Supplementary Data S1 |
| --- | --- |
| Table 2 and Supplementary Table S8, recovery and paired comparisons | `FI3/results.json` and `FI3/outcomes.npz` |
| Supplementary Table S9, groupwise false attribution | `FI3/results.json` and `FI3/calibration/` |
| Supplementary Tables S10–S11, candidate retention and processing | `FI3/predictions/FI3_G2.npz` and `FI3/queries/` |

We use the [FI3 reproduction guide](../FI3/README.md) for exact counts by seed and the two calibration settings.

We distribute [Supplementary Data S1](Supplementary_Data_S1.zip) with the FI3 source, fixed calibration inputs, trained weights, schedules, query assignments and published decisions. [Supplementary Data S2](Supplementary_Data_S2.zip) adds the four feature arrays. We extract both files to the same parent folder. We use the [FI3 instructions](../FI3/README.md) for setup and commands.

We run the numerical recount from S1 with NumPy and SciPy. We use PyTorch for a new statistical analysis or a full replay from S1 and S2. We use archive 3 below only for optional fitting of new B models. Regeneration from WIT and COCO requires the external datasets and model files listed in the FI3 instructions.

## Earlier COCO and FI2 archives

We updated the figures, plotting scripts and documentation in archive 1. We retain the experimental records, features and weights from [scirep-v1.1](https://github.com/Michael-John-73/LVITABSSI/tree/scirep-v1.1). We unpack them into one empty directory, preserving their relative paths. [Setup and commands](../README.md) · [Distribution checksums](https://github.com/Michael-John-73/LVITABSSI/blob/main/SHA256SUMS)

| Download | Internal SHA-256 manifest | File map |
| --- | --- | --- |
| [1. Code and numerical records](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Stable_Signature_reproducibility.zip) | `SHA256SUMS` | `src/`, `scoring/`, `work_followup/`, `controls/`, `fi2a/`, `records/`, `work/results/`, `tables/`, figures and run instructions |
| [2. Features and primary weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_feature_inputs.zip) | `FEATURE_SHA256SUMS` | CA2, FI2 and DV-G2 feature matrices, DV labels, test registry and primary I/J weights |
| [3. Training inputs and control weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_review_inputs.zip) | `REVIEW_SHA256SUMS` | Training features, ID and weight targets, seed-11 schedule and settings, saved controls, H2f2 prediction rows |

We provide the [Supplementary Table S5 CSV](../tables/fi2_processing_contrasts.csv) in archive 1. Its order is processing condition, training seed and comparator. We use an empty confidence interval for strata with no discordant pairs. The columns `pair`, `id1`, `id2`, `t`, `alpha` and `job_b` in CA2/FI2 query files preserve source-pair order, labels, post-processing, blend weights and the single-source indicator. An absent second job has a negative index.

We preserve the historical evaluation lock. Its original input hashes are distinct from the release manifests. The portable analysis verifies extracted files and compares accepted decisions, thresholds and counts against the archived records. The original image-generation pipeline requires external data and checkpoints as described in the main README.

## Original file digests

We recorded the following SHA-256 digests before converting the original run files to portable records.

- Protocol — `b5c1f9a79a1d6c6423674b3724b4454d274ad39ca3f6c77cf90b41dceef05797`
- Evaluation lock — `07c6d3ac8b1e8075c0f353713526a265b425fd303d61e3752e353232df1013cc`

We use the archive manifests for the extracted files. The portable copies omit local paths. Only the original files have the digests quoted in the Supplementary Note.
