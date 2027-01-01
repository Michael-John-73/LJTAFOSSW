# Data and code for the Scientific Reports manuscript

## FI3

We distribute [Supplementary Data S1](Supplementary_Data_S1.zip) with the FI3 source, fixed calibration inputs, trained weights, schedules, query assignments and published decisions. [Supplementary Data S2](Supplementary_Data_S2.zip) adds the four feature arrays. We extract both files to the same parent folder. We use the [FI3 instructions](../FI3/README.md) for setup and commands.

We run the numerical recount from S1 with NumPy and SciPy. We use PyTorch for a new statistical analysis or a full replay from S1 and S2. We use archive 3 below only for optional fitting of new B models. Regeneration from WIT and COCO requires the external datasets and model files listed in the FI3 instructions.

## Earlier COCO and FI2 archives

We updated the figures, plotting scripts and documentation in archive 1. We retain the experimental records, features and weights from [scirep-v1.1](https://github.com/Michael-John-73/LJTAFOSSW/tree/scirep-v1.1). We unpack them into one empty directory, preserving their relative paths. [Setup and commands](../README.md) · [Distribution checksums](https://github.com/Michael-John-73/LJTAFOSSW/blob/main/SHA256SUMS)

| Download | Internal SHA-256 manifest | File map |
| --- | --- | --- |
| [1. Code and numerical records](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/main/reproducibility/Stable_Signature_reproducibility.zip) | `SHA256SUMS` | `src/`, `scoring/`, `work_followup/`, `controls/`, `fi2a/`, `records/`, `work/results/`, `tables/`, figures and run instructions |
| [2. Features and primary weights](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/scirep-v1.1/reproducibility/Stable_Signature_feature_inputs.zip) | `FEATURE_SHA256SUMS` | CA2, FI2 and DV-G2 feature matrices, DV labels, test registry and primary I/J weights |
| [3. Training inputs and control weights](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/scirep-v1.1/reproducibility/Stable_Signature_review_inputs.zip) | `REVIEW_SHA256SUMS` | Training features, ID and weight targets, seed-11 schedule and settings, saved controls, H2f2 prediction rows |

We provide the [Supplementary Table S5 CSV](../tables/fi2_processing_contrasts.csv) in archive 1. Its order is processing condition, training seed and comparator. We use an empty confidence interval for strata with no discordant pairs. The columns `pair`, `id1`, `id2`, `t`, `alpha` and `job_b` in CA2/FI2 query files preserve source-pair order, labels, post-processing, blend weights and the single-source indicator. An absent second job has a negative index.

We preserve the historical evaluation lock. Its original input hashes are distinct from the release manifests. The portable analysis verifies extracted files and compares accepted decisions, thresholds and counts against the archived records. The original image-generation pipeline requires external data and checkpoints as described in the main README.

## Original file digests

We recorded the following SHA-256 digests before converting the original run files to portable records.

- Protocol — `b5c1f9a79a1d6c6423674b3724b4454d274ad39ca3f6c77cf90b41dceef05797`
- Evaluation lock — `07c6d3ac8b1e8075c0f353713526a265b425fd303d61e3752e353232df1013cc`

We use the archive manifests for the extracted files. The portable copies omit local paths. Only the original files have the digests quoted in the Supplementary Note.
