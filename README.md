# Limits of Joint Two-Source Attribution under Fully Overlapped Stable Signature Watermarks

We ask how often we can identify both contributors to a fully overlapped blend of two independently watermarked images while keeping the false-attribution rate (FAR) within 0.1% in each query group. We use a frozen 48-bit Stable Signature extractor and 1,024 registered keys.

[Download the reproducibility ZIP](reproducibility/Stable_Signature_reproducibility.zip) · [Versioned ZIP](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/jisa-repro-v2/reproducibility/Stable_Signature_reproducibility.zip) · [SHA-256 manifest](SHA256SUMS)

![Experimental workflow from the manuscript](figures/figure_01_workflow.png)

[Figure 1 vector PDF](figures/figure_01_workflow.pdf) · [All seven manuscript figures](figures/)

| Source A, key 506 | Source B, key 77 | 50:50 blend after JPEG quality 50 |
| --- | --- | --- |
| ![Source A](examples/figure_01_source_a.png) | ![Source B](examples/figure_01_source_b.png) | ![Blend](examples/figure_01_query.png) |

We extracted these three raster panels directly from the Figure 1 PDF. They show FI-G2 pair 693 from the original study.

## 1. Evaluation protocol

- We use the original COCO-caption study to map recovery over 76 blend and processing conditions. We use separate WIT-caption splits for CA2 calibration and FI2 evaluation, with 40,000 and 50,000 queries per group, respectively. [Operating range](figures/figure_02_operating_range.pdf) · [Locked protocol](records/locked_protocol.json)
- We compare a joint set judge, an independent judge and a nonnegative least-squares rule using the same top-32 candidate list. We calibrate one threshold per rule across G0–G3. We count a false attribution whenever a returned registered ID is absent from the query. We count exact recovery in G2 when both returned IDs match the two true registered keys.
- G0 contains unmarked inputs, G1 contains one registered source, G2 contains two distinct registered sources, and G3 contains unregistered signatures. The locked FAR limits cover the sampled mixture within each group. [Group-level bounds](figures/figure_03_confirmation_far.pdf) · [Candidate coverage](figures/figure_04_candidate_coverage.pdf)

## 2. Locked results and exploratory controls

We report the primary seed on 50,000 FI2-G2 pairs. The gain is joint recovery minus baseline recovery.

| Analysis | Joint recovery | Baseline recovery | Gain (percentage points) | Result |
| --- | ---: | ---: | ---: | --- |
| Locked H1-F, independent judge | 2,241 (4.482%) | 84 (0.168%) | +4.314 | Supported |
| Exploratory H1-F, recalibrated pair-only independent judge | 2,241 (4.482%) | 124 (0.248%) | +4.234 | Positive at all three seeds |
| Locked C6-F, locked baseline (λ=0.20) | 2,241 (4.482%) | 840 (1.680%) | +2.802 | Supported |
| Exploratory C6-F, G2-selected baseline (λ=0) | 2,241 (4.482%) | 1,632 (3.264%) | +1.218 | Inconclusive across seeds |

We locked λ=0.20 using pre-threshold exact-set accuracy across all groups on the original development data. For the G2-selected baseline, we screened 23 penalties from 0 to 1.00 using split CA2 FAR bounds and ranked the eligible penalties by calibrated DV-G2 exact recovery. Six values tied at 65 of 2,000 pairs, and we selected the smallest. On the reused FI2 queries, the G2-selected baseline led the joint judge by 0.180 points at seed 33. [Development penalty grid](tables/c6_development_grid.csv) · [Paired effects](tables/paired_comparisons.csv)

We observed a trade-off between recovering the full pair and obtaining a correct lead. The joint judge abstained on 71.302% of G2 queries. Independent decisions returned at least one correct ID without a false ID on 69.774% of G2 queries, compared with 28.696% for the joint judge. [Attribution evidence](figures/figure_05_attribution_evidence.pdf) · [Illustrated failure cases](figures/figure_06_failure_examples.pdf) · [Decision sensitivity](figures/figure_07_decision_sensitivity.pdf)

## 3. Numerical audit records

| Resource | What we provide |
| --- | --- |
| [Locked verdicts](tables/locked_verdicts.csv) | H1-F, C1-F through C6-F, and H2-F as recorded in the locked analysis |
| [Locked FI2 FAR](tables/locked_fi2_far.csv) | Counts, observed FAR and adjusted upper limits for every configuration and group |
| [FI2 G2 outcomes](tables/fi2_g2_outputs.csv) | Exact pairs, correct singletons, abstentions and incorrect outputs |
| [FI2 condition and group results](tables/fi2_strata.csv) | Counts and pointwise FAR upper limits by blend and processing condition |
| [CA2 sensitivity](records/ca2_sensitivity.json) | Threshold variation and changes in recovery with FI2 scores held fixed |
| [Appendix B.2 contrast](records/fi2a_contrast.json) | Recorded pair-level Brier summary, bootstrap interval and p-value |
| [Reproducibility ZIP and file map](reproducibility/) | CA2/FI2 scores and registered targets, paired control outcomes, paired Brier losses, and recount scripts |

We use four FAR adjustment families on the stored records. The locked analysis uses 104 group bounds. The feature, list-size, penalty and training sweeps use 29 configurations × 4 groups. The pair-only control uses 104 locked bounds plus 12 new group-by-seed bounds. The G2-selected comparison uses 104 plus four. We keep the pointwise bounds in the condition CSV separate from these adjustments.

## 4. Set up the replay environment

We provide two ZIPs. The numerical archive contains scores, target IDs, published outcomes, scripts and their SHA-256 manifest. The feature archive adds the original 48-dimensional feature arrays, the study's test keybook, and the frozen primary judge weights for rerunning inference. Use the same extraction directory for both archives.

- [Version 2 numerical archive](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/jisa-repro-v2/reproducibility/Stable_Signature_reproducibility.zip)
- [Version 2 feature and weight archive](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/jisa-repro-v2/reproducibility/Stable_Signature_feature_inputs.zip)
- [Archive layout, formats and SHA-256 checksums](reproducibility/)

In Windows PowerShell, from a directory containing the downloaded archives:

```powershell
Expand-Archive -LiteralPath .\Stable_Signature_reproducibility.zip -DestinationPath .\stable-signature-replay
Set-Location .\stable-signature-replay
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run `. .\.venv\Scripts\Activate.ps1` in PowerShell to use the environment for the remaining commands. You can also invoke `.\.venv\Scripts\python.exe` directly. The numerical replays require Python 3.10 or newer and NumPy.

## 5. Replay each analysis

| Analysis | Command from the extracted directory | Expected result |
| --- | --- | --- |
| Locked H1-F and C6-F | `python recount.py` | 27 CA2 cutoffs and 104 simultaneous FI2 FAR bounds. Primary G2 recovery 2,241 joint, 84 independent, and 840 for the locked baseline (λ=0.20). |
| Pair-only H1-F control | `python recount_controls.py` | Recalibrated independent cutoff 4.613638 at seed 11. Recovery 124 versus 2,241 joint. |
| G2-selected C6-F control | `python recount_controls.py` | Selection λ=0 from the stored grid, recovery 1,632, and joint gains +1.218, +1.550, −0.180 points at seeds 11, 22 and 33. |
| Appendix B.2 Brier contrast | `python recount_fi2a.py` | 50,000 paired losses, −7.116% relative change, recorded interval [−12.231%, −2.235%]. |

### Locked evaluation and pair-only acceptance

We read one row per source pair in each CA2/FI2 group. The arrays `G2_ids` and `G2_score` hold the two proposed IDs and scores. `G2_out` holds the accepted IDs. An ID of −1 marks an empty slot. We calculate each group's second-largest score among erroneous proposals, take the maximum of the four group cutoffs, and apply a strict `score > cutoff` rule. We then count the correct pairs and wrongly attributed queries on FI2. For the pair-only control, we assign the smaller of the two independent logits to both IDs and repeat calibration without retraining. [Locked recount](recount.py) · [Control replay](recount_controls.py)

### Bootstrap replay for Appendix B.2

We compare the mean Brier loss over source pairs for the baseline and expanded explanations. The default command recalculates the losses from the saved per-pair values and reports the stored interval and p-value. With a CUDA-enabled PyTorch 2.11 installation for CUDA 12.8, we replay the recorded 20,000 percentile and studentized bootstrap draws:

```powershell
python recount_fi2a.py --bootstrap-cuda
```

We obtain the replayed p-value 0.004299785. [Appendix B.2 code](recount_fi2a.py) · [Recorded result](records/fi2a_contrast.json)

## 6. Rerun scoring from features on CUDA

We used PyTorch 2.11 with CUDA 12.8. Install the CUDA-enabled build in the same Python environment. Confirm `torch.cuda.is_available()` returns `True`. After downloading the feature archive, extract it into the directory holding `recount.py`. For example, when the ZIP is in the parent directory:

```powershell
Expand-Archive -LiteralPath ..\Stable_Signature_feature_inputs.zip -DestinationPath .
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python score_primary_features.py --output replay_outputs/primary_features.json
python select_c6_penalty.py --output replay_outputs/c6_from_features
```

- [score_primary_features.py](score_primary_features.py) rebuilds the top-32 candidate list, applies the frozen seed-11 joint and independent weights and the locked least-squares rule, recalibrates on CA2, and scores FI2. It writes group FAR and G2 recovery to `primary_features.json`.
- [select_c6_penalty.py](select_c6_penalty.py) scores the 23-candidate λ grid on CA2 and DV-G2 features, screens the candidates on the reserved CA2 half, ranks by DV-G2 recovery at the full-CA2 cutoff, and saves `selection_lock.json` before evaluating the chosen λ on FI2. It writes `development.json`, `ca2_partition.npz`, `fi2_outcomes.npz` and `results.json` under the new output directory. The archived joint outputs provide the three seed comparisons. We expect λ=0 and 1,632 FI2 exact recoveries.
- The scoring modules implement the registered key lookup, candidate packing, independent and joint judges, and the residual-based least-squares decision. [Scoring source](scoring/)

Use a new output path for each run. For a run from image pixels, we generated 512×512 Stable Diffusion 2.1 base images with 50 DDIM steps and guidance scale 3.0, used one Stable Signature fine-tuned decoder per key, blended each pair before post-processing, and then extracted the 48-dimensional feature vector. The released execution starts at saved scores or saved features. Pixel regeneration and decoder training require the original caption manifests, image corpus and checkpoints.
