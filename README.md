# Learned pair verification improves two-source attribution in blended Stable Signature images

[Zenodo archive of the combined supplement](https://zenodo.org/records/25434476) · [FI3 reproduction guide](FI3/README.md) · [Data and code index](reproducibility/README.md)

We tested whether a learned decision to report or withhold a candidate pair improves recovery of both source identifiers. In the exploratory FI2 analysis, unpenalized least squares selected the correct pair in 9,112 of 50,000 blends, yet the residual margin returned only 1,632 of those pairs. We trained method B to verify the best-fitting pair and locked the models and thresholds before generating the independent FI3 sample.

## FI3 independent evaluation

We evaluated all three training seeds on the same 45,000 blends of two registered sources (G2). We matched the calibration allowance across methods at up to seven false attributions per CA2 group. The denominator for exact recovery includes abstentions. The three rows share the same source pairs.

| Training seed | B, exact pairs | B, exact recovery | B, adjusted lower bound | Joint scoring (J) | Residual margin (R0) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 3,065 | 6.811% | 6.467% | 5.269% | 4.280% |
| 22 | 3,077 | 6.838% | 6.493% | 5.611% | 4.280% |
| 33 | 2,973 | 6.607% | 6.268% | 5.476% | 4.280% |

**What improved.** B and R0 selected the same candidate on all 45,000 queries. Of the 8,276 correct candidates, B returned 36.71% on average across seeds and R0 returned 23.27%. B recovered 1,047–1,151 more pairs per seed than R0. The comparison with J measures the difference between complete decision systems.

**Statistical evidence.** All three adjusted lower bounds for B exceeded 5.5%. All 12 paired comparisons against J and R0 at the original and matched comparator cutoffs favoured B (Bonferroni-adjusted P < 0.001 each). All 44 adjusted upper bounds on false attribution across 11 policies and four query groups were below 0.1%. The largest was 0.08984% overall and 0.04989% for B.

**Limits.** B recovered 6.752% of G2 pairs on average and abstained on 93.234%. Mean recovery fell to 2.354% across 33,451 compressed or resized blends and to 0.366% after resizing alone. When one correct identifier without any false identifier sufficed, J supplied a reliable lead more often than B (45.077% versus 6.752%). We used one 48-bit Stable Signature extractor and a fixed registry of 1,024 keys.

### Reproduce the FI3 results

[Supplementary Data S1 · executable code, calibration, weights and records](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Supplementary_Data_S1.zip) · [Supplementary Data S2 · extracted features](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Supplementary_Data_S2.zip) · [Full instructions](FI3/README.md) · [Checksums](SHA256SUMS)

We use the following commands from the repository root in a Python 3.12 environment. The files under `FI3/` show the source directly. The archives supply the inputs in the same directory structure.

~~~sh
python -m zipfile -e reproducibility/Supplementary_Data_S1.zip replay
python -m zipfile -e reproducibility/Supplementary_Data_S2.zip replay
cd replay/FI3
python -m pip install -r requirements.txt
python recount_fi3.py
~~~

For a full replay from features on CUDA we use the following commands in the same directory.

~~~sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
python run_fi3.py --out ../fi3-run
~~~

We read the new report at `../fi3-run/analysis/report.md`. The replay reconstructs CA2 cutoffs, scores all four FI3 groups and recomputes the paired statistics. We keep the released predictions and the new output separate. The [FI3 guide](FI3/README.md) also covers statistical analysis from S1 alone, optional B training and image reconstruction. We need no external image or generation model for feature-based replay.

## Earlier COCO and FI2 studies

We retain the original numbering in the historical files below. Figures 2–4 of that release correspond to Figures 3, 4 and S4 of the FI3 manuscript. Tables 2 and 3 correspond to Tables 3 and 4.

We ask whether the rule that most often recovers both source IDs also gives the best chance of identifying at least one source without naming an absent one. We blend two independently generated images with different content across the entire frame. From one blend, a frozen Stable Signature extractor produces a single score vector. We rank 1,024 registered 48-bit keys and compare the rules on the same 32 candidates under a 0.1% false-attribution rate (FAR) limit for the sampled mixture in each query group.

[1. Code and numerical records](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Stable_Signature_reproducibility.zip) · [2. Features and primary weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_feature_inputs.zip) · [3. Training inputs and control weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_review_inputs.zip)

[Original scirep-v1.1 snapshot](https://github.com/Michael-John-73/LVITABSSI/tree/scirep-v1.1) · [Supplementary Table S5 (CSV)](tables/fi2_processing_contrasts.csv) · [SHA-256 manifest](SHA256SUMS)

![Experimental workflow from the manuscript](figures/figure_01_workflow.png)

[Figure 1 (PDF)](figures/figure_01_workflow.pdf) · [Main and supplementary figures](figures/) · [Archive contents](reproducibility/README.md)

| Source A, key 506 | Source B, key 77 | 50:50 blend after JPEG quality 50 |
| --- | --- | --- |
| ![Source A](examples/figure_01_source_a.png) | ![Source B](examples/figure_01_source_b.png) | ![Blend](examples/figure_01_query.png) |

We extracted these three raster panels directly from the Figure 1 PDF. We generated both source images in FI-G2 pair 693 with Stable Diffusion 2.1 using decoders fine-tuned with Stable Signature. We blended the images equally and applied JPEG compression at quality 50.

## 1. Evaluation protocol

- We use the original COCO-caption study to map recovery over 76 blend and processing conditions. We use separate WIT-caption splits for CA2 calibration and FI2 evaluation, with 40,000 and 50,000 queries per group, respectively. [Operating range](figures/figure_02_operating_range.pdf) · [Locked protocol](records/locked_protocol.json)
- We allocated 128 keys outside the registry to four disjoint blocks of 32 for TR, DV, CA and FI. For G3, CA2 reuses the CA block and FI2 reuses the FI block. We used new image-source pairs and separate pools of registered key combinations. Our FAR bounds apply to the sampled mixtures with this keybook. They do not establish the same bound for new key populations or every processing and blend-ratio combination.
- We compare a joint set judge, an independent judge and a nonnegative least-squares rule using the same top-32 candidate list. We calibrate one threshold per rule across G0–G3. We count a false attribution whenever a returned registered ID is absent from the query. We count exact recovery in G2 when both returned IDs match the two true registered keys.
- G0 contains unmarked inputs, G1 contains one registered source, G2 contains two distinct registered sources, and G3 contains unregistered signatures. The locked FAR limits cover the sampled mixture within each group. [Group-level bounds](figures/figure_03_confirmation_far.pdf) · [Candidate coverage](figures/figure_04_candidate_coverage.pdf)

## 2. Locked results and exploratory controls

We report the primary seed (11) on 50,000 FI2-G2 pairs. The gain is joint recovery minus baseline recovery. All 104 locked FAR upper bounds met the 0.1% budget. The largest was 0.05942%. H1-F met the prespecified support criteria. The 4.314-point gain fell short of the separate five-point reporting target.

| Analysis | Joint recovery | Baseline recovery | Gain (percentage points) | Result |
| --- | ---: | ---: | ---: | --- |
| Locked H1-F, independent judge | 2,241 (4.482%) | 84 (0.168%) | +4.314 | Supported |
| Exploratory H1-F, recalibrated pair-only independent judge | 2,241 (4.482%) | 124 (0.248%) | +4.234 | Positive at all three seeds |
| Locked C6-F, locked baseline (λ=0.20) | 2,241 (4.482%) | 840 (1.680%) | +2.802 | Supported |
| Exploratory C6-F, G2-selected baseline (λ=0) | 2,241 (4.482%) | 1,632 (3.264%) | +1.218 | Inconclusive across seeds |

We locked λ=0.20 using pre-threshold exact-set accuracy across all groups on the original development data. For the G2-selected baseline, we screened 23 penalties from 0 to 1.00 using split CA2 FAR bounds and ranked the eligible penalties by calibrated DV-G2 exact recovery. Six values (0, 0.005, 0.01, 0.02, 0.03 and 0.04) tied at 65 of 2,000 pairs. We selected the smallest. All six had a full-CA2 threshold of 0.166887 to six decimals. A pair can reproduce a singleton fit by giving its second member zero weight, so the winning margin of a singleton is at most λ. None of these six cutoffs allows a singleton to pass. On the reused FI2 queries, the G2-selected baseline led the joint judge by 0.180 points at seed 33. [Development penalty grid](tables/c6_development_grid.csv) · [Paired effects](tables/paired_comparisons.csv)

### Where the recovery gap arises

At seed 11, the joint rule recovered 2,157 more pairs than the independent rule on 50,000 FI2-G2 blends. The gain was 4.314 percentage points (95% confidence interval 4.134–4.492). The shared candidate list contained both keys in only 14,640 blends (29.28%).

| Stage at seed 11 | Joint | Independent | Locked baseline (λ=0.20) |
| --- | ---: | ---: | ---: |
| Correct pairs proposed | 4,946 | 4,726 | 3,764 |
| Correct proposals withheld as pairs | 2,705 | 4,642 | 2,924 |
| Exact pairs returned | 2,241 | 84 | 840 |

We count a correct proposal as withheld if the rule returns fewer than two IDs. The independent rule can still return one correct ID in such cases. The joint rule proposed 220 more correct pairs and withheld 1,937 fewer than the independent rule. The second difference accounts for 89.8% of the net gain. The two rules can propose different pairs on a given blend, so these aggregate counts cannot isolate the causal effect of the acceptance rule. Against the locked baseline, the joint rule gained 1,401 pairs through 1,182 more correct proposals and 219 fewer withheld pairs.

The joint rule returned 2,242 pairs, of which 2,241 were correct (99.955% precision). Across all 50,000 blends, it recovered both IDs in 4.482%. When a single correct ID without any false ID also counted as success, the independent rule led by 69.774% to 28.696%. We report this second comparison descriptively. [G2 outputs](tables/fi2_g2_outputs.csv) · [Stage counts and paired outcomes](recount.py)

### Paired counts for the exploratory pair-only control

We required the independent rule to return both IDs or abstain. After recalibration on CA2, we compared it with the locked joint rule on the same 50,000 FI2-G2 pairs at each seed. We applied Holm adjustment to these three two-sided exact McNemar tests as a separate family. The locked H1-F comparison still uses the original independent rule.

| Training seed | Joint only | Recalibrated independent only | Gain (percentage points) | Raw P | Holm-adjusted P |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 2,124 | 7 | +4.234 | 2.517161 × 10⁻⁶²² | 5.034322 × 10⁻⁶²² |
| 22 | 2,256 | 13 | +4.486 | 1.210845 × 10⁻⁶⁴⁹ | 3.632535 × 10⁻⁶⁴⁹ |
| 33 | 1,405 | 16 | +2.778 | 4.231063 × 10⁻³⁹¹ | 4.231063 × 10⁻³⁹¹ |

We report the [seed-level counts, paired intervals and P values](tables/h1_pair_only_by_seed.csv) from `controls/h1/results.json` in archive 1. For each seed we use `J_vs_pair.p_exact` and `J_vs_pair.holm_p`. We retain these values as strings when reading the CSV because they fall below the range of double precision.

### Paired counts for the exploratory λ=0 comparison

We compared the joint rule and the G2-selected baseline on the same 50,000 FI2-G2 queries. We counted a pair as discordant when only one rule recovered both keys. We applied Holm adjustment across these three two-sided exact McNemar tests separately from the eight prespecified tests.

| Training seed | Joint only (u) | G2-selected only (v) | Gain (percentage points) | Raw P | Holm-adjusted P |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 914 | 305 | +1.218 | 5.814198 × 10⁻⁷¹ | 1.162840 × 10⁻⁷⁰ |
| 22 | 1,086 | 311 | +1.550 | 9.931270 × 10⁻¹⁰¹ | 2.979381 × 10⁻¹⁰⁰ |
| 33 | 461 | 551 | −0.180 | 5.121859 × 10⁻³ | 5.121859 × 10⁻³ |

For each seed we summed `joint_only` and `comparator_only` across the four `G2_selected_LS` rows of the [processing table](tables/fi2_processing_contrasts.csv). The gain is 100 × (u − v) / 50,000. We report the raw and Holm-adjusted P values from `controls/c6/results.json` in archive 1 at the same precision as the Supplementary Information (p. 8). The reversal at seed 33 leaves the exploratory comparison inconclusive under the cross-seed direction criterion. The locked C6-F comparison uses λ=0.20.

### Recovery by processing condition and training seed

We matched the stored FI2-G2 outcomes by source pair. Each pair has one processing condition. The table gives exact pair counts. Both least-squares rules use the same outputs across training seeds.

| Processing | Pairs | Joint 11 | Joint 22 | Joint 33 | Locked LS (λ=0.20) | G2-selected LS (λ=0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unprocessed | 12,557 | 1,842 | 1,918 | 1,442 | 692 | 1,335 |
| JPEG 80 | 12,559 | 334 | 393 | 97 | 107 | 227 |
| JPEG 50 | 12,452 | 55 | 81 | 3 | 31 | 60 |
| Half-scale resize | 12,432 | 10 | 15 | 0 | 10 | 10 |

At seed 33, the joint rule recovered 107 more unprocessed pairs than the G2-selected baseline. It recovered 130 fewer after JPEG 80, 57 fewer after JPEG 50 and 10 fewer after resizing. These differences sum to −90 pairs (−0.180 percentage points). At seed 11, the joint rule and each least-squares baseline recovered ten resized pairs. In each comparison, only one success was shared.

The joint rule exceeded the independent rule in 11 of 12 seed-by-condition comparisons. Both recovered zero resized pairs at seed 33. We treat these comparisons as exploratory. The locked H1-F and C6-F results concern the prespecified mixture. The G2-selected comparison remains inconclusive.

### Practical interpretation

At seed 11 we recovered both IDs on 14.669% of unprocessed blends and 1.066% of compressed or resized blends with the joint judge. In the original RTX 5080 measurements, training this judge took 259.7 seconds. Neither least-squares rule requires judge training. Median batch-one latency through proposal generation was 10.37 ms for the joint judge and 9.95 ms for locked least squares.

The 150.693 GFLOPs reported for least squares in Supplementary Table S3 exclude the solver arithmetic included in the timing. We evaluate 529 sets at list size 32, comprising one empty set, 32 singletons and 496 pairs. Given the inner products and fixed constants, we count 55 scalar operations per pair in [`nnls2`](src/prc_ss/cands.py) during shared candidate preparation. We count 10 for the determinant and coefficients, 2 for the boundary fits, 3 × 14 for the residuals and 1 for normalization. This gives 27,280 operations per query when each addition, subtraction, multiplication and division counts once. We exclude comparisons and selection. This source-level estimate does not measure GPU instructions.

The joint judge abstained on 71.302%, 72.630% and 95.938% of G2 queries at seeds 11, 22 and 33. Withholding nonempty proposals accounted for 11,484 of the 12,318 additional abstentions between seeds 11 and 33. Both weights and cutoffs varied across seeds. We evaluated all three fits on the same FI2 queries, so the differences do not establish how much future training runs will vary. At seed 11, the locked baseline supplied a reliable lead in 45.932% of G2 queries. The G2-selected baseline could return only pairs or abstain, so its lead rate equalled its exact recovery rate of 3.264%. [Attribution evidence](figures/figure_05_attribution_evidence.pdf) · [Illustrated failure cases](figures/figure_06_failure_examples.pdf) · [Decision sensitivity](figures/figure_07_decision_sensitivity.pdf)

The original H1 and H2 tests remain inconclusive. In the follow-up, C1-F, C2-F, C4-F and C5-F met their support criteria. C3-F and H2-F remain inconclusive. We applied Holm adjustment to the seven recovery tests in Table 2 and the H2-F Brier loss test together. For H2-F, the adjusted P value was 0.4973. We computed the gains in Supplementary Table S6 from the unrounded pair-mean losses in `work_followup/ss_overlap_followup_v1/h2/evaluation.json` in archive 1. We rounded only the displayed values. The estimated 8.708% reduction on H2f2 did not recur in the secondary FI2 analysis, where loss increased by 7.12%.

## 3. Numerical audit records

| Resource | What we provide |
| --- | --- |
| [Locked verdicts](tables/locked_verdicts.csv) | H1-F, C1-F through C6-F, and H2-F as recorded in the locked analysis |
| [Locked FI2 FAR](tables/locked_fi2_far.csv) | Counts, observed FAR and adjusted upper limits for every configuration and group |
| [FI2 G2 outcomes](tables/fi2_g2_outputs.csv) | Exact pairs, correct singletons, abstentions and incorrect outputs |
| [FI2 condition and group results](tables/fi2_strata.csv) | Counts and pointwise FAR upper limits by blend and processing condition |
| [FI2 processing comparisons (Supplementary Table S5)](tables/fi2_processing_contrasts.csv) | Exact counts, discordant counts, paired differences and pointwise 95% intervals for all 36 comparisons |
| [CA2 sensitivity](records/ca2_sensitivity.json) | Threshold variation and changes in recovery with FI2 scores held fixed |
| [secondary FI2 contrast](records/fi2a_contrast.json) | Recorded pair-level Brier summary, bootstrap interval and p-value |
| [Reproducibility ZIP and file map](reproducibility/) | CA2/FI2 scores and registered targets, paired control outcomes, paired Brier losses, and recount scripts |

We use four FAR adjustment families on the stored records. The locked analysis uses 104 group bounds. The feature, list-size, penalty and training sweeps use 29 configurations × 4 groups. The pair-only control uses 104 locked bounds plus 12 new group-by-seed bounds. The G2-selected comparison uses 104 plus four. We keep the pointwise bounds in the condition CSV separate from these adjustments.

## 4. Set up the replay environment

We use the experimental records from [scirep-v1.1](https://github.com/Michael-John-73/LVITABSSI/tree/scirep-v1.1). We updated the figures, plotting scripts and documentation in archive 1. Archives 2 and 3 retain the original features, training inputs and weights.

| Archive | Contents | Analyses |
| --- | --- | --- |
| [1. Code and numerical records](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Stable_Signature_reproducibility.zip) | All research scripts, configs, CA2 and FI2 scores, conditions, target IDs, control outcomes, Brier losses, CSVs and figures | Recounts, processing contrasts, calibration sensitivity |
| [2. Features and primary weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_feature_inputs.zip) | CA2, FI2 and DV-G2 features, 1,024 registered keys, frozen seed-11 networks | Add to archive 1 for primary scoring and penalty selection |
| [3. Training inputs and control weights](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/scirep-v1.1/reproducibility/Stable_Signature_review_inputs.zip) | 240,000 training rows, seed-11 schedule, refitted models and the ordinary control, H2f2 predictions | Add to archives 1 and 2 for the training and sensitivity scripts |

We use a new directory for the extracted files. The ZIPs share a directory layout and have separate internal manifests. The GitHub source download alone does not unpack the data. The repository-level checksum file covers the downloads, whereas the numerical ZIP has its own `SHA256SUMS`. We keep these manifests separate.

We start in the download directory in Windows PowerShell.

```powershell
Expand-Archive -LiteralPath .\Stable_Signature_reproducibility.zip -DestinationPath .\stable-signature-replay
Set-Location .\stable-signature-replay
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

We activate the environment with `. .\.venv\Scripts\Activate.ps1` in PowerShell or invoke `.\.venv\Scripts\python.exe` directly. The three recount commands require Python 3.10 or newer and NumPy. Our CUDA setup uses a compatible NVIDIA driver and the packages in `requirements-review.txt`. We install them with `python -m pip install -r requirements-review.txt`.

## 5. Replay each analysis

| Analysis | Command from the extracted directory | Expected result |
| --- | --- | --- |
| Locked H1-F and C6-F | `python recount.py` | 27 CA2 cutoffs and 104 simultaneous FI2 FAR bounds. Primary G2 recovery 2,241 joint, 84 independent, and 840 for the locked baseline (λ=0.20). |
| Pair-only H1-F control | `python recount_controls.py` | Recalibrated independent cutoff 4.613638 at seed 11. Recovery 124 versus 2,241 joint. |
| G2-selected C6-F control | `python recount_controls.py` | Selection λ=0 from the stored grid, recovery 1,632, and joint gains +1.218, +1.550, −0.180 points at seeds 11, 22 and 33. |
| secondary FI2 Brier contrast | `python recount_fi2a.py` | 50,000 paired losses, −7.116% relative change, recorded interval [−12.231%, −2.235%]. |

### Locked evaluation and pair-only acceptance

We read one row per source pair in each CA2/FI2 group. The arrays `G2_ids` and `G2_score` hold the two proposed IDs and scores. `G2_out` holds the accepted IDs. An ID of −1 marks an empty slot. We calculate each group's second-largest score among erroneous proposals, take the maximum of the four group cutoffs, and apply a strict `score > cutoff` rule. We then count the correct pairs and wrongly attributed queries on FI2. For the pair-only control, we assign the smaller of the two independent logits to both IDs and repeat calibration without retraining. [Locked recount](recount.py) · [Control replay](recount_controls.py)

In the output of `python recount.py`, we read the number of queries with both true keys on the candidate list from `G2_shortlist_included`. Under `comparisons`, the `H1-F` and `C6-F` entries give the differences in correct proposals (`proposals`), the reduction in withheld correct pairs (`fewer_losses`) and their sum (`net`). For H1-F, the paired outcomes give the same net gain. Only the joint rule recovered the pair on 2,158 queries, and only the independent rule did so on one.

### Reconstruct the processing comparisons in Supplementary Table S5

We use the numerical archive only. Under `work_followup/ss_overlap_followup_v1/`, we join `data/sealed/queries/queries_FI2_G2.npz` to `evaluation/predictions/FI2_*.npz` by the recorded row order. We compare the two sorted accepted IDs in `G2_out` with the sorted targets `id1` and `id2`. For λ=0, we align `controls/c6/fi2_outcomes.npz` by `G2_pair` and use `R_LS_dev_G2_exact`. We compare each joint judge with the independent judge at the same seed and with both least-squares baselines.

- We group rows by `t` in the order unprocessed, JPEG 80, JPEG 50 and half-scale resize (0–3). The paired difference in percentage points is `100 * (joint_only - comparator_only) / n`. We divide each exact count by the same stratum size to obtain its rate.
- Within each group we draw 20,000 bootstrap samples of size `n` with replacement. We use PyTorch 2.11 with CUDA 12.8, one CUDA generator per condition seeded with `20261218 + t`, and batches of 400 rows of `torch.randint(n, (400, n), device="cuda", generator=g)`. We share the draws across rules and seeds, retaining the original pair order within each condition. We use linear interpolation at the 2.5th and 97.5th percentiles of the resampled differences.
- These pointwise intervals condition on the fitted weights and cutoffs. We leave both interval fields empty when the data contain no discordant pairs. Resampling CA2 instead measures cutoff sensitivity at fixed FI2 scores. We cannot infer uncertainty across future training runs from either calculation.

We provide the [Supplementary Table S5 CSV](tables/fi2_processing_contrasts.csv) alongside the versioned archives. The numerical archive includes this CSV and the processing labels. We provide [table_s5.py](work_followup/paper_review/table_s5.py) to reconstruct the four conditions × three seeds × three comparisons on CUDA. The script writes a separate file under `replay_outputs/tables/`. It leaves the published CSV unchanged.

### Bootstrap replay for secondary FI2

We compare the mean Brier loss of the baseline and expanded models across source pairs. By default we recompute the means from the saved pair-level losses and report the archived interval and p-value. With PyTorch 2.11 and CUDA 12.8, we can also reproduce the 20,000 percentile and studentized bootstrap draws.

```powershell
python recount_fi2a.py --bootstrap-cuda
```

We obtain the replayed p-value 0.004299785. [secondary FI2 code](recount_fi2a.py) · [Recorded result](records/fi2a_contrast.json)

## 6. Rerun scoring from features on CUDA

We used PyTorch 2.11 with CUDA 12.8. We extract the feature archive from the parent directory into the folder containing `recount.py`. We install the CUDA dependencies in the same environment and check that `torch.cuda.is_available()` returns `True` before scoring.

```powershell
Expand-Archive -LiteralPath ..\Stable_Signature_feature_inputs.zip -DestinationPath .
python -m pip install -r requirements-review.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python score_primary_features.py --output replay_outputs/primary_features.json
python select_c6_penalty.py --output replay_outputs/c6_from_features
```

- With [score_primary_features.py](score_primary_features.py), we rebuild the top-32 list and apply the frozen seed-11 joint and independent networks and the locked least-squares rule. We recalibrate on CA2, score FI2 and save group FAR and G2 recovery in `primary_features.json`.
- With [select_c6_penalty.py](select_c6_penalty.py), we evaluate 23 penalties on CA2 and DV-G2 features. We screen them on the reserved CA2 half and rank eligible penalties by DV-G2 recovery at the full-CA2 cutoff. We save `selection_lock.json` before evaluating the selected penalty on FI2. We also save `development.json`, `ca2_partition.npz`, `fi2_outcomes.npz` and `results.json`. We selected λ=0 and recorded 1,632 exact recoveries on FI2. We compare these outcomes with the archived joint decisions at three seeds.
- The scoring modules implement the registered key lookup, candidate packing, independent and joint judges, and the residual-based least-squares decision. [Scoring source](scoring/)

We use a separate output path for each run. In the original experiments, we generated 512×512 Stable Diffusion 2.1 base images with 50 DDIM steps and guidance scale 3.0, used one Stable Signature fine-tuned decoder per key, blended each pair before post-processing, and then extracted the 48-dimensional feature vector. The portable replay starts at saved scores, features or the training bank. Pixel regeneration and decoder training require the original caption manifests, image corpus and checkpoints.

## 7. Reproduce the supplementary analyses

We keep the recorded [sensitivity results](records/review/sensitivity/) and [refit metadata](records/review/refits/) separate from new outputs. We use the pinned [review environment](requirements-review.txt) and run the following commands from the directory created in Section 4. These scripts check the portable manifests before reading experimental inputs.

### Stratified counts and Supplementary Table S5

We use archive 1 and the CUDA environment for both calculations.

```powershell
python work_followup/paper_review/outputs.py
python work_followup/paper_review/table_s5.py
```

[outputs.py](work_followup/paper_review/outputs.py) reuses the archived scores and the original cutoffs to partition outcomes by group, processing and blend weight. We resample CA2 2,000 times with seed 20261218 and hold FI2 scores fixed. The outputs are `fi2_strata.csv`, `fi2_g2_outputs.csv` and `ca2_sensitivity.json` under `replay_outputs/tables/`. The separate S5 calculation resamples FI2 pairs within each processing condition. We report pointwise intervals in the [36-row CSV](tables/fi2_processing_contrasts.csv).

### Decision controls using saved weights

We trained the joint rule with 32 candidates. At inference we varied the list size and recalibrated each cutoff on CA2. Moving from 32 to 128 candidates brought both true keys into 8,379 more lists and yielded 13 additional exact recoveries. Abstention rose from 71.302% to 88.756%. Changing list size also changes rank inputs, pooled features and normalization. We cannot infer how a model trained with 128 candidates would perform.

After extracting archive 2 as in Section 6, we add archive 3 to the same directory. We evaluate the candidate lists, penalty grid and stored feature ablations without retraining.

```powershell
Expand-Archive -LiteralPath ..\Stable_Signature_review_inputs.zip -DestinationPath .
python work_followup/paper_review/sensitivity.py --part grid
python work_followup/paper_review/sensitivity.py --part refits
python work_followup/paper_review/contrast_figure.py
```

We write the list-size and ablation summaries to `replay_outputs/sensitivity/`. We plot the decision controls from the published JSON summaries and save the figure as `replay_outputs/figures/decision_sensitivity.pdf`.

### Optional retraining from the archived bank

We used an RTX 5080, PyTorch 2.11.0 and CUDA 12.8. In [refit.py](work_followup/paper_review/refit.py), we check the GPU model, training configuration and original schedule digest. We train only on the archived bank. With all three archives, we can refit the five feature ablations, the unmasked reference and the zero-inner-step model before the full [sensitivity analysis](work_followup/paper_review/sensitivity.py).

```powershell
python work_followup/paper_review/refit.py
python work_followup/paper_review/refit.py --full-only
python work_followup/paper_review/refit.py --zero-only
python work_followup/paper_review/sensitivity.py --part all --refitted
```

We store new weights under `replay_outputs/refits/`. With `--refitted` we read those weights. With no such flag we read the archived control weights. In `all` mode, we also train the nine-pass ordinary control, recalibrate each configuration on CA2 and score FI2. The final identity step needs the preceding list, ordinary and ablation outputs. The exploratory family contains 29 configurations and four groups. Timing and retrained values can depend on the GPU and software environment.

## 8. Source and data boundaries

- We include the [original generation, training and evaluation pipeline](src/), [study configurations](src/configs/), [follow-up stages](src/ss_followup/), [secondary FI2 analysis](src/fi2a.py), [pair-only control](work_followup/h1f_pair_min_v1/pair_control.py) and [penalty reselection](work_followup/c6f_lambda_dev_v1/lambda_control.py). The original stages rely on the historical workspace. For portable execution we use the commands in Sections 4–7.
- We include four [earlier E5/E6 module variants](historical/e5_e6/prc_ss/) separately from the follow-up modules. The release uses relative paths and portable manifests. The original lock and its run-specific digests describe the historical files. We do not use this release to overwrite or reissue the lock.
- We record the [experimental environment](requirements-experiment.txt) and Stable Signature revision `c91217c06e953a4eaf270ef9de4a3939bcea3366`. The [upstream implementation](https://github.com/facebookresearch/stable_signature/tree/c91217c06e953a4eaf270ef9de4a3939bcea3366), original COCO and WIT inputs, caption assignments, Stable Diffusion 2.1 base, Watson-VGG weights and the 48-bit extractor require separate access. We do not redistribute those external assets, the full image collection or historical machine state. Full pixel-level regeneration requires these inputs in a separate workspace.
- We provide the earlier figure PDFs for [Fig. 1](figures/figure_01_workflow.pdf), [Fig. 2](figures/figure_02_operating_range.pdf), [Fig. 3](figures/figure_05_attribution_evidence.pdf), [Fig. 4](figures/figure_07_decision_sensitivity.pdf), [Fig. S1](figures/figure_03_confirmation_far.pdf), [Fig. S2](figures/figure_04_candidate_coverage.pdf) and [Fig. S3](figures/figure_06_failure_examples.pdf). The [figure-building sources](Final_Article/figures/) refer to the original workspace and image assets.
