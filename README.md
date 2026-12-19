# Limits of Joint Two-Source Attribution under Fully Overlapped Stable Signature Watermarks

We ask how often we can identify both contributors to a fully overlapped blend of two independently watermarked images while keeping the false-attribution rate (FAR) within 0.1% in each query group. We use a frozen 48-bit Stable Signature extractor and 1,024 registered keys.

[Download the reproducibility ZIP](reproducibility/Stable_Signature_reproducibility.zip) · [Versioned ZIP](https://raw.githubusercontent.com/Michael-John-73/LJTAFOSSW/jisa-repro-v1/reproducibility/Stable_Signature_reproducibility.zip) · [SHA-256 manifest](SHA256SUMS)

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

## 4. Recompute the figures in the results table

We use Python 3.10 or later for the recount. Extract the ZIP and run the commands from its root.

```sh
python -m pip install -r requirements.txt
python recount.py
python recount_controls.py
python recount_fi2a.py
```

- [recount.py](recount.py) checks the archive hashes and recomputes 27 cutoffs, 104 locked FAR bounds, and the paired H1-F and C6-F counts.
- [recount_controls.py](recount_controls.py) recomputes the pair-only CA2 cutoffs and FI2 outcomes, checks the saved G2 penalty selection, and recounts the paired FI2 effects and FAR bounds.
- [recount_fi2a.py](recount_fi2a.py) recomputes the paired mean Brier contrast. We use `python recount_fi2a.py --bootstrap-cuda` to replay the recorded 20,000 draws with PyTorch 2.11 and CUDA 12.8.

We provide numerical replay from stored scores and outcomes. Creating the full image corpus and scoring new queries require the original captions, model checkpoints, and study environment.

## Related study

We also archive recorded scores and figures for our dual-source image fingerprint verification study. [Dual-Source Fingerprint Verification repository](https://github.com/Michael-John-73/dsfai)
