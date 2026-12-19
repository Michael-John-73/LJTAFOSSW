# Limits of Joint Two-Source Attribution under Fully Overlapped Stable Signature Watermarks

We measure two-source attribution when two independently watermarked images are blended across the full frame. We compare a joint set judge, an independent judge, and a nonnegative least-squares rule using the same 48-bit Stable Signature extractor and a registry of 1,024 keys.

![Experimental workflow from the manuscript](figures/figure_01_workflow.png)

[Figure 1 (original vector PDF)](figures/figure_01_workflow.pdf) · [All manuscript figures](figures/)

## Results on FI2

| Comparison | Joint recovery | Baseline recovery | Joint gain | Interpretation |
| --- | ---: | ---: | ---: | --- |
| H1-F, locked independent rule | 4.482% | 0.168% | +4.314 percentage points | Supported |
| H1-F, exploratory pair-only independent control | 4.482% | 0.248% | +4.234 percentage points | Positive at all three seeds |
| C6-F, locked baseline (λ=0.20) | 4.482% | 1.680% | +2.802 percentage points | Supported |
| C6-F, exploratory G2-selected baseline (λ=0) | 4.482% | 3.264% | +1.218 percentage points | Inconclusive across seeds |

We report the primary seed on 50,000 two-source queries in the table. The exploratory G2-selected baseline outperformed the joint judge at seed 33 by 0.180 percentage points. We evaluated false attribution separately for four query groups, with a 0.1% budget per group. The bound applies to each tested group mixture. [Recovery and false-attribution figures](figures/figure_05_attribution_evidence.pdf) · [Group-level bounds](figures/figure_03_confirmation_far.pdf).

## Numerical audit records

[Download the reproducibility ZIP](reproducibility/Stable_Signature_reproducibility.zip) · [SHA-256 checksums](SHA256SUMS)

We include the stored CA2 and FI2 proposals, scores, outputs, and registered target IDs needed for the locked numerical recount. We also include the two exploratory control comparisons, the development penalty grid and selection record, and the paired Brier losses for Appendix B.2. The ZIP supports replay from these records. Regenerating the image corpus and extracting new features require the original captions, model checkpoints, and study environment.

| Path | Contents |
| --- | --- |
| `figures/` | All seven original manuscript figures as PDFs, with a PNG rendering for the workflow preview |
| `reproducibility/` | Self-contained ZIP with numerical records, Python scripts, and instructions |
| `recount.py` | Recount the locked thresholds, false-attribution bounds, and paired recovery comparisons after extraction |
| `recount_fi2a.py` | Recompute the Appendix B.2 paired Brier contrast after extraction |
| `recount_controls.py` | Recount the pair-only control and the G2-selected baseline comparison after extraction |

## Recompute the numerical results

We use Python 3.10 or newer. Extract the ZIP and run these commands from the extracted directory.

```sh
python -m pip install -r requirements.txt
python recount.py
python recount_controls.py
python recount_fi2a.py
```

We use NumPy for the numerical recounts. To replay the Appendix B.2 bootstrap with the recorded CUDA seeds, use a CUDA-enabled PyTorch installation. We recorded the published interval and p-value with PyTorch 2.11 and CUDA 12.8 and include them in the ZIP.

```sh
python recount_fi2a.py --bootstrap-cuda
```
