# Learned pair verification improves two-source attribution in blended Stable Signature images

## Scope

We chose method B after examining FI2. We locked the verification rule and all thresholds before generating the independent FI3 evaluation sample. We use one observation per source pair per group. The three fits share the same 45,000 G2 pairs. We do not pool FI2 and FI3.

## FI3 results and replay checks

[Zenodo archive of the combined supplement](https://zenodo.org/records/25434476) · [GitHub repository](https://github.com/Michael-John-73/LVITABSSI)

We use the expanded analysis in `results.json` for Table 2 and Supplementary Tables S8–S11. The counts below use the matched CA2 allowance of seven false attributions per group. Each column uses the same 45,000 G2 queries.

| Quantity | Seed 11 | Seed 22 | Seed 33 |
| --- | ---: | ---: | ---: |
| B, exact pairs | 3,065 | 3,077 | 2,973 |
| B, exact recovery | 6.811% | 6.838% | 6.607% |
| B, adjusted lower bound | 6.467% | 6.493% | 6.268% |
| J, exact pairs | 2,371 | 2,525 | 2,464 |
| R0, exact pairs | 1,926 | 1,926 | 1,926 |
| B, false attributions in G2 | 7 | 9 | 3 |

B and R0 selected identical pairs on all 45,000 G2 queries. B retained 36.71% of the 8,276 correct first choices on average, compared with 23.27% for R0. Mean exact recovery was 6.752% for B, 5.452% for J and 4.280% for R0. B abstained on 93.234% of queries on average. Across 33,451 processed blends, mean recovery for B was 2.354%.

All three adjusted lower bounds exceeded 5.5%. All 12 paired comparisons favoured B (Bonferroni-adjusted P < 0.001 each). The largest of the 44 adjusted upper bounds on false attribution was 0.08984%, below the 0.1% limit. We evaluated recovery and groupwise false attribution in separate multiplicity families.

## Supplementary Data S1 and Supplementary Data S2

We supply the FI3 decisions, labels, CA2 calibration inputs, fitted weights, training and model definitions, selection records and numerical replay code in Supplementary Data S1. We supply the four extracted arrays in Supplementary Data S2. To inspect both, we extract the two archives into the same parent directory. The second archive adds FI3/features/ without replacing files. The SHA256SUMS in FI3/ covers the contents of S1. SHA256SUMS_S2 in FI3/ covers S2. We compute both lists relative to FI3/.

## Recount from Supplementary Data S1

We run the following commands in the extracted FI3 directory with Python 3.10 or later. Only NumPy and SciPy are needed for numerical replay.

```sh
python -m pip install -r requirements.txt
python recount_fi3.py
```

The script reads the stored arrays and writes to the console. It uses the saved predictions and labels to count exact pairs and incorrect returns. It reconstructs the seven matched cutoffs and prints the exact binomial bounds, the paired discordances, the adjusted McNemar probabilities and the processing and weight breakdowns. We report the archived 20,000-draw intervals without resampling. The script does not generate images or fit weights.

## Full replay from features (S1 and S2)

We use a fresh Python 3.12 environment. From the parent of the downloaded archives we run:

~~~sh
python -m zipfile -e Supplementary_Data_S1.zip replay
python -m zipfile -e Supplementary_Data_S2.zip replay
cd replay/FI3
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
python run_fi3.py --out ../fi3-run
~~~

In the complete supplementary archive we start inside `FI3/` and omit the extraction steps. In a repository checkout or Zenodo snapshot the two ZIP files are in `reproducibility/`. The source tree alone omits the large inputs. For an isolated environment on Windows we use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` before installing packages.

1. We derive the seven matched cutoffs from CA2, retaining the four original comparator cutoffs. For each of the seven underlying models we find the eighth largest incorrect proposal score in each group and use the maximum across groups. We accept scores strictly above the cutoff. We compare the eleven policies with `design.json` before applying them to FI3.
2. We restore the three B and three J fits and the key registry. We score G0–G3 from the 48-dimensional arrays in S2. We record score and decision arrays in `../fi3-run/scoring/predictions/` and record the cutoffs and input digests alongside them.
3. We align outcomes by source pair and apply the Bonferroni correction to the two-sided exact McNemar tests. The expanded FI3 analysis uses 15 recovery tests (three lower bounds and 12 paired comparisons) and a separate family of 44 one-sided false-attribution bounds. The original analysis uses nine recovery tests and 28 false-attribution bounds. We compute pointwise 95% confidence intervals from 20,000 paired bootstrap draws (seed 90503). We read `analysis/report.md`, `analysis/results.json`, `analysis/outcomes.npz` and `analysis/complete.json` under the new run directory.

For separate stages we use fresh output paths. The second command consumes the predictions from the first.

~~~sh
python predict_fi3.py --out ../fi3-predict
python analyze_fi3.py --predictions ../fi3-predict/predictions --out ../fi3-analysis
~~~

To recompute statistics directly from the published decisions, including bootstrap resampling, we use S1 and the inference dependencies only:

~~~sh
python analyze_fi3.py --out ../fi3-from-records
~~~

Our original CUDA batches are 4,096 for B/R0 and 8,192 for J. On a smaller GPU we can use `--batch-size 512 --judge-batch-size 1024` with the predictor or combined runner. The portable predictor and analysis also support `--device cpu` with a CPU PyTorch build. CPU execution can take much longer. Devices, batch sizes and random number implementations can change numerical ties or bootstrap endpoints. We retain S1 as the record of the published decisions. The scripts require new output directories and leave the published records in place.

## Optional training of method B

We use CUDA, the inference dependencies, S1 and the earlier [training inputs](https://raw.githubusercontent.com/Michael-John-73/LVITABSSI/main/reproducibility/Stable_Signature_review_inputs.zip). With a copy of that ZIP in the parent of `FI3/` we run:

~~~sh
python -m zipfile -e ../Stable_Signature_review_inputs.zip ../review-inputs
python train_b.py --bank-root ../review-inputs --out ../fresh-fits
~~~

In the combined supplementary archive we use `--bank-root ../reproduction`. We read the 240,000 BANK rows, their labels and the three fixed schedules in `training/`. We store fresh fits separately. These fits require new CA2 scores and cutoffs for a new study. Our FI3 replay uses the published weights and their corresponding calibration records.

## Optional regeneration of the four feature arrays

We provide `regenerate_fi3.py`, the full CUDA modules in `pipeline/` and the fixed assignments in `regeneration/`. This route requires separately obtained assets. We generated the original data on Windows with NVIDIA CUDA 12.8, nvJPEG and an RTX 5080. We use a separate Python 3.12 environment for the legacy generation stack.

~~~powershell
python -m pip install "pip<24.1" "setuptools<81" wheel
python -m pip install -r requirements-generation.txt
python -m pip uninstall -y python-magic
python -m pip install --force-reinstall --no-deps python-magic-bin==0.4.14
~~~

We use the Windows libmagic bindings for AugLy. We list the earlier package versions in `environment-generation.txt` as a reference. We use the following local assets under the example directory `D:/assets`. We supply the WIT shard and COCO paths explicitly.

- [WIT](https://github.com/google-research-datasets/wit) `wit_v1.train.all-00001-of-00010.tsv.gz`, in its original order. We use the English reference descriptions. `wit_rows.csv` lists the one-based TSV record numbers after the header, UIDs and seeds for 90,000 sources. We reconstruct the ordered manifest and compare it with the archived digest.
- [COCO](https://cocodataset.org/#download) `coco/val2017/`. The two lists of JPEG filenames specify the 500 training and 1,000 validation images for decoder fine-tuning.
- [Stable Signature](https://github.com/facebookresearch/stable_signature) at revision `c91217c06e953a4eaf270ef9de4a3939bcea3366` under `third_party/stable_signature/`, including its latent diffusion code. We place the [Watson VGG weights](https://github.com/SteffenCzolbe/PerceptualSimilarity) at `third_party/stable_signature/src/loss/losses/rgb_watson_vgg_trial0.pth`.
- `models/sd2-1-base/v2-1_512-ema-pruned.ckpt` and `models/stable_signature/dec_48b_whit.torchscript.pt`.
- The full Diffusers snapshot in `hf_cache/hub/models--sd2-community--stable-diffusion-2-1-base/snapshots/4e63672c03103b6c636b8fb4119ba982469b2955/`, with readable model files, and the pretrained Torch/VGG cache under `torch_cache/`. We use local assets in offline mode. Their original terms apply.

~~~powershell
python regenerate_fi3.py --data-root D:/assets --wit-shard D:/assets/wit_v1.train.all-00001-of-00010.tsv.gz --coco-val D:/assets/coco/val2017 --out D:/fi3-generated
python run_fi3.py --features D:/fi3-generated/features --out D:/fi3-replay
~~~

We use an empty destination path that does not yet exist on a drive with space for latents and temporary images. We add `--resume` to the same regeneration command to resume a saved run with identical inputs. We reconstruct the same assignments, so this operation does not supply new independent data. We do not redistribute WIT text, COCO images, third-party weights or the historical source-exclusion corpus.

## Implementation and provenance

We supply the complete calibration, inference and analysis routines as executable Python modules. The public commands use relative paths, compact CA2 inputs and the published FI3 assignments. The `source/` modules provide the pair solver and learned models. We also include the full study code in `pipeline/work_followup/hybrid_fi3_b_v1/`, the imported FI2 modules, the CUDA adapters and the generation settings. The historical `run.py` and `prepare_wit.py` implement the original pre-lock workflow and depend on private prior manifests and original lock files. We preserve their safeguards. We use `run_fi3.py` for public replay and `regenerate_fi3.py` for regeneration from the fixed assignments. We retain the original lock digest as provenance and provide separate distribution checksums for this portable release.

## Link between records and tables

- Table 2 and Supplementary Tables S8–S11 use the expanded decision in results.json. The earlier branch used nine tests and 28 error bounds. We used the expanded 15 tests and 44 bounds for the reported joint decision.
- Supplementary Table S7 uses selection/hybrid_fi2_v1.json and selection/hybrid_fi2_v2.json. The H1 prefix of the original one-candidate checkpoint denotes the model shared by A and B. It is distinct from the paper's H1 hypothesis. The additional ranking loss belongs to C and D only.
- The numerical files use B_s11, B_s22 and B_s33 for B. J_s11 and its other seeds, and R0, have their previous cutoffs. The suffix _k7 denotes matched calibration for the comparators. B already uses k=7. R0 is unpenalized. No R0 policy returned a singleton in FI3.
- We use the pair index to align decisions. A slot of -1 denotes an absent output. The query files give the registered truth in id1 and id2. Transform codes 0, 1, 2 and 3 denote no processing, JPEG 80, JPEG 50 and resizing. We score a reliable lead only if the returned set is nonempty and contains no incorrect ID. The original lead field in results.json counts any overlap.
- The calibration directory contains compact CA2 score and label extracts for the seven source models. We retained the original FI3 predictions, query arrays, saved confidence scores, outcomes and feature vectors. The original digest in design.json refers to the internal lock, which includes local paths. We provide its analysis settings and policies. We include checksums for the packaged copies.
- We include the pair solver and neural modules under source. The original CUDA implementation used PyTorch 2.11 and CUDA 12.8. The first 1,024 binary rows of weights/keys.npy form the registry. The H1 checkpoint stores its state dictionary under weights. We use the one-pair Hybrid model with mask_extra=False.
- We provide earlier COCO and FI2 records at https://github.com/Michael-John-73/LVITABSSI with their original numbering and checksums. The earlier Figures 2, 3 and 4 now appear as Figures 3, 4 and Supplementary Figure S4. The earlier Tables 2 and 3 are now Tables 3 and 4, and the original processing counts accompany Supplementary Table S5.

We distribute derived numerical data for replay. Original captions, source images, external model checkpoints and the complete image-generation environment are outside this package.
