# Reproducibility files

We release two archives. We extract the numerical ZIP first, then extract the feature ZIP into the same directory for CUDA rescoring.

| Archive | Files and purpose |
| --- | --- |
| [Numerical records](Stable_Signature_reproducibility.zip) | Recorded proposals, scores and accepted IDs, registered truth, locked analysis files, exploratory outputs, paired Brier losses, figures and executable scripts |
| [Feature inputs](Stable_Signature_feature_inputs.zip) | CA2 and FI2 feature arrays, the DV-G2 feature array and target IDs, 1,024 registered test keys, and two frozen seed-11 judge state dictionaries |

We use float32 NPY arrays with 48 features per row. We use the row order of the corresponding query NPZ. CA2 and FI2 each contain four group arrays. The first dimensions are 40,000 and 50,000, respectively. The separate DV-G2 array contains 2,000 rows. The numerical record ZIP supplies the CA2/FI2 target arrays. The feature ZIP supplies the DV-G2 target array.

The feature ZIP includes `FEATURE_SHA256SUMS`. The numerical ZIP includes `SHA256SUMS`. The GitHub repository includes checksums for both ZIP files.

[Execution commands and expected results](../README.md)
