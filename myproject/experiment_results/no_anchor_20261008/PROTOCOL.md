# No-target-experimental-anchor exploratory continuation

This is an exploratory benchmark, not a fresh blind test: Rguijiao results have already been inspected in earlier experiments. No Rguijiao experimental labels may be used in fitting, normalization, checkpoint selection, or hyperparameter ranking in these scripts.

## Fixed routes

1. MATLAB-dependent geometry/log(E) multiplicative correction with eight coefficients fitted only to source experimental training rows. Repeat source partition seeds 7, 1, 42, 123, 200. This is a hybrid, not an independent surrogate.
2. Solver distillation: learn a force/U² response from source training MATLAB labels plus the existing 80 synthetic MATLAB labels; select interpolation hyperparameters ONLY by source validation MATLAB-force RMSE. No target MATLAB labels enter fitting either. Predict using inputs alone, then optionally apply the fixed eight-coefficient correction from route 1. Each geometry has its own response surface; conclusions apply only to the four existing geometries.
3. Negative control: velocity-dependent correction polynomials of degree 0–3 in normalized log(U), reporting every degree and source partition, not only the highest target score.
4. If the beam normalization audit confirms a dimensional error, run a separate corrected-physics experiment without changing the original training module or old checkpoints. Use the original seed-7 training arguments and source-only checkpoint selection. Compare to the existing baseline, not by loading old weights into changed physics.

## Reporting and safeguards

- Source train/validation: 114/38 experimental observations; target: 76 observations.
- Synthetic labels are solver-derived, not experimental anchors; synthetic material stiffness spans the target range. Their provenance must be audited independently.
- No use of existing few-shot PINN predictions as model inputs or supervision.
- Keep all candidate results, including failures; clearly distinguish hyperparameter selection from retrospective target comparisons.
- Invariance test: changing target experimental labels cannot change fitted predictions or selection.
- Record per-geometry metrics, source-validation metrics, artifacts, input hashes, and inference dependency.
- Repeated source splits are not five independent target test sets or five neural initializations.
- No significance claims from five splits of the same 76 target observations.
