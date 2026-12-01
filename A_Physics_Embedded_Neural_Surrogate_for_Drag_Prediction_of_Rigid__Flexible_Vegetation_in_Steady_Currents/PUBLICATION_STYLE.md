# Publication figures, tables and reproduction

The latest manuscript PDF is **build_publication_latent_20261015/manuscript.pdf**: 20 pages including highlights, eight figures and eleven tables. It retains the modular RBF comparisons and adds the frozen angle-conditioned latent follow-up, with the initial solver-embedded pilot preserved in Appendix B. The principal framework retains the restrained journal design. All earlier build directories, including build_publication_differences_20261012/, remain revision history. Paths below are relative to this manuscript directory; the final two sections document the new latent assets and checks.

This integration applies the previously adopted ARS visualization and formatting guidance to the Ocean Engineering / elsarticle two-column draft. The 2026-10-12 presentation work is documented below as history; the 2026-10-15 integration reports the separately completed latent experiments. It is not certification of submission readiness or venue alignment.

## Principal framework

The main figure is figures/framework_20261012_restrained/revision_01/framework.pdf, accompanied by 600 dpi PNG, editable SVG, preview, an independent PDF raster, metadata, check records and a script snapshot. Native size is 183.462 × 90 mm; PNG dimensions are 4333 × 2125. STIXGeneral matches the quantitative figures. Base text is at least 8.5 pt and mathematical characters at least 8.05 pt. The PDF is vector with embedded fonts; SVG text remains editable when the STIX fonts are installed.

The diagram uses four open, aligned stages: physical inputs, angle-specific RBF responses, fixed physics and source correction. Thin rules and arrows replace colored cards, shadows, stacked sheets and icons. Two source-fitting annotations sit above the runtime path; optional target calibration sits below it. The physical-parameter bypass and the frozen-model condition remain explicit. The graphic contains 68 English words, plus equations. Detailed parameter selection stays in the methods, and the integrated caption is shorter than the previous version.

The framework is monochrome; hue does not encode process identity. Text contrast is at least 9.74:1 and the light rules have 3.45:1 contrast on white. Solid versus dashed arrows distinguish inference from fitting/selection. Layout checks report no text overlap, out-of-canvas text or connector/text intersection. A separate reviewer accepted the actual PNG and independently rendered PDF, including the algorithm paths and export checks; independent_verification.json records the result. The previous AI-style diagram and its qualified teal-color audit remain archived under figures/ai_framework_20261012/revision_02/; they are not the current figure.

The historical neural diagram remains native TikZ in the appendix, with readable 8.5–9 pt text, dark outlines and its existing detached-scale and beam-normalization caveats. An earlier standalone copy is available under build_publication_20261012/diagrams/historical_neural_architecture.*.

## Quantitative figures

The unchanged target_curves and test_errors assets are in figures/publication_20261012_final/. The new overview and detail are in figures/method_differences_20261012/revision_01/. The former absolute-metric normal_six_groups figure is retained as history and is no longer included.

| Asset | Canvas (mm) | PNG pixels |
|---|---|---|
| target_curves | 183.462 × 130 | 4333 × 3070 |
| test_errors | 183.462 × 78 | 4333 × 1842 |
| normal_group_gains | 183.462 × 101 | 4333 × 2385 |
| normal_group_detail | 183.462 × 150 | 4333 × 3543 |

All use vector PDF, embedded STIXGeneral fonts, 600 dpi PNG and fixed physical canvases. Full manuscript width is 522 TeX pt = 183.462 mm; column width is 252 TeX pt = 88.568 mm. Labels/headers are 9 pt, ticks/legends 8.5 pt, panel letters 10 pt. Axes are 0.6 pt, grids 0.35 pt, model lines 1.2 pt. Captions are below figures. No tight bounding-box scaling changes the intended print dimensions.

| Method | Color | Secondary encoding |
|---|---|---|
| MATLAB | #2a78d6 | dashed lines / circles |
| Modular | #eb6834 | solid lines / squares |
| Eight-anchor | #873b9c | dash-dot lines / triangles |
| Experiment | #222222 | filled circles |
| Calibration anchors | black/white | open diamonds |

The final blue/orange/purple palette was executed through the dataviz validator against white with all pairs: all checks pass, CVD minimum 9.7 (tritan 20.6), normal-vision minimum 18.8, all method-mark contrasts at least 3:1. The exact command and result are in palette_validation.json. This replaces the earlier green eight-anchor series with 2.82:1 contrast. The error-figure common legend says “Modular” because its conventional-split panel includes all materials during training; only transfer is described as no-anchor.

Target curves connect only the 19 saved predictions per configuration. Open diamonds identify two anchors per curve, with shading at 0.475–0.500 m/s; common68 excludes all eight for every method. Full76 is a separate comparison. Two target curves worsen.

The new six-group overview uses ΔRMSE = RMSE_MATLAB − RMSE_Modular and ΔR² = R²_Modular − R²_MATLAB, so positive values favor Modular. Gray open circles show the five paired split differences; black diamonds and horizontal intervals show their mean ± sample SD of the differences (ddof=1). This is neither a difference of two SDs nor a confidence interval. All six groups remain in the fixed material–width order, including the slightly unfavorable PVC 20 mm mean. The five overlapping partitions contain 240 test appearances of 155 unique records.

The detailed example is guijiao, 20 mm, selected after inspecting all six groups for the largest relative reduction of five-split mean RMSE: 0.12441493341096477 N to 0.08853742635667695 N, or 28.83697806257549%. The percentage is the difference of the means divided by the MATLAB mean, not the mean of five percentages. This is a descriptive, test-conditioned showcase of conventional testing with all three materials represented in training; it is not no-anchor transfer or a new independent validation.

The 2 × 2 detail shows force above and signed residual (prediction − experiment) below, with columns for the original orientation labels 0 and 180 and matched scales. It includes all 40 saved test appearances of 26 unique rows, with 20 appearances of 13 rows per orientation. Measurements (black crosses) and MATLAB (open blue circles) are drawn once per distinct input; every Modular test prediction (orange square) is shown. For visibility, seeds 1/7/42/123/200 have display-only U offsets −0.008/−0.004/0/+0.004/+0.008 m/s. Both actual U and U_plot are stored in the CSV companions. No line, smoothing or unsampled prediction is added. All 11 worsening appearances for label 0 remain visible; all 20 appearances for label 180 improve in absolute error.

Both new figures include vector PDF/SVG, 600 dpi PNG, previews, independently rendered PDF images, exact plotted-point/interval CSVs, formulas and hash records. The SVG text uses vector paths. Minimum base plot text is 8.5 pt. The blue/orange palette passed the executed validator: worst CVD separation 24.7 (protan; tritan 32.7), normal-vision separation 33.6, both method marks ≥3:1 against white. Legend shapes supplement color; gains use monochrome markers.

## Tables

Seven fragments are included from tables/publication_20261012/: dataset.tex, transfer_matched.tex, normal_test.tex, six_groups.tex, representation_ablation.tex, robust_correction.tex, normal_train.tex. They use booktabs, multirow and siunitx: no vertical rules or resizing, captions above, 9 pt body, 8 pt notes, aligned numeric columns, four decimals for metrics and SD, two for alpha, explicit integer counts. Bold indicates a descriptive best value in a comparable subset, never significance; SD is not bolded.

Common68 and target76 use separate blocks. Normal test counts are 48 pooled/16 per material/8 per material-width group per split; training counts are 180 pooled/60 per material. Means and sample SDs are computed from the five per-split metrics, not concatenated predictions. Training summaries use saved train metrics because the pointwise test CSV has no training predictions. The ablation table retains all 32 failed no-synthetic candidates and the negative gain result. The flexible-correction table retains all three poor source-selected outcomes. table_values.json preserves unrounded values, sample sizes, ranking decisions and source hashes.

## Reproduce from the manuscript directory

Each output directory must be new. These example names are intentionally different from the delivered bundles; choose another fresh path after running them.

```sh
/Users/zyp/miniforge3/bin/python scripts/plot_publication_figures.py --output figures/reproduced_results
/Users/zyp/miniforge3/bin/python scripts/plot_method_differences.py --output figures/method_differences_20261012/reproduced
/Users/zyp/miniforge3/bin/python scripts/build_publication_tables.py --output tables/reproduced_tables
/Users/zyp/miniforge3/bin/python scripts/plot_framework.py --output figures/framework_20261012_restrained/reproduced
```

The new difference-figure command works without optional palette arguments; its metadata then explicitly says the validator was not rerun. To also repeat the original color validation, supply both options below, using another fresh output directory. The validator path is a session-local bundled-skill location; if unavailable, use a retained installation of the same validator and record its hash.

```sh
/Users/zyp/miniforge3/bin/python scripts/plot_method_differences.py \
  --output figures/method_differences_20261012/reproduced_validated \
  --palette-validator /private/tmp/claude-501/bundled-skills/2.1.258/9abc34eb3f58e3d3b9e7f1bf41017c01/dataviz/scripts/validate_palette.js \
  --node '/Applications/AI工具箱.app/Contents/Resources/AIToolsServer/node_runtime/node'
```

Original inputs are resolved relative to each production script. Exact generation commands and hashes appear in figure_metadata.json, table_values.json and framework metadata.json. The difference-figure CSV companions retain full precision, row IDs, seed membership and true/display velocities. Running plot_publication_figures.py also recreates the historical absolute-metric six-group figure; the current manuscript uses the paired version from plot_method_differences.py. New output paths do not automatically replace manuscript includes; the delivered includes remain bound to the reviewed bundles.

```sh
/Users/zyp/texlive/2026/bin/universal-darwin/latexmk -cd -pdf '-pdflatex=/Users/zyp/texlive/2026/bin/universal-darwin/pdflatex %O %S' -interaction=nonstopmode -halt-on-error -outdir=build_publication_differences_20261012 manuscript.tex
/Users/zyp/miniforge3/bin/python scripts/build_publication_trace.py --output build_publication_differences_20261012/figure_table_trace_reproduced.json
```

The delivered build_publication_differences_20261012/figure_table_trace_final.json contains six figures and seven tables: source data/code hashes, captions copied from the actual TeX, actual supporting paragraphs that cite them, and limitations. All 13 artifacts have a citation and all 57 file-hash records match. The earlier figure_table_trace.json in this build describes the initial placement before the final one-line float adjustment; use the final trace. Changing the TeX or assets requires regenerating the trace into a fresh output.

## Archived 2026-10-12 validation and scope

The final build completed successfully: 15 pages including highlights, no LaTeX/package warnings, unresolved references or overfull boxes. The 23 underfull hboxes and four underfull vboxes remain cosmetic diagnostics. The complete contact sheet and the final detail/appendix pages were inspected; no clipping, collisions or caption overlap was observed. Allowing the large detail figure on a float page puts it directly after the gains overview, on physical pages 12–13, before the references; it also removes the unnecessary terminal figure page from the initial 16-page build. Pages 1–12 are pixel-identical between those two builds, including the separately inspected gains page.

build_publication_differences_20261012/final_checks.json records current PDF/TeX hashes, the page review, 57 matching trace records, actual inclusion of the two new PDFs and exclusion of the obsolete six-group PDF. Six XML-invalid control glyphs were removed only from the pdftotext parsing input; all coordinates were retained and no word bounds exceed a page. Current page renders are in page_review_final/; page_review/ describes the initial 16-page placement.

The independent new-figure report is figures/method_differences_20261012/revision_01/independent_verification.json. It accepted the figures with no required corrections after independently recomputing all 30 group/split paired comparisons, 12 mean/sample-SD intervals and six ratio-of-means reductions. Across 282 source-metric/summary scalar checks, the maximum difference was 2.22e-16. It also checked all 40 detailed test appearances, 26 unique rows, 158 plotted-point records and actual SVG positions. Both production PNGs and independent PDF renders were opened; fresh renders matched the inspected versions pixel for pixel. Source and reviewed-asset hashes were rechecked during final integration.

The other 11 artifacts retain their data, captions, rendered assets, generating scripts, historical TikZ block and seven table fragments from the restrained-framework version. Supporting prose changes for the new explanation are recorded in the current trace. Existing numerical audits remain applicable to those unchanged values: the earlier 2,151-scalar audit (maximum difference 4.44e-16) and 38-item original-file check are under build_publication_ai_20261012/review/, with issue resolutions under postfix_review/. Those PDF hashes describe that prior version, not this build. Earlier generation checks covered 357 figure metrics, 468 table metric comparisons and 48 high-precision training summary values; they were not rerun as new experiments.

This revision changes presentation and selects a descriptive display group from saved results. No solver invocation, inference, model fitting, model/seed selection, input-angle changes or training-code changes were performed. Original data and experiment outputs remain authoritative.

Author-list/correspondence confirmation, CRediT, funding, competing interests, release permissions/public repository information, and the preceding study's final bibliography remain author-provided TODOs. The draft is exploratory and is not described as submission-ready.

## Angle-conditioned latent follow-up

The independently frozen follow-up assets are in `figures/latent_followup_20261015/` and `tables/publication_20261015/`. The target-curve figure uses a 183.46 × 123.19 mm canvas (9 pt axis labels, 9.5 pt panel titles, 8 pt ticks and legend) and 600 dpi PNG output; its PDF is the manuscript asset. Four panels show configs 4–7 in the original MAT row order. Black crosses are experiment, dashed blue open circles are the stored MATLAB column, orange squares are the mean of the three `angle_frozen` seeds, and purple triangles are the mean of the three `angle_coupled` seeds. Shaded regions are sample SD across seeds. The figure contains all 19 measured velocities per configuration and no interpolated points.

To reproduce into a new directory beneath the manuscript directory, use the following command (choose another unused output path on subsequent runs). With a separate output root, the report is written there as latent_followup_RESULTS.md and the delivered experiment report is preserved.

```sh
/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  scripts/build_latent_followup_assets.py \
  --output-root build_publication_latent_20261015/reproduction_example
```

The delivered assets were generated with the default output root (the manuscript directory). That default intentionally updates the current figure/table bundle and the follow-up RESULTS.md; use the separate output path above for reproduction. The generator also builds latent_pilot_summary.tex from the archived six pilot CSVs and comparison.json, leaving the old experiment files untouched.

The generator reads only the frozen follow-up summary, all 24 target prediction CSVs and protected MAT columns. It does not train, fit, invoke MATLAB or select a seed, arm, checkpoint or plotted subset from target performance. It verifies target row IDs 76–151, aligns `Y0` and the stored MATLAB column, recomputes the metrics, checks the freeze manifest and checks the protected-file hashes. `figures/latent_followup_20261015/independent_verification.json` is the machine-readable verification record.

The three table fragments are `tables/publication_20261015/latent_followup_summary.tex`, `latent_followup_per_config.tex` and `latent_followup_source.tex`. They use booktabs, no vertical rules, four-decimal metrics and explicit mean ± sample SD notation. The captions must retain the source-only checkpoint rule and state that the target numbers are retrospective because the target set was viewed during historical development. The summary table includes all eight arms, including fixed physics, scalar load, plain ANN and the lower-performing coupled path; the per-configuration table retains all four target configurations.

The follow-up is a scientific diagnostic rather than a replacement for the modular RBF result. The three angle descriptors are effective configuration descriptors; they are not identified Cd, shielding, shape or component-force parameters. `angle_frozen` does not represent a newly re-equilibrated shape, while `angle_coupled` is the explicit feedback test and must remain reported even though it is worse. The manuscript should state that both angle-aware paths remain below MATLAB and that no independent shape or component-force observations were available.

The fresh publication build uses:

```sh
/Users/zyp/texlive/2026/bin/universal-darwin/latexmk \
  -cd -pdf \
  '-pdflatex=/Users/zyp/texlive/2026/bin/universal-darwin/pdflatex %O %S' \
  -interaction=nonstopmode -halt-on-error \
  -outdir=build_publication_latent_20261015 manuscript.tex
```

The command above records the delivered build. For a separate reproduction, choose a new outdir, for example build_publication_latent_20261015_reproduced. After compilation, inspect the target-curve page and all table fragments for clipping, float placement, unresolved references, duplicate labels, package warnings, overfull boxes and embedded fonts. Generate a new trace in the new build directory; do not overwrite earlier publication builds.

## Final 2026-10-15 validation

The delivered 20-page PDF has eight figures and eleven tables, including the unchanged modular evidence, the angle-conditioned follow-up and the archived pilot. Appendix B retains the six-arm 100-epoch pilot table and its four-configuration force/residual figure. All new tables use booktabs; the source-validation table and overall summaries use 9 pt text with local column spacing, without geometric resizing. The angle equation uses two lines within a column.

The final latexmk run succeeded with no unresolved references, package warnings or overfull boxes. Thirty underfull hboxes and four underfull vboxes remain disclosed layout diagnostics. All 38 font subsets are embedded. The complete contact sheet and physical pages 5, 8, 10, 11 and 18 were opened for visual inspection, with no clipping or overlap observed. Bounding-box checks covered 12,512 words. Eight XML-invalid control glyphs were removed only from parsing input, without modifying the PDF.

The final trace, build_publication_latent_20261015/figure_table_trace_final.json, contains all nineteen artifacts, copied captions and citing paragraphs, data/code/asset hashes and limitations. All 191 file-hash records match and every artifact is cited. final_checks.json records the PDF and TeX hashes, 103 checked follow-up freeze entries, 41 checked pilot freeze entries, protected inputs, and 49 unchanged records from the preceding publication trace. The three preceding AI/restrained/difference manuscript PDFs retain their recorded hashes.

The follow-up verification performs 656 scalar comparisons, with maximum absolute difference 2.22e-16: target metrics are recomputed from every prediction CSV, and source seed aggregates are recomputed from the frozen source metrics. This does not constitute an independent validation of the physical assumptions or of historical data isolation. A separate read-only text check corrected the config-6 exception to MATLAB superiority and the config-4 exception to coupled deterioration. Both remain explicit in the results and conclusions.

A fresh regeneration in build_publication_latent_20261015/reproduced_assets/ reproduced the follow-up PDF, PNG, plotted-point JSON and all four new table fragments byte for byte, while preserving the canonical RESULTS.md. PDF timestamp metadata is omitted by the generator. The exact checking script is verify_publication.py in the delivered build; it creates outputs exclusively, so use a fresh build/reproduction path when repeating it. The summary and per-configuration tables average seed-wise metrics, while the plotted lines average predictions; these are distinct operations.

Both angle-conditioned variants remain below MATLAB in pooled target accuracy. Coupling improves config 4 relative to the frozen closure but worsens configs 5–7 and pooled metrics; config 6 is the numerical exception where the angle-conditioned variants have lower mean RMSE than MATLAB. No significance or recovered-physics claim follows. All target follow-up results remain retrospective, all angle-aware checkpoints were selected at the fixed 300-epoch cap, and author metadata, disclosures and release permissions remain unresolved TODOs.
