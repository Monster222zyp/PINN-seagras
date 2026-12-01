# Publication figure and table review criteria

Scope: the author's 2026-10-12 request to redraw figures and tables for the existing Ocean Engineering manuscript, including their request to use ARS. This is a figure and format revision, not a new experiment or a full manuscript certification.

## References and precedence

Applied ARS resources:

- `academic-paper/references/statistical_visualization_standards.md`
- `academic-paper/agents/visualization_agent.md`

These resources supply the checks for readable typography, statistical labels, accessible encodings, reproducible scripts, and figure/table provenance. The existing Elsevier `elsarticle` document format takes precedence over the references' illustrative APA captions, typography defaults, and column dimensions. Tables have captions above and explanatory notes below. No citation-style change or new author declarations are required by this figure-only task.

## Acceptance checks

1. Physical size matches the actual manuscript column or text width. At final inclusion size, plot text is at least 8 pt; axis labels, panel labels and legends remain legible without enlarging the PDF.
2. Each quantitative figure has vector PDF and PNG at 300 dpi or higher. Font embedding, units, panel ordering and clipping are checked in rendered output.
3. Colors identify the same methods consistently. Line patterns and/or marker shapes preserve identification in grayscale. Palette validation is run; any contrast exception is disclosed and corrected where possible, not described as a pass.
4. Every axis describes its quantity and units where applicable. Focused nonzero ranges on point plots are explicit; no truncated bar baselines, dual axes, decorative 3D, fabricated confidence intervals or significance symbols.
5. Target curves distinguish 68 non-anchor test observations from eight calibration observations. Full-76 results and common-68 results remain separate comparison sets.
6. Conventional split summaries use five per-seed metrics and sample standard deviation (`ddof=1`), not a metric computed by concatenating repeated predictions. Error bars represent partition variability; the five overlapping splits are not independent experiments.
7. The six material-by-width groups remain visible, including the PVC 20 mm exception. No unfavorable curves or failed ablation candidates are omitted to improve presentation.
8. Tables use booktabs rules, no vertical rules, aligned numeric columns, consistent rounding and explicit counts. Best-value emphasis is computed within comparable subsets, respecting higher-is-better R² and lower-is-better error metrics. Bold values do not imply statistical significance.
9. Captions stand alone: they define methods, subsets, point/line encodings, error bars and relevant limitations. Figure numbers follow first mention; surrounding prose matches the displayed figure.
10. Generated assets trace back to source data and transformation code. A trace records source paths, script hash or exact manual derivation, caption claim, supported manuscript claims that actually cite the artifact, and known limitations.
11. Only presentation code, new assets and necessary manuscript integration change. Original observations, angles, solvers, training logic and saved experimental predictions remain unchanged.
12. Final verification includes independent numerical checks and actual PDF/image inspection. No unresolved references, cropped tables, overlapping legends or overfull boxes remain. Any unresolved issue is reported explicitly.
13. Following the author's feedback that the AI-styled framework was excessive, the principal schematic uses restrained journal typography, thin connectors, generous whitespace and minimal color. Avoid rounded cards, shadows, decorative stacks, badges, lock/document icons and unnecessary diagram prose. Preserve the method's data paths and separate fitting, inference and optional frozen-model calibration.
14. To make differences from MATLAB visible, show paired metric changes with an explicit zero reference and signed residuals against experiment. Retain all six material-width groups in the overview. If a detailed group is selected because its test improvement is larger, state that descriptive selection criterion and show both orientations and every available test split. Clearly distinguish conventional testing from no-anchor transfer; retain real velocities, repeated-row provenance, and any display-only offsets. Error bars on paired differences use the sample SD of the differences.

## Deliverables

- Rebuilt manuscript PDF and editable TeX.
- Separate figure PDFs/PNGs and editable LaTeX tables.
- Reproducible generation scripts with fresh-output-directory support.
- Unrounded numerical companions and a figure/table trace.
- A concise record of checks performed and any remaining limitations.
