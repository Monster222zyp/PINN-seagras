# 2026-10-12 初稿修订记录

本次按已授权范围直接修改 `manuscript.tex`，并新增本日志。本写作会话仅写这两个文件，不修改数据、代码或图文件，不运行 LaTeX 编译，不启动子代理。正文已在父会话接管编译时冻结；后续版面调整由父会话统一处理。

## 已核对的证据

实验根目录：`../myproject/experiment_results/no_anchor_20261008/`。

- 主结果：`regime_comparison_v2/results.json`、`tables.tex`、`split_manifest.json`、`protocol.json`；核对 `regime_comparison.py`、独立 `regime_predictor.py` 及 RBF、gain 实现。五个相关代码文件的 SHA-256 与主协议记录一致。
- 六组测试：`regime_comparison_v2/six_group_test_table.tex`，对应每材料×宽度、每 seed 八个测试记录的汇总。
- 删组诊断：`regime_comparison_v2/target_group_sensitivity.json`；只重算已有预测，没有重新拟合或选择模型。
- 表征消融：`representation_ablation_v2/results.json`、`selection.json`、`verification.json`，并核对表征实现。
- 复杂校正：`robust_components_v2/results.json`、`protocol.json`、`verification.json`，核对独立预测器中的组件与校正定义。
- 历史神经模型：`myproject/train_latent_physics_pinn.py` 的模态载荷、刚度、重构、载荷诊断与 detach 路径。

## 主方法与协议修订

1. 摘要、引言贡献、Methods、Protocol、Results、Discussion、Conclusions 和 Data availability 全部改为已完成实验；移除主实验的 pending/TODO 叙述。
2. 以 modular RBF 为主线，补充主方法 TikZ 流程图：物理输入 → 按初始角度学习归一化列力与末端角 → 固定 shielding 和 stem 组装 → 源数据八系数 gain 与 alpha 混合 → 总力。可选 few-anchor 校准只作用于冻结后的输出。
3. 准确区分两类数据目标：48 个 RBF 规格由源数据 whole-velocity 五折的 MATLAB 总力误差选出；八个 gain 系数由源 MATLAB 总力到实验总力的无正则最小二乘拟合；101 点 alpha 网格按源 OOF 实验误差选出 0.91。教师与 alpha 复用内层折，内层分数不作为无偏测试分数。
4. few-anchor 明确为四个 geometry 各两个高速实验锚点，`gamma=max(sum(p*y)/sum(p^2),0)`。未使用 target solver 标签，不重新拟合教师，不用 common68 标签修改校准规则或超参数。
5. normal 每个外层训练集重新选择教师和 alpha；每 seed 为 180/48，每配置 15/4，每材料 60/16。测试记录不是独立物理状态：48 行中 31–38 行三个归一化组件状态全在其他训练配置中出现，144 个组件中 104–126 个重合。
6. 五次测试共 240 次记录出现、155 个不同实验行，两两测试集重合 7–14 行；标准差明确是划分敏感性，不是独立实验重复或总体置信区间。
7. synthetic80 没有 exact target E 或相同 17D 实验输入，但覆盖中间刚度；whole-U 内层划分针对实验行，同一 synthetic pool 保留在每个训练折中。
8. 独立输入预测器明确指 `regime_predictor.py`，未声称旧 `regime_comparison.py predict` 入口没有训练导入。

## 已写入的主结果

| 数据子集 | 方法 | R² | RMSE (N) |
|---|---|---:|---:|
| common68 | MATLAB | 0.9663858267 | 0.1026541297 |
| common68 | No anchor | 0.9747593283 | 0.0889540369 |
| common68 | Eight anchors | 0.9676681195 | 0.1006770984 |
| target76 | MATLAB | 0.9726962471 | 0.1036534760 |
| target76 | No anchor | 0.9776093231 | 0.0938655674 |

- common68 的 no-anchor RMSE 比 MATLAB 低 13.35%，但 few-anchor 比 no-anchor 高 13.18%；正文、摘要与结论均保留校准退步。
- normal pooled 五 seed 测试 R²：modular `0.97301879 ± 0.00266272`，MATLAB `0.96629090 ± 0.00512127`。五次 pooled RMSE 均改善；PVC 在 seed123/200 变差。
- 六组均值并非全部改善：PVC 20 mm 的平均 R² 为 modular 0.963306、MATLAB 0.964016，另外五组提高。保留三材料聚合均值改善与六组例外的区别。
- 四条目标曲线为两胜两负。去掉 20 mm、label180 曲线后的 57 点，no-anchor R²/RMSE 为 0.967236/0.098593 N，MATLAB 为 0.970813/0.093056 N，优势反转；讨论明确总体改善依赖该配置。
- 增加附录训练集指标表，训练指标与测试指标分离；由保存的每 seed `train` 记录计算均值和样本标准差，不把拟合分数作为测试成绩。

## 消融与复杂校正

- 已将完成的四种表征消融写入正文表格：normalized corrected R² 0.977609，raw components 0.972603，total force 0.961841，normalized/no synthetic 0.937267；同时列出 uncorrected teacher R²、synthetic 数量、alpha 和可用候选数。
- no-synthetic 中 32/48 个 TPS/cubic 候选因部分角度源子集只含一个 E、二维多项式矩阵 rank2/3 而失败，16 个 linear 候选有效。保持原角度，没有以该可拟合性限制否定或重写实验。
- 明确 nominal budget 相同但有效候选空间不同；no-synthetic 差异同时涉及覆盖和可拟合性。raw 增加 width 输入，total force 有自己的缩放及按 geometry 插值，不能视为严格单因素消融或普遍证明归一化/神经方法的优劣。
- robust_v2 已纳入协议、结果小表和讨论：234 配置（45 特征结构×5 ridge +9 bounded）×3 源选择规则，共 702 次目标评价；不是所有 101 个 alpha 都在目标上测试。
- 复杂校正由 pooled/worst-curve/balanced 源规则选择后，target76 R² 分别为 0.447112、0.941024、0.481203。改善 0/1/2/3/4 条目标曲线的记录数为 34/287/335/46/0；没有宣称四条曲线全部改善。
- 复杂校正失败没有被解释为 rank 缺失；其泛化问题与 no-synthetic 的多项式可拟合性问题分开讨论。
- 主比较始终保留 MATLAB-total-to-experiment gain 定义；明确区分旧 artifact 的原 correction 与新 teacher-residual 回归。两者在当前数据上的数值接近不意味着一般等价。robust_v2 原始行号 metadata 的修正不被描述成训练数据发生改变。

## 神经历史方法和物理表述

- 大段 neural 架构、历史 TikZ 图、模态关系、bounded residual 和训练目标移至附录；主文仅保留历史对照定位。
- 保留有效 Galerkin 恒等式，同时指出历史实现将载荷 `L ∫qφ dξ` 与 `EI λ⁴ M/L⁴` 配对；相同载荷约定下正确刚度为 `EI λ⁴ M/L³`，不能写成“归一化已吸收到实现”。历史性能不能证明修正后算子的性能。
- 说明历史 streamwise force 使用初始角度尺度和标量 reconfiguration 的近似，避免把通用积分公式等同于逐点实现。
- 将 detached 项准确写成归一化载荷重分配的模态投影，补充其公式，明确没有优化梯度，不能称标准 `EIw''''-q` 方程残差或 active PINN constraint。
- 旧 neural few-shot 0.976043 和旧 15.6% 说法仅在附录作为受污染、排除的历史证据说明，没有进入新表；未虚构匹配协议的 neural 实验。
- 保留原有八条文献及作者信息；没有补造前作出版信息或 DOI。

## 表与图接入

- 主表只直接输入 `../myproject/experiment_results/no_anchor_20261008/regime_comparison_v2/tables.tex`，移除旧目录 fallback。
- 六组表直接输入同目录 `six_group_test_table.tex`。
- 三张结果图均以 `figure*` 引用 `figures/regime_20261012/target_curves.pdf`、`test_errors.pdf`、`normal_six_groups.pdf`。
- target caption 明确 diamonds 为八锚点且排除 common68 测试；normal caption 明确固定示例 seed7、每组八测试点、不是优选 seed；errors caption 明确五 seed paired markers 和重叠划分性质。
- 主 RBF 图采用黑白直接标注，使用 `resizebox{\textwidth}{!}` 限宽；历史架构图也限宽并移入附录。结果图文件由父会话提供，本会话只读查看，不修改。

## 本会话检查和交接

只读静态检查通过：两个外部表路径和三张 PDF 路径均存在；交叉引用无缺失或重复 label；八个引用键与八条 bibliography 对应；LaTeX 环境和花括号配对；没有旧表 fallback 或已完成实验 pending 语句。摘要约 250 个空白分隔 token。未运行 LaTeX 编译，不能将静态检查等同于版面验证。

主运行保存的完整搜索 NaN replay 与独立审计范围有区别：正文表述为“saved checks”，没有声称独立审计重新执行全部 48 个候选。表征消融引用其单独验证文件的完整目标标签扰动与 120 指标重算记录。历史目标暴露仍明确为 exploratory；MATLAB runtime 不需要目标实验力，但其历史参数校准来源未知；没有 same-hardware timing，不宣称加速。

写作会话交接事项：由父会话完成编译及版面检查，尤其双栏浮动体顺序、六组表和较长附录图表；作者/通讯邮箱、CRediT、利益声明、资金与致谢、公开数据发布信息、前作最终书目信息/DOI 仍保留 TODO，不做推测。所有已完成主实验、六组汇总、表征消融与 robust_v2 已入稿，无需继续等待实验后填。

## 父会话收尾修改

- 收紧实验矩阵表的列间距，修复单栏表格 13.4 pt 的水平溢出。
- 将主比较的 alpha 表述限定清楚：跨材料实验取 0.91，常规划分使用各外层训练集独立选出的值。
- 直接读取原始 MAT 核对物理常量及 Ca 定义，二者与正文一致；补入最近 synthetic E 为 3.5286e6 Pa、与目标相差约 0.60% 的覆盖信息。
- 修正 elsarticle 附录标签自带 Appendix 导致的重复文字，并处理对应作者脚注的 PDF 元数据转换及 highlights/正文重复页码的超链接目标。
- 核对原先清单中 37 个实验产物的 SHA-256 全部一致，补入新增删组诊断文件，清单现包含 38 项。该清单仅覆盖列出的实验产物，不涵盖全部仓库文件或论文 PDF。
- 编译输出保存在 build_modular_20261012/，未覆盖论文目录原有的 manuscript.pdf。
- 最终 latexmk 返回 0；PDF 共 15 页（含 highlights）。最终日志无 LaTeX/package Warning、Overfull box、未解析引用或重复 PDF 链接目标。已查看全页总览和关键表图页，未见裁切或重叠；双栏浮动体按模板单独分页，末页为训练集附录表。
- 最终检查记录为 build_modular_20261012/final_checks.json，包含 tex/PDF SHA-256 和 38 项实验产物校验结果；页面总览为 build_modular_20261012/final_pdf_review/contact.png。

## 2026-10-12 publication asset integration

- Manuscript result figures now use the separate `figures/publication_20261012/` bundle: `target_curves.pdf`, `test_errors.pdf`, and `normal_six_groups.pdf`. Existing result figures and saved predictions remain unchanged.
- All seven manuscript result/data tables now use `tables/publication_20261012/` fragments, including the wrapped one-column experimental matrix. The fragments preserve explicit counts, source-only selection notes, failed no-synthetic candidates, the PVC20 exception, negative flexible-correction rows, and the training/test distinction.
- The conventional-results prose and captions describe all five seeds (1, 7, 42, 123, 200), overlapping split limitations, fixed eight-record group counts, and mean plus sample-SD intervals. The obsolete fixed-seed-7 parity description was removed.
- The main modular TikZ diagram and appendix historical neural TikZ diagram use native dimensions, 8.5--9 pt text, 0.6 pt black outlines/arrows, light fills, and no resizing. The runtime path, training-only solver-label path, optional frozen-output calibration, detached neural scale, and historical normalization caveat remain explicit.
- Added `PUBLICATION_STYLE.md` with physical figure sizes, typography, colors, table conventions, generation/build commands, output paths, and unresolved author metadata TODOs. Final build and page-review results will be recorded after compilation in `build_publication_20261012/`.

## 2026-10-12 final publication integration verification

- Final artifact: `build_publication_20261012/manuscript.pdf`, 14 A4 pages including highlights. The requested latexmk command returns 0. Figures 2–4 are the three numerical publication assets; all seven publication tables are included once. The prior modular PDF remains separate.
- The final page review used `pdftoppm` at 144 dpi and `pdftotext` layout/bounding-box extraction. The contact sheet and individual pages are in `build_publication_20261012/review_final/`; `integration_checks.json` records hashes and measured dimensions. A final rebuild produced the same fourteen rendered page images byte for byte. No table/figure clipping, overlap, giant floats, unresolved references/citations, duplicated labels, or duplicated Appendix text was found.
- The final log contains no LaTeX/package Warning and no Overfull box. It does contain 28 cosmetic Underfull diagnostics (23 horizontal, five vertical); these are disclosed and were visually reviewed. All 22 manuscript PDF font subsets are embedded. Numerical PDFs are vector, 183.462 mm wide, with heights 130/78/98 mm; PNGs are 600 dpi.
- Training metrics are queued in Appendix A before the longer historical neural Appendix B. This retains automatic numbering and avoids an otherwise isolated terminal table page. The main and historical diagrams remain native TikZ; standalone sources/PDFs/600 dpi PNGs are retained under `build_publication_20261012/diagrams/`. The detached-scale path, source/synthetic training labels, MATLAB-free inference, optional frozen-output calibration, and historical normalization caveat remain explicit.
- Saved-data recomputation passed 468 pointwise table comparisons, 120 test/group summary comparisons, and 357 scalar figure checks. Independent 50-digit arithmetic verified all 48 training means/SDs, with maximum deviation 1.11e-16. All seven regenerated table strings match the included fragments exactly. No fitting, inference, model/seed selection, or research expansion occurred.
- The original-file manifest contains 429 entries. All 428 data/code/asset entries other than the externally revised production plotting script still match. Experiment inputs, original MAT files and angles, MATLAB/latent training code, saved results/predictions/selections, provenance figures, and approved publication bundles are unchanged by this integration.
- The current production plotting script differs from the version that created the approved green-palette bundle. It was not edited. An exact historical generator was recovered as `build_publication_20261012/review_final/plot_publication_figures_recorded.py`; SHA-256 `39f73f06d86baae7e68616a3bbf795ecd2c9e430be3060dfe008c2b752ea155f` matches the original metadata. Running that snapshot with explicit source/output arguments reproduced all three PDFs and three PNGs byte for byte. `PUBLICATION_STYLE.md` records the commands and the need for fresh output directories.
- The all-pairs palette validator passes separation checks. The retained green has 2.82:1 contrast against white; distinct line/marker encodings, labeled legends, and numerical companions remain present. The negative calibration result, two-improve/two-worsen target curves, PVC20 exception, 32 failed no-synthetic candidates, all poor flexible-correction rows, overlapping-split limitations, and exploratory framing are preserved.
- `PUBLICATION_STYLE.md` now contains complete reproduction/build/review instructions and final outcomes. Author/correspondence, CRediT, funding/acknowledgements, competing-interest confirmation, data-release permissions/DOI, and preceding-paper bibliography TODOs remain for the authors. No metadata was invented; no commits, pushes, publication, or additional agents were used.

## 2026-10-12 AI-style framework and final ARS presentation

- 用户追加要求“算法框架图应该更加酷炫，更加偏向 AI 风格”。主框架图替换为 `figures/ai_framework_20261012/revision_02/principal_modular_ai_framework.pdf`：三层监督/推理/校准结构、蓝色分层 RBF 表征、双输出通道、青色物理组装、紫色源校正、参数旁路与冻结标记。未将 RBF 误画成神经网络。
- 新框架原生尺寸 183.462 × 124 mm；PDF 为嵌入字体的纯矢量图，同时提供 600 dpi PNG、可编辑 SVG、脚本和独立图注。独立审校未发现图面缺陷；数学上下标至少 8 pt。修正验证记录中的 CVD 最小值为包含 tritanopia 的 9.6198。装饰性青色的白底对比度 2.82:1 明确披露，其标签、轮廓、图标和阶段编号提供额外辨识方式。
- 最终结果图改用 `figures/publication_20261012_final/`，few-anchor 从低对比度绿色改为深紫 `#873b9c`；蓝/橙/紫配色实际运行白底全色对验证，所有检查通过，最低标记对比度 >=3:1。误差图共用图例采用 Modular，避免把包含目标材料训练的常规划分误标为 no-anchor。
- 三张最终结果图再次运行 357 项数值核对，全部一致；原始预测、角度、MAT 文件、主训练代码和 MATLAB 求解器未改。七张三线表保持已核验数值。
- 新编译目录为 `build_publication_ai_20261012/`，latexmk 返回 0。此前 `build_publication_20261012/` 中的 PDF、检查记录和绿色快照仅描述上一个版次。
- 增加 `scripts/build_publication_trace.py`，最终追溯文件为 `build_publication_ai_20261012/figure_table_trace_final.json`。五图七表全部具备数据/代码哈希、实际图注、实际引用该图表的正文段落和限制；补齐数据表的正文引用。最终独立数值和真实页面审校记录存入同目录 `review/`。
- 重写 `PUBLICATION_STYLE.md`，以最终 AI 图、紫色结果图和最新 PDF 路径为准。没有新增训练实验、修改科学结果或对外发布。
- 独立数值审校完成 2,151 项标量比较，最大绝对差 4.44e-16；38 项原始比较产物哈希均不变。唯一发现是旧追溯文件中六处稿件哈希过期；最终追溯文件恰好更新这六处，50 项哈希全部通过，图注、正文引用及科学内容未变化。原审校报告保留，定点解决记录为 `build_publication_ai_20261012/postfix_review/audit_resolution.json`。
- 修复对应作者邮箱占位符显示字面 LaTeX 命令的问题：将待确认内容移至正常通讯作者脚注，保留作者信息 TODO。重新编译后 15 页中仅物理页 2、3 发生像素变化，已逐页打开检查，无裁切或重叠；其余 13 页与独立审校版逐像素相同。最新日志无 LaTeX/package Warning、未解析引用或 Overfull box；保留 23 个 Underfull hbox 和 3 个 Underfull vbox 诊断。
- 最新 PDF SHA-256：`afc84206df9c6a99ff57c63560651071b4ef277e7539ffd8700851f1292b701d`。本次完成图表制作与整合，作者、声明和参考文献信息仍需作者确认，未宣称整篇可直接投稿。

## 2026-10-12 restrained framework revision

- 用户反馈“AI味太浓了”。主框架改为开放式四阶段流程，采用 STIX 衬线字体、黑白细线、短横线与留白；去掉圆角卡片、阴影、分层薄片、编号徽标和锁/文档图标。图内英文压缩为 68 词，参数选择细节留在方法正文，图注同步缩短。
- 新脚本为 `scripts/plot_framework.py`；图稿为 `figures/framework_20261012_restrained/revision_01/framework.pdf`，同时提供 600 dpi PNG、可编辑 SVG、预览、脚本快照和检查记录。原 AI 版本保留。
- 新图原生尺寸 183.462 × 90 mm，PNG 为 4333 × 2125。正文最小 8.5 pt，数学字符最小 8.05 pt；七个 PDF 字体全部嵌入，无栅格对象。独立审校实际查看 PNG 与 PDF 渲染，未发现图面或算法路径问题；结果记录在 `independent_verification.json`。
- 新论文输出为 `build_publication_restrained_20261012/manuscript.pdf`，14 页。latexmk 返回 0；无 LaTeX/package Warning、未解析引用或 Overfull box；23 个 Underfull hbox、3 个 Underfull vbox 为现存排版诊断。已查看全篇页面总览及主框架、训练表/历史图、末页的完整渲染，无裁切或重叠。
- 更新图表追溯脚本中的框架生成器绑定，生成新目录下的 `figure_table_trace.json`，50 项文件哈希通过、12 项图表均有正文引用。除主框架外，其余 11 项图表的数据、图注、引用段落、资产与生成脚本哈希均与前版一致；本轮未重复数值实验。
- 页面边界核对中，pdftotext 的 XML 输出包含六个无效控制字符，仅在解析时移除这些字符，坐标不变；PDF 未因此修改。所有文字边界均位于页面内。检查记录为 `build_publication_restrained_20261012/final_checks.json`。
- 当前 PDF SHA-256：`66a31e00d130f46e5cc40f66893d125a875b8c5550087477944a4c41a47c8875`。原始数据、主代码和实验结果未改。

## 2026-10-12 paired differences and descriptive group detail

- 用户反馈数据图不易看出新方法与 MATLAB 的差距，建议考虑其他组。六组总图由两种方法的绝对指标改为成对改善量：ΔRMSE = MATLAB − Modular；ΔR² = Modular − MATLAB，均以正值表示改善。保留全部六组、五次划分散点和零线；黑菱形及横线表示差值的均值 ± 样本标准差，不是两种方法标准差相减，也不是置信区间。PVC 20 mm 平均退步仍显示。
- 新增 guijiao 20 mm 两方向的预测值/有符号残差图。该组在六组中五次划分平均 RMSE 的相对降低最大：0.12441493341096477 → 0.08853742635667695 N，降低 28.83697806257549%，五次划分均改善。正文和图注明确这是查看测试结果后选择的描述性示例，属于常规测试，不是 no-anchor 或新的独立验证。
- 详细图包括全部 40 次测试出现、26 个不同实验行；每方向 20 次出现、13 行。实验/MATLAB 按不同输入各显示一次，Modular 显示所有测试预测。种子 1/7/42/123/200 的横向显示偏移为 −0.008/−0.004/0/+0.004/+0.008 m/s，原始流速和显示位置均保存在伴随 CSV 中。无拟合曲线、平滑或新流速预测；方向标签 0 中 11 次误差变大的出现保留，方向标签 180 的 20 次出现均减小绝对误差。
- 新脚本 `scripts/plot_method_differences.py` 仅读取保存结果；资产目录 `figures/method_differences_20261012/revision_01/` 提供两张矢量 PDF/SVG、600 dpi PNG、预览、独立 PDF 渲染、全精度数值 CSV、公式与检查记录。原生尺寸分别为 183.462 × 101 mm、183.462 × 150 mm，正文最小 8.5 pt；两图 SVG 文字为矢量路径。蓝/橙配色实际运行验证通过。
- 独立审校接受两图，required_corrections 为空。重算全部 30 个组/划分对照、12 个差值均值/SD 区间、六组百分比，282 项源指标/汇总标量比较最大差异 2.22e-16；逐一核对 40 次测试出现、26 行、158 个图示记录及 SVG 坐标，实际打开 PNG/PDF 渲染。记录在新资产目录的 `independent_verification.json`。
- 两图已接入正文，主框架继续使用克制黑白版本，七表和两张原有目标/协议误差图保留。初次编译 16 页，详细图延后到参考文献之后；将其浮动选项由 `[t]` 改为 `[tp]` 后，最终 15 页，详细图紧随六组总图，位于物理页 13，参考文献之前。最终全篇总览、详细图和附录页已打开检查，前 12 页与初版逐像素一致，未见裁切或重叠。
- 最终输出 `build_publication_differences_20261012/manuscript.pdf`，latexmk 返回 0，无 LaTeX/package Warning、未解析引用或 Overfull box；23 个 Underfull hbox、4 个 Underfull vbox 为现存排版诊断。最终追溯为 `figure_table_trace_final.json`，六图七表全部有正文引用，57 项文件哈希均通过；同目录未带 final 的 trace 只描述初次分页。
- `final_checks.json` 记录最终 PDF/TeX 哈希、真实编译资产和页面边界检查；除新替换的总图及新增详细图外，11 项图表的数据、图注、资产/脚本、历史 TikZ 和七张表片段均与克制框架版一致。当前 PDF SHA-256：`338465b7bd5ad49d80ea7f2b5a30fdf516539c3fb630dac7ff427c3d1a1ecdb7`；TeX SHA-256：`a14ee782f04fb3a3a8a2d10eb8fc4fcbfe95bf6632bd4b09bacc9ea830561493`。
- 更新 `PUBLICATION_STYLE.md` 和 `PUBLICATION_REVIEW_CRITERIA.md`，补齐复现命令、选组依据、差值标准差、显示偏移与审校范围。未重训、运行推理、改动原始 MAT/角度、主代码或已保存科学结果。

## 2026-10-15 angle-conditioned latent follow-up integration

- 完成独立 sibling 目录 `myproject/experiment_results/latent_science_20261013_followup/` 的预注册 follow-up：固定既有 source seed=7 行映射的 114/38 划分、CPU/float64、9 modes/64 quadrature、AdamW、300 epochs 上限、patience 250、初始化 seeds 7/42/123 和八个预注册 arms；共 24/24 个源训练运行完成。
- 新增的三个角度不变量为 `mean(sin^2(theta))`、`std(sin^2(theta))` 和列对相对角度的 `mean(sin^2(delta))`。使用原始 MAT 角度，不重排或 canonicalize；只作为受限闭合输入，不解释为真实 Cd、shielding 或 shape。
- 所有 checkpoint 只按 source validation force objective 选择，并在 freeze manifest 完成后统一读取 76 条历史上已查看的目标记录。target 结果因此全部标注为 retrospective；目标标签未参与候选、seed、特征、checkpoint、停止或绘图选择。全部 24 个 target CSV 通过独立逐行重算，覆盖 76 rows 和 4 configurations。
- `angle_frozen` 的 retrospective target R² 为 `0.774251 ± 0.034935`，RMSE 为 `0.297468 ± 0.022752 N`；`angle_coupled` 为 `0.729623 ± 0.008116` 和 `0.326156 ± 0.004887 N`，二者均低于保存的 MATLAB `R²=0.972696`、`RMSE=0.103653 N`。四配置、所有 seed、负结果和 coupled 退步均保留。
- 生成并核验 `tables/publication_20261015/` 三张表和 `figures/latent_followup_20261015/` 图。图使用全局 y 上限覆盖实验、MATLAB 和全部 angle-aware seed 预测；config 4 高流速端不再裁切。最终资产哈希为：PDF `98d63f26dd019d9a782308a66027595e57d040412ca1403a4dd31a8f769a8f62`，PNG `5edafd8fa8b6688d28429313672fc3edb72ec145f5ea323943ae6c41aab92e10`，生成脚本 `2bb60c370d24433950a20a0bcc98fb167cb89053a28ffc84ff3188f164003b85`。PDF 移除了生成时间元数据以支持逐字节复现。独立核验文件为 `figures/latent_followup_20261015/independent_verification.json`。
- 本轮再次核对 protected files：主 latent 训练代码、MATLAB 求解器、原始 MAT、synthetic MAT 和 `LATEST.txt` 的既有 SHA-256 全部保持一致。未修改主代码、MATLAB、原始数据、原始角度、既有实验结果或 LATEST 指针；未 commit、push、发布或向外部服务发送研究内容。
- 论文正文已接入 follow-up 的方法、source-only 结果、retrospective target 结果、四配置图表、科学解释边界和局限；最终编译、页面审校和 trace 已完成，记录如下。

## 2026-10-15 final latent publication verification

- 最终文件为 `build_publication_latent_20261015/manuscript.pdf`，20 页（含 highlights）、8 图、11 表。latexmk 返回 0；最终日志无未解析引用、LaTeX/package Warning、重复标签或 Overfull box。保留 30 个 Underfull hbox 和 4 个 Underfull vbox 排版提示，不将它们隐去。
- 查看全篇页面总览，并逐页打开物理页 5、8、10、11、18，覆盖角度公式、source 表、follow-up 图、summary/四配置表和旧 pilot 表图。未见裁切、重叠或丢失数据。38 个字体子集均嵌入，12,512 个提取词的边界均位于页面内；8 个 XML 不合法控制字符只在解析输入中移除，PDF 未被修改。
- 定向只读审查发现并纠正两项结论错误：MATLAB 并非所有配置都优于角度闭合（config 6 是例外）；coupled 并非逐配置均弱于 frozen（config 4 改善，config 5–7 及总体退步）。正文、结论与生成报告已同步限定总体收益，并修正 config-5 frozen RMSE 的六位舍入为 0.426539 N。这些是数值排序，不声称统计显著。
- 新增 Appendix B，保留旧 100-epoch/seed-7 pilot 六个控制和 MATLAB 的完整总体表，以及既有四配置残差图。正文补回 69/76 个源配对流速方向差相反、97/152 条源力超出九点乘子包络的诊断；明确包含源 train/validation，非目标分数、非连续乘子空间的理论下界、非唯一机制识别。
- 独立生成器从全部 24 个 target CSV 重算各 seed 总体/四配置指标，从冻结 source_metrics.json 重算源均值/样本 SD，完成 656 项数值比较，最大绝对差 2.22e-16；校验所选 epoch、参数量和 checkpoint 往返记录。旧 pilot 新表的六个 CSV 总体指标和保存 MATLAB 列另行核对。没有重新求解、训练或按目标选择模型。
- 最终 trace 为 `build_publication_latent_20261015/figure_table_trace_final.json`，19 个图表均有实际正文引用；191 项哈希记录全部匹配。follow-up freeze 的 103 项和旧 pilot freeze 的 41 项逐项通过。前版 trace 所列旧数据、脚本、结果图及表片段的 49 项记录（30 个不同文件）保持一致，AI/克制/差值版三份旧 PDF 的既有哈希均保持一致。
- 在新的 `reproduced_assets/` 中再次生成资产，PDF、PNG、plotted_points.json 和四张新增表全部逐字节相同；另根输出将报告写到该根目录，未覆盖正式 follow-up RESULTS.md。完整检查与复现脚本分别为 `final_checks.json`、`verify_publication.py`。
- 修正了生成器相对路径解析、报告命令中多余的 shell 续行反斜杠、正文 Markdown 反引号和下划线的 TeX 错误；将过长角度公式折行，单栏源表改为 9 pt 字号及局部列间距。现有论文主体结果、原始数据与冻结实验产物保持不变。
- 最终 TeX SHA-256：`8f66849acaced9de819dd1bc1f9d0695e7cdfa5208c3ba0e2e6ff40edc1bd01e`；论文 PDF：`aa6c6c3596d8c168391e044dcd1df413381d6dcf52ccd268bf726b9457a609b0`；trace：`14be9536c021bb99385331fc768dd54a8d9c6269b02ccefc0c12973a4dc0122c`。四张表、生成器及实验清单的哈希见 independent_verification.json 和最终 trace。
- 作者/通讯信息、CRediT、资金/利益声明、数据发布许可和前作书目信息仍有待作者确认的 TODO；不称为可直接投稿终稿。无 commit、push、发布或对外发送研究内容。
