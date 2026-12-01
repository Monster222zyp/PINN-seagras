# 潜变量闭合模型第一轮实验结果

日期：2026-10-13  
实验目录：`myproject/experiment_results/latent_science_20261013`  
实验性质：源材料无锚点训练、冻结后统一评价 Rguijiao 的回顾性初步比较。

## 结论先行

本轮简化的“可微平衡求解器内嵌的潜变量闭合模型”没有达到预先要求的预测目标，也没有超过保存的 MATLAB 结果。主候选 `neural_coupled` 在 76 条 Rguijiao 目标记录上的结果为 `R²=0.600669`、`RMSE=0.396405 N`；MATLAB 为 `R²=0.972696`、`RMSE=0.103653 N`。耦合模型按源验证规则选择了第 0 轮，因此本轮没有证据表明训练更新带来了可靠的源验证收益。

这不是一次“通过指标后再补充物理解释”的结果。数值求解器、隐式一阶梯度、数据隔离和冻结评价协议均通过了各自的检查，但这些检查只说明实现和实验流程达到预设要求，不能说明当前物理假设符合实验。实验结果反而表明，当前“独立叶片、共享载荷修正、遮蔽固定为 1”的模型表达不足以解释不同方向配置之间的阻力差异。

## 实验问题与数据权限

本轮检验的问题是：在测量的刚度、几何和边界条件进入有限转角梁平衡的前提下，一个输入受限、有界的有效叶片载荷闭合，是否能够改善源材料到目标材料的阻力预测，并且形变反馈是否提供额外预测价值。

训练只使用原始 MAT 中排除 Rguijiao 配置 4–7 后的 152 条源材料实验记录及其实验总阻力 `Y[:,0]`。源数据按既有 seed=7 行映射划分为 114 条训练记录和 38 条验证记录。没有使用 synthetic 数据、源求解器标签、目标标签、目标配点、锚点、刚度插值标签或历史模型热启动。训练完成后先冻结 checkpoint、脚本、物理配置、数据和行号，再读取 76 条目标记录进行统一评价。

目标集在历史开发阶段已经被查看，因此本结果是回顾性留出评价，不能称为全新盲测或外部验证。评价使用目标实验总阻力与保存的 MATLAB 总阻力逐行对齐；没有在推理过程中调用 MATLAB。

## 模型和训练协议

正式比较使用显式 `n_modes=9`、`n_quad=64` 的有限转角平面 Euler–Bernoulli 梁。局部法向载荷同时进入平衡求解和叶片阻力组装；茎干系数固定为 1.2，叶片先验系数为 2，遮蔽因子固定为 1。潜变量乘子为 `m=exp(log(2)*tanh(g))`，范围限制在 0.5–2。闭合网络输入为重算的 `log10(Re)`、`log10(Ca)`、`h/L`、`t/L` 和 `b/L`，不接收配置角度；角度通过物理层进入受力和变形。

预先指定并统一训练的六个对照为：

1. `fixed_physics`：固定物理模型；
2. `output_gain`：对最终总阻力施加有界比例修正；
3. `scalar_load`：一个共享标量进入叶片载荷和变形反馈；
4. `neural_frozen`：小网络修正叶片载荷，但形状固定在未修正平衡状态；
5. `neural_coupled`：同一网络修正同时进入载荷和变形反馈；
6. `plain_ann`：使用相同源数据权限和总力目标的普通小型神经网络。

20 轮源试运行后，在目标评价前固定所有学习对照共同上限为 100 epochs，重新用 seed=7 初始化。AdamW 学习率为 `5e-4`，weight decay 为 `3e-4`；checkpoint 只按源验证总力目标选择，并包含 epoch 0。patience 设为 250，因此本轮 100 epochs 上限内没有因 patience 提前停止。该设置是计算预算受限的第一轮比较，不是训练至收敛的性能上限。

完整协议见 [PILOT_PROTOCOL.md](PILOT_PROTOCOL.md)，预算依据见 [TRAINING_BUDGET.json](TRAINING_BUDGET.json)，冻结记录见 [freeze_manifest.json](pilot_seed7_100epochs/freeze_manifest.json)。

## 统一目标评价

所有模型使用同一 76 条 Rguijiao 记录，先冻结后评价。指标由逐行预测 CSV 独立复算，结果与保存的总体及四配置指标一致。

| 模型 | 目标 R² | RMSE (N) | MAE (N) | 源验证 RMSE (N) | 最佳 epoch |
|---|---:|---:|---:|---:|---:|
| 保存的 MATLAB | 0.972696 | 0.103653 | 0.078633 | — | — |
| fixed_physics | 0.600669 | 0.396405 | 0.285129 | 0.455402 | 0 |
| output_gain | 0.613724 | 0.389872 | 0.287974 | 0.449191 | 100 |
| scalar_load | 0.600669 | 0.396405 | 0.285129 | 0.455402 | 0 |
| neural_frozen | 0.606743 | 0.393379 | 0.290172 | 0.451320 | 100 |
| neural_coupled | 0.600669 | 0.396405 | 0.285129 | 0.455402 | 0 |
| plain_ann | -0.209435 | 0.689865 | 0.517936 | 0.730196 | 100 |

`neural_coupled` 与 `fixed_physics`、`scalar_load` 的目标预测逐项相同，是因为耦合模型和标量载荷模型按源验证选择了 epoch 0，初始乘子为 1。这不是由协议检查发现的梯度断开：独立检查确认总力梯度和末端角梯度分别与重新求解平衡的有限差分相差约 `4.34e-10` 和 `2.57e-9`；耦合与冻结形状在有限载荷下也有实质响应差异。它说明在本轮预算和源验证标准下，学习更新没有获得足以被 checkpoint 选择的收益。

`output_gain` 的总体 R² 略高于其他潜变量对照，但它只是最终总阻力的比例校准，且同时缩放茎干和叶片总力，不能作为形变反馈或潜变量机制成立的证据。`neural_frozen` 的结果略有改善，但仍远低于 MATLAB；它也没有证明潜变量对应真实阻力系数。

逐模型、逐配置的完整数值位于 [comparison.csv](pilot_comparison/comparison.csv)、[comparison.json](pilot_comparison/comparison.json) 和 [target_metrics.json](pilot_seed7_100epochs_target/target_metrics.json)。

## 四个目标配置

下表列出预先指定主候选 `neural_coupled` 与 MATLAB 的完整四配置结果；六个模型的全部四配置指标均保存在上述 CSV 和 JSON 文件中。

| 配置 | MATLAB R² | MATLAB RMSE (N) | coupled R² | coupled RMSE (N) |
|---|---:|---:|---:|---:|
| 20 mm；label 0（config 4） | 0.974412 | 0.111152 | 0.961130 | 0.136996 |
| 20 mm；label 180（config 5） | 0.969246 | 0.130377 | 0.145054 | 0.687416 |
| 10 mm；label 0（config 6） | 0.931378 | 0.100000 | 0.668852 | 0.219675 |
| 10 mm；label 180（config 7） | 0.981395 | 0.060193 | 0.543061 | 0.298300 |

四配置曲线和带符号残差已实际检查 PNG 和 PDF 渲染，见 [target_force_residual.png](pilot_comparison/figures/target_force_residual.png) 和 [target_force_residual.pdf](pilot_comparison/figures/target_force_residual.pdf)。图中包含全部 76 条记录，使用统一的力轴和残差轴；实验点、MATLAB 曲线和 coupled 曲线均只连接实测流速，不添加新的插值点。图面检查确认四个面板、图例、零残差线、底部范围说明和坐标标签均完整，没有发现裁切或标签重叠。

图面直接显示了失败位置：20 mm、label 0 的曲线相对接近，而 20 mm、label 180 的 coupled 曲线在中高流速下系统性低于实验；10 mm 的两个配置也保留了明显的系统误差。

## 数值实现与协议结果

本轮采用独立的求解器嵌入模型，不修改主训练代码、MATLAB 求解器、原始 MAT 数据、原始角度或既有 LATEST 指针。

显式 9/64 配置通过了预先设定的数值检查：

- 全部 152 条源输入、三个载荷乘子下的独立强式相对 L² 残差最大为 1.5765%，低于 5% 门槛；
- 独立弱式残差最大约 `2.76e-9`；
- 9/64 到 11/96 的总力相对变化最大约 `1.14e-5`；
- 小载荷斜率相对误差约 `8.49e-8`，长度加倍斜率比约为 8；
- 总力和末端角的一阶隐式梯度有限差分核验通过；
- 根角、自由端边界、零流速、刚性极限、镜像和角度周期性检查通过。

默认 5/32 配置没有通过局部平衡门槛，强式相对 L² 残差最大约 14.918%；7/64 仍约 7.602%。因此正式比较明确使用 9/64，不能把默认设置的失败隐藏为实现细节。数值通过只证明当前离散求解和梯度路径自洽，不证明平面梁、纯法向载荷、固定遮蔽或固定阻力系数适用于实验。

数据协议检查为 PASS：源训练对象只请求源行 X 和 Y0；目标 Y 在训练阶段读取次数为 0；训练标准化只使用训练行；checkpoint 只按源验证选择；冻结后才允许目标评价；完整 state、物理配置、脚本和数据哈希被记录。协议详情见 [protocol_checks.json](protocol_checks.json)，独立定向审查见 [INDEPENDENT_REVIEW.md](INDEPENDENT_REVIEW.md)。

## 为什么当前闭合不能解释目标配置

在正式模型和预算固定后，使用全部 152 条源记录做了描述性结构诊断；该诊断没有读取目标数据，也没有用于重新选择本轮模型。

当前闭合输入对每一对方向配置完全相同：相同材料、宽度、流速和几何量得到同一个闭合乘子。于是，对于每个配置对，物理层只能通过原始角度和已有梁表达产生方向差异，闭合本身不能学习额外的方向相关状态。

在九个 `[0.5, 2]` 内对数均匀乘子上，四组方向配置的实验平均差值均为正，而模型预测的平均差值范围均为负：

| 源配置对 | 实验 `label180-label0` 平均差 (N) | 模型九点乘子下平均差范围 (N) | 全部采样点方向相反 |
|---|---:|---:|---:|
| PVC，20 mm（0/1） | +0.306360 | -1.123234 至 -0.390402 | 18/19 |
| PVC，10 mm（2/3） | +0.217819 | -0.561617 至 -0.195201 | 17/19 |
| guijiao，20 mm（8/9） | +0.203807 | -0.420249 至 -0.169710 | 19/19 |
| guijiao，10 mm（10/11） | +0.084031 | -0.210125 至 -0.084855 | 15/19 |

总计 69/76 个配对流速点在全部九个采样乘子下方向相反，97/152 条源实验力落在该乘子网格给出的力包络之外。即使对每个配对流速单独从九个乘子中选择最优值，源 RMSE 仍为 0.466262 N。固定物理源诊断也显示，label 0 的四组源曲线大多被高估，而 label 180 的四组源曲线全部被低估，呈稳定的配置方向偏差。

这些结果支持一个有限结论：当前共享闭合与当前受力表达的组合缺少能够表达观测配置差异的自由度或机制。它们不能唯一确定缺失机制是遮蔽、切向力、叶片间相互作用、角度定义、边界条件、材料参数，还是实验测量/标签过程；也不能证明改变角度约定就合理。网格诊断不是连续乘子空间的严格误差下界，网格上导数同号也不是区间单调性的数学证明。

此外，在固定茎干系数假设下，有 3 条源实验记录低于固定茎干阻力下界，最大差约 0.014964 N。这是固定茎干假设的限制证据，未在本轮擅自修改系数或剔除记录。

诊断原始文件见 [source_fixed_physics_diagnostic.json](source_fixed_physics_diagnostic.json)、[source_shared_closure_diagnostic.json](source_shared_closure_diagnostic.json) 和 [source_shared_closure_grid.csv](source_shared_closure_grid.csv)。

## 科研解释边界

本轮可以支持：

- 一个有限转角、可微、可独立检查的一阶平衡求解器已经嵌入潜变量闭合试验；
- 在数据隔离和统一 checkpoint 规则下，当前受限模型没有超过 MATLAB；
- 形变反馈的数值梯度路径是有效的，但在本轮预算和数据上没有带来预测收益；
- 当前共享闭合不能解释四组源方向配置的主要差异，因而需要先检查配置相关的受力和相互作用表达。

本轮不能支持：

- 潜变量方向整体无效；本轮只检验了一个强约束、单 seed、100 epochs 的具体模型；
- 已恢复真实 `Cd`、真实形状或唯一的内部物理参数；本轮没有独立形状观测，闭合量只能解释为有效参数；
- 数值残差通过意味着实验物理假设已经验证；
- 普通 ANN 在一般意义上不如物理模型；本轮 ANN 只有一个 seed 和有限 100 epochs，不能作一般性能结论；
- 继续增加 epochs 必然解决配置方向错误；本轮结果不足以作出这个承诺。

历史 latent 结果如原基线约 `R²=0.943469`、辅助标签版本约 `0.959107`、修正梁版本约 `0.919302`，来自不同物理实现、监督标签和实验条件，只作为历史参考，不能与本轮实验总力、严格无目标访问协议直接视为同条件公平对照。含目标锚点的历史高分也不属于本轮无锚点证据。

## 复现入口

使用指定环境和 CPU、float64、两线程。完整正式训练、冻结和评价命令为：

```bash
/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  myproject/experiment_results/latent_science_20261013/run_latent_closure.py train \
  --outputdir myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs \
  --epochs 100 --n-modes 9 --n-quad 64

/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  myproject/experiment_results/latent_science_20261013/run_latent_closure.py freeze \
  --run-dir myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs

/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  myproject/experiment_results/latent_science_20261013/run_latent_closure.py evaluate \
  --run-dir myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs \
  --outputdir myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs_target

/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  myproject/experiment_results/latent_science_20261013/summarize_pilot.py \
  --evaluation myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs_target \
  --output myproject/experiment_results/latent_science_20261013/pilot_comparison/comparison.json

/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  myproject/experiment_results/latent_science_20261013/plot_pilot.py \
  --evaluation myproject/experiment_results/latent_science_20261013/pilot_seed7_100epochs_target \
  --output myproject/experiment_results/latent_science_20261013/pilot_comparison/figures
```

上述目录已经包含实际运行产物。训练实现、协议文件和数据均由 freeze manifest 记录哈希；本报告和最终检查清单是收尾文件，不修改已冻结的实现与协议。

## 后续研究方向

下一步应先让模型对方向标签和配置差异的受力表达变得可检验，再引入更多潜变量。优先级应放在：验证原始角度/配置标签的物理含义，检查切向和法向水动力、列间遮蔽与叶片间相互作用的可观测后果，并寻找独立形状或局部受力观测来约束闭合量。没有这些约束时，增加 `Cd`、遮蔽、总力残差和材料修正等自由度容易重新变成总力拟合，难以证明学到了新的物理。

本轮不修改论文主方法或主张，也不根据目标结果现场改角度、改数据或挑选配置。
