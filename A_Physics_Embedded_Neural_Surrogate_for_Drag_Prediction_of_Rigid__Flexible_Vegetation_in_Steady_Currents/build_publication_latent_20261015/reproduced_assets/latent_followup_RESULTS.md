# 角度不变量 latent closure follow-up 结果

日期：2026-10-15  
实验目录：`myproject/experiment_results/latent_science_20261013_followup`  
实验性质：预注册的源材料训练、冻结后统一目标回顾性评价；不是新的盲测。

## 结论先行

在固定的显式有限转角梁物理层上，加入三个预先定义的角度不变量作为闭合输入后，`angle_frozen` 的三 seed 源验证 RMSE 为 `0.295947 ± 0.000792 N`，目标 76 条记录的回顾性 R² 为 `0.774251 ± 0.034935`，RMSE 为 `0.297468 ± 0.022752 N`。这比旧 shared-closure 的目标 R² 约 0.60 有明显改善，但仍低于保存的 MATLAB 参考 R² `0.972696`、RMSE `0.103653 N`。

`angle_coupled` 的目标 R² 为 `0.729623 ± 0.008116`，RMSE 为 `0.326156 ± 0.004887 N`，低于 `angle_frozen`。因此本轮没有观察到把同一个角度修正反馈到形变平衡中带来的总体预测收益；config 4 的局部收益仍需保留。当前结果支持配置相关的有效载荷表达改善，不能证明真实形变机制得到恢复。

## 数据权限与冻结协议

正式训练固定使用 152 条源材料记录、既有 seed=7 行映射的 114/38 train/validation 划分、CPU float64、9 模态/64 Gauss 点、AdamW（学习率 5e-4，weight decay 3e-4）、300 epochs 上限、patience 250 和源 validation force objective checkpoint。候选、三个初始化 seed（7、42、123）、特征定义、训练预算和停止规则均在目标读取前固定。

三个角度输入为 `mean(sin^2(theta))`、`std(sin^2(theta))` 和列对之间 `mean(sin^2(theta_i-theta_j))`。它们使用原始 MAT 中的原始角度，并只作为网络输入；物理求解器继续接收 raw 17-dimensional input。它们是有效配置描述量，不解释为真实 Cd、shielding 或形状。

源训练共完成 24/24 个运行，全部 checkpoint 往返通过；冻结清单校验状态为 `PASS`，覆盖 `103` 个文件，evaluation metadata 的 freeze hash 与清单为 `cada8cbb1444b202c80348a48a57180426ac1cacf138a08e31c62f36235fb678` / `cada8cbb1444b202c80348a48a57180426ac1cacf138a08e31c62f36235fb678`。保护文件哈希复核状态为 `PASS`。

目标评价在 freeze 后一次性读取 76 条 Rguijiao 记录和保存的 MATLAB 列。由于目标材料和相关开发结果在历史阶段已经查看，所有目标数字均称为 retrospective；目标标签没有参与候选、seed、epoch、特征、checkpoint、停止或绘图选择。

## 三 seed 源验证

| Model | Source validation R² | Source validation RMSE (N) | Parameters | Selected epochs |
|---|---:|---:|---:|---|
| fixed_physics | 0.581652 ± 0.000000 | 0.455402 ± 0.000000 | 0 | 0×3 |
| output_gain | 0.603742 ± 0.000000 | 0.443216 ± 0.000000 | 1 | 300×3 |
| scalar_load | 0.581652 ± 0.000000 | 0.455402 ± 0.000000 | 1 | 0×3 |
| neural_frozen | 0.616493 ± 0.000212 | 0.436027 ± 0.000120 | 385 | 300×3 |
| neural_coupled | 0.608572 ± 0.002795 | 0.440505 ± 0.001571 | 385 | 300×3 |
| plain_ann | 0.421350 ± 0.194782 | 0.530740 ± 0.088101 | 481 | 300×3 |
| angle_frozen | 0.823324 ± 0.000946 | 0.295947 ± 0.000792 | 433 | 300×3 |
| angle_coupled | 0.712253 ± 0.000782 | 0.377686 ± 0.000513 | 433 | 300×3 |

角度闭合在三个 seed 上都选择 epoch 300，因此 300 epochs 是预先固定的上限，不能写成已经充分收敛。`plain_ann` 的 seed 波动明显，不能从这三个运行推出普通 ANN 的一般性结论。

## 目标总体和四配置结果

保存的 MATLAB 参考为：R² `0.972696`，RMSE `0.103653 N`，MAE `0.078633 N`。

| Model | Target R² | Target RMSE (N) | Target MAE (N) |
|---|---:|---:|---:|
| fixed_physics | 0.600669 ± 0.000000 | 0.396405 ± 0.000000 | 0.285129 ± 0.000000 |
| output_gain | 0.624696 ± 0.000000 | 0.384295 ± 0.000000 | 0.294505 ± 0.000000 |
| scalar_load | 0.600669 ± 0.000000 | 0.396405 ± 0.000000 | 0.285129 ± 0.000000 |
| neural_frozen | 0.596072 ± 0.000821 | 0.398680 ± 0.000405 | 0.284884 ± 0.002590 |
| neural_coupled | 0.597355 ± 0.000771 | 0.398046 ± 0.000381 | 0.282916 ± 0.001248 |
| plain_ann | 0.531795 ± 0.231920 | 0.421071 ± 0.102016 | 0.320215 ± 0.058750 |
| angle_frozen | 0.774251 ± 0.034935 | 0.297468 ± 0.022752 | 0.220162 ± 0.014932 |
| angle_coupled | 0.729623 ± 0.008116 | 0.326156 ± 0.004887 | 0.236329 ± 0.006447 |

| Config. | MATLAB RMSE (N) | angle_frozen R² / RMSE (N) | angle_coupled R² / RMSE (N) |
|---|---:|---:|---:|
| config 4 (20 mm; label 0) | 0.111152 | 0.723016 / 0.360724 | 0.907377 / 0.209979 |
| config 5 (20 mm; label 180) | 0.130377 | 0.670832 / 0.426539 | 0.433361 / 0.559633 |
| config 6 (10 mm; label 0) | 0.100000 | 0.945721 / 0.088938 | 0.931497 / 0.099913 |
| config 7 (10 mm; label 180) | 0.060193 | 0.836978 / 0.178174 | 0.703799 / 0.240169 |

`angle_coupled` 在 config 4 的 RMSE 为 0.209979 N，低于 frozen 的 0.360724 N；但在 config 5–7 和总体指标上更差，其中 config 5 约为 0.560 N。MATLAB 在 config 4、5、7 和总体 RMSE 上更低；config 6 的 frozen/coupled 均值分别为 0.088938/0.099913 N，低于 MATLAB 的 0.100000 N，后一个差距很小。这是数值比较，不代表统计显著优势。四配置表和图保留全部配置，没有按照目标表现删组；表中是逐 seed 指标的均值，不是对图中平均预测曲线计算的指标。

## 科研解释边界

本轮支持一个有限的表示诊断：在不增加独立 geometry gain、stem gain、多个 Cd、shielding 或总力 residual 的条件下，配置不变量作为受限闭合输入可以稳定改善源验证，并在目标回顾性评价上改善旧 shared closure。它不支持角度不变量就是唯一正确机制，也不支持已经恢复真实内部物理参数。

`angle_frozen` 的形状保持为 m=1 的基态，修正只进入叶片载荷，因此不能把它的输出解释为修正载荷下的平衡形状。`angle_coupled` 才把同一个修正反馈到平衡中，但其结果更差；这不能被包装为形变反馈成功。数值平衡残差通过只说明求解器路径自洽，不等于当前物理假设得到实验验证。

后续不应根据这些 retrospective 目标结果继续增加角度特征、调 seed、延长预算后挑选 checkpoint，或加入任意总力拟合自由度。若要证明真实形状、分量力、Cd 或 shielding，需要独立观测与新的外部验证协议。

## 复现入口

源训练、冻结和目标评价的命令保存在 follow-up runner 的 manifest 和实验日志中；本报告资产生成命令为：

```bash
/Users/zyp/miniforge3/envs/pinn-seagrass/bin/python -B \
  A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents/scripts/build_latent_followup_assets.py \
  --output-root A_Physics_Embedded_Neural_Surrogate_for_Drag_Prediction_of_Rigid__Flexible_Vegetation_in_Steady_Currents
```

自动生成的表格位于 `build_publication_latent_20261015/reproduced_assets/tables/publication_20261015`，图位于 `build_publication_latent_20261015/reproduced_assets/figures/latent_followup_20261015`。图中显示全部四个配置、实验点、保存的 MATLAB 曲线、三个 seed 的 angle_frozen/angle_coupled 均值及样本 SD 带。

## 资产与哈希

- figure PDF: `98d63f26dd019d9a782308a66027595e57d040412ca1403a4dd31a8f769a8f62`
- figure PNG: `5edafd8fa8b6688d28429313672fc3edb72ec145f5ea323943ae6c41aab92e10`
- followup summary: `a40c2876c54a84ba57ad5e248de71b3e3aa192a65ebb06f6c4e7f5e54e565d0b`
- followup manifest: `922c74705b0218af0e431da13652f1f2c07b7f028c773eb3a7b3d2e95d7d2437`
- source check: `4ba445d6f25a4798594c782078397b7d6dfd362bd0acd3bbbbe0d5bb25b2bf3f`
- freeze manifest: `cada8cbb1444b202c80348a48a57180426ac1cacf138a08e31c62f36235fb678`
- evaluation metadata: `f4239eaf7995fd77f65e60fc32fe158559c1cef1d764e9f3e10a797fbd1e56f8`

本文件只汇总冻结产物与已保存参考值；没有修改主训练代码、MATLAB、原始 MAT、原始角度或 LATEST 指针，也没有提交、推送或发布外部内容。
