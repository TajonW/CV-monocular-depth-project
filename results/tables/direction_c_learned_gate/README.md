# Direction C · 学习哪些位置值得做局部细化

用冻结的 UniDepthV2 和局部灰度引导生成原预测及候选更新。训练标签是原预测的像素 AbsRel 减去完整局部更新后的像素 AbsRel。两组梯度提升回归树分别使用相同的七项图像与预测深度特征，其中全特征组再加入图内不确定性百分位。完整特征定义与选参结果保存在 [冻结配置](frozen_config.json)。

## 数据和公平对照

- 先在 26 张开发图上检查标签和预算。在 600 张开发图上每图抽取最多 1,000 个有效候选像素。按图划分 480/120 张，对比每棵树最多 7 或 15 个叶节点，按边界 AbsRel 为两个模型分别选参，再以完整 600 张数据拟合。冻结模型后评估 195 张开发验证图和 654 张官方测试图。
- 四个等预算组逐图使用完整局部灰度绝对深度改变量之和的 50%。均匀组所有候选位置更新系数为 0.5。三组排序方法使用相同的 10 百分位权重过渡并求阈值以匹配预算。预算在固定裁剪内根据预测候选带计算，真值有效掩码用于标签和评分。绝对改变量以米计，并跨像素求和。
- 评价沿用共同的真值深度边界带、填补后的 NYU 深度和课程范围。AbsRel 等深度误差逐图等权汇总。成对置信区间使用 2,000 次按图重采样，只用于描述结果的不确定性。纹理跳变沿用原不确定性实验的固定候选像素对。计时包含 CPU 局部滤波、该组所需特征和筛选，排除数据读取、评分与 UniDepthV2 模型推理。

## 结果

开发集共抽取 600,000 个训练像素。两组均选中每棵树最多 **15 个叶节点**。195 张开发验证图上，等量均匀组的边界 AbsRel 为 **0.166785**，两组学习方法均约为 **0.163719**。 [内部选参](development_grid.csv) · [开发验证](validation_comparison.csv)

### 654 张官方测试图

| 方法 | 边界 AbsRel ↓ | 全图 AbsRel ↓ | RMSE（m）↓ | δ1 ↑ | 新增纹理跳变 ↓ | CPU 后处理（ms/图）↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 UniDepthV2 | 0.170171 | 0.114546 | 0.39889 | 89.2217% | 0（定义参照） | 0 |
| 完整局部灰度 | 0.168876 | 0.114458 | 0.39704 | 89.2312% | 12,875 | 69.91 |
| 等量均匀减弱 | 0.169296 | 0.114479 | 0.39781 | 89.2320% | 4,507 | 72.24 |
| 不确定性排序 | 0.169891 | 0.114546 | 0.39789 | 89.2183% | 15,815 | 85.29 |
| 学习筛选（无 confidence） | 0.166498 | 0.114185 | 0.39708 | 89.2621% | 2,721 | 227.47 |
| 学习筛选（含 confidence） | 0.166498 | 0.114184 | 0.39708 | 89.2622% | 2,790 | 232.24 |

含 confidence 的学习组相对等量均匀组的边界 AbsRel 降低 **0.002798**，逐图成对差值的 95% bootstrap 区间为 **[−0.003101, −0.002505]**。508 张改善、145 张变差、1 张持平。相对完整局部灰度，边界 AbsRel 降低 **0.002378**。两组学习方法在测试集上都大幅减少了平坦纹理的新增跳变。加入 confidence 后，边界 AbsRel 仅再降约 **0.00000025**，成对区间跨零。无 confidence 组的输入更少，纹理跳变为 2,721 对，CPU 后处理约为完整局部灰度的 3.3 倍。 [逐图指标](test_metrics.csv) · [汇总与区间](test_summary.json)

- [测试图 #435 改善案例](../../figures/direction_c_learned_gate/nyu_0435_improvement.png)。含 confidence 组相对等量均匀组的图像边界 AbsRel 降低 0.025403。
- [测试图 #297 退化案例](../../figures/direction_c_learned_gate/nyu_0297_regression.png)。同一比较中，边界 AbsRel 增加 0.006824。

## 复现

在已具备 Direction C 缓存和依赖的 Python 3.11 环境中运行。该实验采用 scikit-learn 1.8.0、joblib 1.5.3 和 threadpoolctl 3.6.0。配置见 [direction_c_learned_gate.yaml](../../../configs/direction_c_learned_gate.yaml)。

```powershell
python -m pip install scikit-learn==1.8.0 joblib==1.5.3 threadpoolctl==3.6.0
$env:LOKY_MAX_CPU_COUNT = '4'
python -m src.improvement.run_direction_c_learned_gate pilot
python -m src.improvement.run_direction_c_learned_gate development
python -m src.improvement.run_direction_c_learned_gate test
python -m src.improvement.render_direction_c_learned_gate
```

完整输出和已训练模型位于 `outputs/improvement/direction_c_learned_gate_v1`。本目录保留配置、测试汇总、逐图结果和案例索引。
