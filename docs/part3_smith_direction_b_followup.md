# Direction B 后续实验

最终方法是全局固定尺度 `s=0.94`。尺度由 60 张 NYU 开发图拟合。既有 [Part 3 阶段记录](part3_smith_results.md) 保存选参、开发验证以及官方 654 张 CPU 测试。以下新增记录复用既有缓存，按采集场景配对或分折，使用 filled GT、课程裁剪和逐图等权指标。预测在变换后于评分时截断。

| 证据 | 数据 | 结论 |
|---|---|---|
| [固定尺度正式结果](../results/tables/part3_smith/nyu_test654_fixed094_v1/summary.json) | 官方 CPU FP32 测试 654 张 | AbsRel 0.114609 → 0.101601，RMSE 0.398949 → 0.395713 m，δ1 89.2103% → 89.6715%，389 张改善、265 张退步。 |
| [缓存迁移](../results/tables/part3_smith/nyu_dev_cuda_transfer_v1/summary.json) | 120 张场景留出开发图，120 个场景，同图 CPU 与 CUDA | 原样使用 0.94 后，两端 AbsRel 均降低约 14%。 |
| [候选探索](../results/tables/part3_smith/nyu_dev_direction_b_v1/method_comparison.csv) | CPU 开发图 240 张、218 个场景，五个场景互斥折 | 开关复现固定 0.94。单调曲线改善平均值，但退步尾部更重，未达到冻结晋级条件。 |
| [半曲线补充](../results/tables/part3_smith/nyu_dev_direction_b_half_curve_v1/summary.json) | 同一批 240 张 CPU 开发图及原五折结果 | 较原曲线减轻退步尾部，仍高于固定尺度。此项是事后探索。 |

## 开关与深度相关偏差

开关使用原始预测的对数中位数和相对分位跨度，L2 逻辑回归和阈值选择均在训练折内。五折在 240 张验证图上全部选 0.94，与固定 0.94 逐图相同。相对固定 0.97，AbsRel 低 0.003984，RMSE 高 0.001402 m。事后使用 GT 在两档间选优的参考 AbsRel 为 0.083319。 [冻结规则](../results/tables/part3_smith/nyu_dev_direction_b_v1/frozen_config.json) · [逐图开关](../results/tables/part3_smith/nyu_dev_direction_b_v1/switch_decisions.csv) · [逐折和配对结果](../results/tables/part3_smith/nyu_dev_direction_b_v1/paired.csv)

以 2 m、4 m 分段。原始预测按预测深度分段，有符号相对误差为 +10.48%、+5.28%、+3.64%，五折均显示近段高估更多。按 GT 深度分段，误差为 +13.02%、+3.94%、−5.24%。单调曲线满足距离诊断的试验条件，所有训练折拟合出 2 m 节点 0.92、4 m 节点及以后 0.96。原曲线对固定 0.94 的整图 AbsRel 变化为 −0.000876（138 胜、102 负），四折改善，按采集场景重采样的 95% 区间为 [−0.001957, +0.000212]。对既有仿射，平均变化为 −0.000343，区间也跨零。初次拟合的 60 张在 240 张中，排除这些采集场景后剩 165 张，曲线平均仍低 0.001488，退步尾部仍更重。没有候选触发额外 30 张场景留出图评分。 [距离分段图](../results/tables/part3_smith/nyu_dev_direction_b_v1/distance_bias.png) · [分段结果](../results/tables/part3_smith/nyu_dev_direction_b_v1/distance_summary.csv) · [晋级记录](../results/tables/part3_smith/nyu_dev_direction_b_v1/selection.json)

| CPU 五折 | AbsRel ↓ | RMSE（m）↓ | δ1 ↑ | 较原始退步张数 | 退步 AbsRel P95 |
|---|---:|---:|---:|---:|---:|
| 原始 | 0.111578 | 0.387826 | 89.9144% | — | — |
| 固定 0.94 / 开关 | 0.095772 | 0.371667 | 92.0735% | 92 | 0.053247 |
| 固定 0.97 | 0.099757 | 0.370265 | 91.5795% | 74 | 0.026558 |
| 既有仿射 | 0.095239 | 0.370711 | 92.2908% | 91 | 0.05931 |
| 单调曲线 | 0.094896 | 0.368531 | 92.3383% | 89 | 0.059521 |
| 半曲线 | 0.095065 | 0.369347 | 92.2328% | 90 | 0.054914 |

半曲线按预定 1∶1 比例混合原五折曲线输出与 `0.94*d`，随后才截断。它保留原曲线相对固定 0.94 约 81% 的开发平均收益。相对原始预测，其 P95 较原曲线低 0.004607，较固定 0.94 高 0.001668。判断基于同批开发图，尚无独立新场景或官方测试结果。 [半曲线机器可读配置](../results/tables/part3_smith/nyu_dev_direction_b_half_curve_v1/frozen_config.json) · [半曲线逐图数据](../results/tables/part3_smith/nyu_dev_direction_b_half_curve_v1/per_image.csv)

## 固定 0.94 从 CPU 迁移至 CUDA

120 张为早期场景留出的开发图，两端 MATLAB ID、采集场景及有效像素计数一致，均与 60 张选参图的采集场景互斥。队友记录与本机 CPU 的 UniDepthV2 ViT-S 权重 revision、配置和上游提交相符。CUDA 使用 FP32 权重、FP16 autocast、关闭 TF32，保存为 float32。CPU 使用四线程 FP32。配置和缓存来源的细目及核验边界记录在 [缓存核验](../results/tables/part3_smith/nyu_dev_cuda_transfer_v1/cache_verification.json)。

| 开发条件 | AbsRel ↓ | RMSE（m）↓ | δ1 ↑ |
|---|---:|---:|---:|
| CPU 原始 | 0.109218 | 0.358189 | 89.7741% |
| CPU × 0.94 | 0.093819 | 0.343112 | 92.5311% |
| CUDA 原始 | 0.109151 | 0.358071 | 89.7803% |
| CUDA × 0.94 | 0.093793 | 0.343068 | 92.5358% |

两端改善／退步／持平均为 72／48／0，逐图无方向分歧。CPU 与 CUDA 的 AbsRel 变化分别为 −0.015399 和 −0.015358，退步 P95 分别为 0.053806 和 0.053949。CUDA 变化减 CPU 变化为 +0.00004073，95% 场景配对区间 [+0.00000535, +0.00007662]。三个区间共用 10,000 次重采样，种子 3211。CUDA 在本批开发图上延续了固定尺度收益。软件环境和精度同时变化，硬件单独影响未评估。 [同图配对及区间](../results/tables/part3_smith/nyu_dev_cuda_transfer_v1/paired_summary.csv) · [逐图数据](../results/tables/part3_smith/nyu_dev_cuda_transfer_v1/per_image.csv) · [场景汇总](../results/tables/part3_smith/nyu_dev_cuda_transfer_v1/per_scene.csv)

Direction C 是队友的边界细化实验。先乘尺度再用原版局部灰度的 B+C 是 Smith 与队友方法的 270 张开发图对照，包含 240 张和 30 张两组。 [原 Direction C](../report/direction_c/part3_all_experiments_report.md) · [既有 B+C 记录](part3_smith_results.md#270-张开发图的四组对照)

## 复现

从仓库根目录用 Python 3.10.22、NumPy 2.2.6 和 SciPy 1.15.3 执行。以下复算使用已保存的表格和规则。已有开发划分和 CPU 预测清单集中在 [优化证据目录](../results/tables/part3_smith/nyu_dev_optimization_v1)，未重复存放。五折的场景级配对均值与区间可由逐图数据重算。

~~~powershell
$evidence = 'results/tables/part3_smith'
$cv = "$evidence/nyu_dev_direction_b_v1"
$transfer = "$evidence/nyu_dev_cuda_transfer_v1"
$half = "$evidence/nyu_dev_direction_b_half_curve_v1"
$cpuTable = "$evidence/nyu_dev_sceneholdout_v1/per_image_metrics.csv"
python -B -m scripts.verify_part3_smith_snapshot
python -B -m scripts.verify_smith_direction_b --run $cv --evidence $evidence
python -B -m scripts.verify_smith_cuda_transfer --run $transfer --cpu-archive $cpuTable --check-only
python -B -m scripts.verify_smith_half_curve --run $half --curve $cv
~~~

从原始预测复评分需要 h5py 3.14.0、原 NYU `data/nyu/nyu_depth_v2_labeled.mat` 和 `data/nyu/splits.mat`、本机 CPU 四线程 FP32 缓存及队友 ZIP `nyu_dev_sceneholdout_v1_unidepthv2_cuda_raw_120.zip`。ZIP SHA-256 为 `02fe06d6201606baf6fa1cebfa84a367d9a90863e26779c89e85bdda719001ad`。旧 CPU 克隆还提供 `outputs/nyu/unidepth_v2_vits14_dev15/run.json`。本地缓存根目录按既有开发预测清单组织。CUDA 预检通过本地 Git 对象检查 `bb4af49` 和 `c1cb101` 的历史文件。

~~~powershell
$old = '<CPU clone with the original NYU files>'
$cache = '<checkout root containing the original CPU development caches>'
$cpuHoldout = Join-Path $cache 'outputs/smith_scale_calibration/nyu_dev_sceneholdout_v1'
$zip = '<path to the original CUDA export ZIP>'
$cvReplay = 'outputs/nyu_dev_direction_b_replay'
$halfReplay = 'outputs/nyu_dev_half_curve_replay'
$cudaReplay = 'outputs/nyu_dev_cuda_transfer_replay'
python -B -m scripts.run_smith_direction_b --old-clone $old --evidence $evidence --cache-root $cache --output $cvReplay
python -B -m scripts.check_smith_direction_b_maps --run $cvReplay --evidence $evidence --old-clone $old --cache-root $cache
python -B -m scripts.run_smith_half_curve --old $old --prior $cvReplay --cache-root $cache --output $halfReplay
python -B -m scripts.run_smith_cuda_transfer prepare --old $old --cpu $cpuHoldout --evidence $evidence --output $cudaReplay --zip $zip
python -B -m scripts.run_smith_cuda_transfer score --old $old --cpu $cpuHoldout --evidence $evidence --output $cudaReplay
python -B -m scripts.summarize_smith_cuda_transfer --run $cudaReplay
python -B -m scripts.verify_smith_cuda_transfer --run $cudaReplay --cpu-archive $cpuTable
~~~

原实验的五折原始数组复评分记录见 [原始数组核验](../results/tables/part3_smith/nyu_dev_direction_b_v1/raw_verification.json)。本次整理执行的是已保存表格的复算。
