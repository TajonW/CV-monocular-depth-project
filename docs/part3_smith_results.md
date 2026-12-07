# Part 3 阶段结果 · Smith

此快照供组内核对和讨论。表中的 CPU 尺度校准和四组开发对照是 Smith 的实验。Direction C 的局部灰度、学习式筛选和窄结构补全来自队友。当前共同起点为队友的 [f20407f](https://github.com/TajonW/CV-monocular-depth-project/commit/f20407f9daf2ffcc11674110a82c74958bf550b5)，其中包含原 Direction C 提交 [bb4af49](https://github.com/TajonW/CV-monocular-depth-project/commit/bb4af49e9dff285e068d73272f65aef55434cec7)。

[Direction B 后续实验](part3_smith_direction_b_followup.md) 记录逐图开关、距离偏差、单调曲线、CPU/CUDA 同图迁移和半曲线补充。

## 一眼可读的结果

| 实验 | 样本 | 主要结论 |
|---|---|---|
| 固定尺度选参和开发验证 | 60 张选参、60 张独立图像验证 | 冻结 s=0.94。验证 AbsRel 0.114924 → 0.098335，39 胜、21 负，两组共享 13 个具体场景标签。 |
| 开发场景留出 | 排除上述两组采集场景后，每个场景一张，共 120 张 | AbsRel 0.109218 → 0.093819，72 胜、48 负。配对场景 95% 区间 [−0.023083, −0.007466]。 |
| **官方 CPU 测试** | **654 张官方测试图** | AbsRel **0.114609 → 0.101601**，RMSE **0.398949 → 0.395713 m**，δ1 **89.2103% → 89.6715%**。389 胜、265 负。 |
| 开发候选比较 | 240 张、218 个采集场景，五折。另留出 30 个未参与前两轮的场景各一图 | 仿射平均最好，逐图岭回归减少退步图，三组新候选均未通过冻结的晋级规则。 |
| **尺度 × 原版局部灰度** | **270 张开发图**，分别汇总 240 和 30 张 | 已校准时，局部灰度再降边界 AbsRel **0.001477、0.001437**。已细化时，尺度仍降低整图 AbsRel **0.015833、0.028081**。 |

全图指标使用 NYU filled GT、课程裁剪 [45:471, 41:601]、有限且严格处于 (0.001,10) m 的 GT，同图等权。预测在全部变换后才截断到 [0.001,10] m。除非明确写作队友结果，输入均为同源 UniDepthV2 ViT-S CPU FP32 原始米制预测，RGB-only、4 线程。δ1 表中的差值按百分点理解。

## 实验记录

### 固定尺度与两轮开发验证

- 从 Direction C 给出的 600 张选参和 195 张验证池分别抽取 60 张，种子 3202。正尺度网格为 0.85–1.15，步长 0.0025。最小化逐图等权 AbsRel，以离 1 更近者处理并列。选参 AbsRel 0.112951 → 0.097116。首次 60 张验证 RMSE 0.408183 → 0.393433 m，δ1 90.0781% → 91.8746%。15 张原始缓存的功能检查只核对 ID、布局和 s=1 评分。 [抽样与规则](../results/tables/part3_smith/nyu_dev_60x60_v1/plan.json) · [选参网格](../results/tables/part3_smith/nyu_dev_60x60_v1/tune_grid.csv) · [开发逐图表](../results/tables/part3_smith/nyu_dev_60x60_v1/validation_metrics.csv)
- 第二轮按具体 HDF5 场景标签及原始 RGB／深度采集目录归组，同一编号的字母后缀合并。种子 3203 从未进入前两组的场景抽取 120 张。RMSE 0.358189 → 0.343112 m，δ1 89.7741% → 92.5311%。#1311 的 AbsRel 0.06223 → 0.11680，展示统一调低可能放大原有偏差。 [排除清单](../results/tables/part3_smith/nyu_dev_sceneholdout_v1/excluded_scenes.json) · [抽样清单](../results/tables/part3_smith/nyu_dev_sceneholdout_v1/sample.csv) · [场景汇总](../results/tables/part3_smith/nyu_dev_sceneholdout_v1/summary.json)

### 官方 654 张 CPU 测试

s=1 保留为 Part 2 的原始 zero-shot 基线。s=0.94 是用 NYU 开发集拟合的 Part 3 校准。官方测试只评估两种固定条件，尺度从未按测试图重选。每组 156,018,240 个有效像素，原始臂逐图整图指标与旧 CPU CSV 完全一致。AbsRel 下降 11.35%，配对平均／中位变化 −0.013007／−0.019203。215 个采集场景的配对 bootstrap 使用种子 3205、10,000 次，均值变化 95% 区间 [−0.017589, −0.008436]。保守归组下一个书店采集系列横跨开发和测试，涉及 11 张测试图。官方图像 ID 仍互斥，保留全量测试。

各从改善和退步图按配对 AbsRel 变化排序取中间位置。#634 从 0.08006 降到 0.03232，#1092 从 0.08565 升到 0.12214。原先验收从原始深度与 filled GT 重算两种条件，最大差为 RMSE 的 6.89×10⁻¹⁵ m。 [冻结配置](../results/tables/part3_smith/nyu_test654_fixed094_v1/frozen_config.json) · [测试清单](../results/tables/part3_smith/nyu_test654_fixed094_v1/test_ids.csv) · [逐图结果](../results/tables/part3_smith/nyu_test654_fixed094_v1/per_image_metrics.csv) · [正式汇总](../results/tables/part3_smith/nyu_test654_fixed094_v1/summary.json) · [原始核验回执](../results/tables/part3_smith/nyu_test654_fixed094_v1/verification.json)

### 开发集候选优化

五折按采集场景分组，每折 48 张。单尺度网格 0.85–1.10，步长 0.005。仿射斜率 0.88–1.04、步长 0.02，偏置 −0.10–0.10 m、步长 0.05 m。岭回归用原始预测的对数中位数和相对分位跨度，训练折内标准化，向 0.94 收缩，输出限制在 [0.88,1.04]。CV 外部留出组为此前两轮未使用的 30 个采集场景，每场景一图。240 张复用开发缓存，30 张按冻结名单补跑。

| 方法 | 五折 AbsRel | RMSE（m） | δ1 | 相对原始预测的退步张数 |
|---|---:|---:|---:|---:|
| 原始 | 0.111578 | 0.387826 | 89.9144% | 0 |
| 固定 0.94 | 0.095772 | 0.371667 | 92.0735% | 92 |
| 重拟合单尺度 | 0.096081 | 0.372447 | 91.9748% | 91 |
| 仿射 | 0.095239 | 0.370711 | 92.2908% | 91 |
| 逐图岭回归 | 0.096026 | 0.370798 | 92.0249% | 88 |

仿射仅三折改善，相对 0.94 的平均变化 −0.000534，场景区间跨零。退步幅度第 95 百分位从 0.05325 增至 0.05931，#507 相对 0.94 退步 +0.02416。岭回归少退步四张，平均 AbsRel 高于固定值，#885 退步 +0.02340。最终没有新候选入选。30 个场景只对照 s=1 和 s=0.94，后者的 AbsRel 0.121296 → 0.093260，20 胜、10 负。#1405 退步 +0.03223。这是探索性开发验证。 [冻结规则与分折](../results/tables/part3_smith/nyu_dev_optimization_v1/frozen_config.json) · [图像清单](../results/tables/part3_smith/nyu_dev_optimization_v1/split.csv) · [对照表](../results/tables/part3_smith/nyu_dev_optimization_v1/candidate_comparison.csv) · [晋级记录](../results/tables/part3_smith/nyu_dev_optimization_v1/frozen_final_model.json)

### 270 张开发图的四组对照

A 原始，B 乘 0.94，C 应用**原版冻结局部灰度**，D 先乘 0.94 再应用同一局部细化。半径 4、epsilon 0.0001、alpha 0.5。两条局部分支各自根据输入生成候选带，共用 GT 边界与带外评价。这组不涉及新版学习式筛选，也没有官方测试指标。A/B 的整图指标和有效像素逐图复现前轮。

| 比较 | 240 张开发图 | 30 张场景留出开发图 |
|---|---:|---:|
| D−B 边界 AbsRel | −0.001477，186 胜、54 负 | −0.001437，22 胜、8 负 |
| D−C 整图 AbsRel | −0.015833，148 胜、92 负 | −0.028081，20 胜、10 负 |
| 边界评分交互 (D−B)−(C−A) | −0.000321 | −0.000537 |

组合保留了尺度的整图收益，边界收益约 1%。两种处理顺序的候选权重相同，完整图的最大深度差约 6.04×10⁻⁶ m。小幅非加性体现在指标上。#205 的边界 AbsRel 0.117199 → 0.115836（B→D），#259 为 0.170576 → 0.171267，后者的整图仍保有尺度收益。30 张是尺度实验留出，但有 28 张曾用于队友 Direction C 选参、2 张用于其开发验证。 [冻结配置](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/frozen_config.json) · [逐组五项指标](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/by_cohort.csv) · [配对统计](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/paired.csv) · [重叠记录](../results/tables/part3_smith/nyu_dev_scale_direction_c_v1/direction_c_overlap.json)

## 对队友 Direction C 的复查

| 队友实验 | 本地从已发布 CSV 独立复算 | 方法解释与局限的来源 |
|---|---|---|
| 原版局部灰度 | 654 张配对。GT 边界 AbsRel 0.170171 → 0.168876，501 胜、152 负、1 平。 | 队友的候选带仅来自预测，GT 定义评分带。报告区分边界位置和过渡宽度。 [实验说明](../src/improvement/README.md) · [结果](../results/tables/direction_c/test_comparison.csv) |
| 学习式筛选 | 无 confidence 组相对等量均匀组 0.169296 → 0.166498，508 胜、145 负、1 平。 | 队友用开发集训练等预算更新的筛选模型。报告记录单图 CPU 后处理约 227 ms，同轮完整灰度约 70 ms。 [说明和成本](../results/tables/direction_c_learned_gate/README.md) · [结果](../results/tables/direction_c_learned_gate/test_comparison.csv) |
| 窄结构补全 | 在 2,590 个原预测只有一侧边的目标剖面上，灰度／单侧外推／双侧 RGB 分别恢复 56／103／102。 | 按队友诊断，双侧 RGB 的增益集中于少数图，同时增加平坦纹理跳变，整图误差近乎持平。 [说明和案例](../results/tables/direction_c_narrow_completion/README.md) · [结果](../results/tables/direction_c_narrow_completion/test_comparison.csv) |

上述复查针对发布的逐图 CSV、配置和报告。要从原始预测复现队友实验，需要他们的 CUDA 原始及细化预测、开发缓存，以及对应分支的额外 confidence 缓存或已训练模型。队友记录的逐预测核验由队友完成。这里的 CPU 结果和队友的 CUDA 结果各自在同一输入的配对对照中解释。 [队友综合报告](../report/direction_c/part3_all_experiments_report.md) · [本次 CSV 复算记录](../results/tables/part3_smith/snapshot_verification.json)

## 复现入口

以下命令从仓库根目录运行。只校验发布的表格、参数与图像配对时，需要 Python 3.10 和 NumPy 2.2.6。这个入口复算两轮开发、正式测试、候选规则、四组对照和三套队友表的主要统计。

~~~powershell
python -B -m scripts.verify_part3_smith_snapshot
~~~

原始重评分还需要 SciPy 1.15.3、h5py 3.14.0、OpenCV 5.0.0、PyYAML 6.0.3。生成 CPU 预测用同一版本的 Python 3.10.22、PyTorch 2.6.0+cpu 和 torchvision 0.21.0+cpu。可用下列路径或等字节副本。发布包里的清单为审查仓库根目录相对路径，具体缓存仍位于 Git 忽略的目录。

| 外部资产 | 位置或标识 |
|---|---|
| 本地 CPU 基线结账 | 队友可另备旧克隆，基线提交 de49b614253276a092c5df9c45eaba5a86f1f2d8，以下称 old。 |
| NYU HDF5 与划分 | old 下的 data/nyu/nyu_depth_v2_labeled.mat、data/nyu/splits.mat。 |
| 正式测试输入 | old 下 outputs/nyu/unidepth_v2_vits14_test654 的 predictions/、per_image.csv、run.json、acceptance.json。预测名为四位零基全局索引 nyu_NNNN.npy。 |
| 开发输入 | old 下 outputs/nyu/unidepth_v2_vits14_dev15 的 predictions/、per_image.csv、run.json。两轮新增开发预测可按已验收的哈希清单复制到审查仓库对应 outputs/smith_scale_calibration/ 子目录。 |
| 需要生成预测时才加载 | old 下 external/UniDepth 提交 8d8cfe4c7ee15297099983607febf0d4f32eb3d6，checkpoints/nyu/unidepth-v2-vits14 的 config.json 和 model.safetensors。权重 revision 为 038c238f06c87b6c2f5b3749fd51fbf442b1f218。 |

### 开发尺度、场景留出与优化

使用专供复现的审查克隆执行。前两轮输出使用历史目录名，留出入口会读取这些目录。命令要求新的输出目录。已有同字节缓存时，可从评分和核验入口开始。

~~~powershell
$old = Resolve-Path ../CV-monocular-depth-project-3
$base = 'outputs/smith_scale_calibration'
$pilot = "$base/nyu_dev_60x60_v1"
python -B -m src.improvement.run_smith_scale_calibration plan --old-clone $old --output $pilot
python -B -m src.improvement.run_smith_scale_calibration run --old-clone $old --output $pilot
python -B -m src.improvement.run_smith_scene_holdout plan --old-clone $old
python -B -m src.improvement.run_smith_scene_holdout run --old-clone $old
$opt = "$base/nyu_dev_optimization_v1"
python -B -m scripts.prepare_smith_optimization plan --old-clone $old --output $opt
python -B -m scripts.prepare_smith_optimization cache --old-clone $old --output $opt
python -B -m scripts.run_smith_optimization cv --old-clone $old --output $opt
python -B -m scripts.run_smith_optimization final --old-clone $old --output $opt
python -B -m scripts.verify_smith_optimization --old-clone $old --run $opt
~~~

### 从已有 CPU 缓存重评分

直接使用发表的冻结配置，只写新的输出目录。正式测试不需要模型推理。组合入口从仓库根目录解析开发清单中的预测路径。

~~~powershell
$old = Resolve-Path ../CV-monocular-depth-project-3
$evidence = 'results/tables/part3_smith'
$formal = "$evidence/nyu_test654_fixed094_v1"
$testReplay = 'outputs/smith_scale_calibration/snapshot_test_replay'
python -B -m scripts.run_smith_fixed_nyu score --old-clone $old --prepared $formal --output $testReplay
python -B -m scripts.verify_smith_fixed_nyu --old-clone $old --prepared $formal --run $testReplay
$optEvidence = "$evidence/nyu_dev_optimization_v1"
$pairReplay = 'outputs/smith_scale_calibration/snapshot_pair_replay'
python -B -m scripts.run_smith_scale_direction_c --old-clone $old --previous $optEvidence --output $pairReplay
python -B -m scripts.verify_smith_scale_direction_c --old-clone $old --previous $optEvidence --run $pairReplay
~~~

[实际执行的尺度入口](../src/improvement/run_smith_scale_calibration.py) · [场景留出入口](../src/improvement/run_smith_scene_holdout.py) · [正式评分与原始核验](../scripts/run_smith_fixed_nyu.py) · [正式独立核验脚本](../scripts/verify_smith_fixed_nyu.py) · [四组适配入口](../scripts/run_smith_scale_direction_c.py) · [公开证据导出脚本](../scripts/export_part3_smith_snapshot.py)

结果目录中的 verification.json 保存各次原实验的核验。后来生成的 snapshot_verification.json 只代表本次对已发布数据表的复算。公开复制的四个文件仅改写本机路径及所引用的文件哈希，变更前后指纹留在 [发布溯源](../results/tables/part3_smith/publication_provenance.json)。原实验脚本按实际执行字节保留。
