# Direction C · 窄结构缺失边界补全

使用缓存的 UniDepthV2 ViT-S 米制深度检测可靠细杆剖面。沿灰度图追踪两侧轮廓，用起点的前景/背景深度比和候选位置的背景深度估算待补区域。只对存在一侧预测深度边界的短段提出更新。单侧对照共用候选短段和米制深度估计，用保留下来的轮廓加起点宽度推断另一侧。双侧组用第二条图像轮廓决定另一侧位置。

## 评价

沿用 NYU Depth V2 课程裁剪与原有窄结构定义。遍历行和列，参考窄条宽度为 3–10 px。以原始预测恰好匹配一侧的**前景**细杆剖面为固定分母，检查输出能否在真值两侧各 ±2 px 内匹配到顺序正确、符号相反的深度跳变。所有原始单边剖面和已有双边剖面的数量分别记录。细杆内部 MAE 使用同一参考剖面的内部像素，包含方法未更新的位置。

平坦纹理跳变沿用跨尺度实验的固定评价像素对。真值局部变化小且图像梯度较强，同时排除原始预测已经有跳变的像素对。`changed_pixels_vs_local` 是补全组在有效裁剪区域中相对于局部灰度的实际额外修改量。两种补全方法的耗时都包含共同的候选生成和局部灰度步骤，为 CPU 后处理时间，排除缓存读取、评分和模型推理。

## 结果

600 张开发选参图上，四个配置都找回更多轮廓，也都比局部灰度增加了平坦纹理区的跳变。按恢复数选中 **12 px、α=1.0**，用其完成验证与诊断性测试。在 195 张开发验证图的 621 个目标剖面上，局部灰度、单侧外推和双侧 RGB 分别恢复 **15、33 和 28 个**。详见 [选参表](development_grid.csv) 和 [验证结果](validation_comparison.csv)。

在 654 张测试图的 44,313 个参考剖面中，原始预测有 **4,883 个**恰好匹配一侧，其中 **2,590 个**属于近前景窄条。这 2,590 个剖面是下表的恢复率分母。

| 方法 | 缺边恢复数 | 恢复率 | 细杆内部 MAE（m） | 平坦纹理新增跳变 | 全图 AbsRel | CPU 后处理（ms/图） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 UniDepthV2 | 0 | 0.00% | 0.46958 | 0 | 0.11454564 | — |
| 局部灰度引导 | 56 | 2.16% | 0.48935 | 12,875 | 0.11445827 | 21.22 |
| 单侧外推 | 103 | 3.98% | 0.48869 | 13,214 | 0.11445844 | 49.62 |
| 双侧 RGB 补全 | 102 | 3.94% | 0.48863 | 13,160 | 0.11445836 | 49.56 |

双侧 RGB 相对于局部灰度多恢复 46 个剖面，收益出现在 19 张图中，另引入 285 对平坦纹理跳变。相对于单侧，双侧少恢复 1 个剖面，也少引入 54 对纹理跳变。两组在 651 张图上的恢复数相同。原始预测的细杆内部 MAE 仍最低，说明按位置和符号检出轮廓所衡量的是几何恢复，米制误差需要独立评价。保留局部灰度作为报告主方法，将本实验作为细节恢复和纹理泄漏的补充分析。 [测试汇总](test_comparison.csv) · [逐图结果](test_metrics.csv)

- [开发图 #915 椅背](../../figures/direction_c_narrow_completion/nyu_0915_development.png) 展示恢复的水平剖面。
- [开发图 #830 瓷砖](../../figures/direction_c_narrow_completion/nyu_0830_development.png) 展示原有方法保留的纹理区域，补全组在此裁剪内改动 0 像素。
- [测试图 #842 恢复示例](../../figures/direction_c_narrow_completion/nyu_0842_best_test_gain.png) 在 41 个目标剖面中，两种补全各恢复了 8 个，局部灰度恢复 0 个。
- [测试图 #713 纹理反例](../../figures/direction_c_narrow_completion/nyu_0713_test_texture_failure.png) 中，双侧 RGB 新增了 31 对纹理跳变。

## 复现

使用 Part 2 官方测试集预测缓存和 Direction C 的 795 张开发集缓存及冻结的局部灰度输出。在仓库根目录的 `cv_project` 环境中运行。

```powershell
python -m src.improvement.run_direction_c_narrow_completion pilot
python -m src.improvement.run_direction_c_narrow_completion development
python -m src.improvement.run_direction_c_narrow_completion test
python -m src.improvement.render_direction_c_narrow_completion
```

运行输出位于 `outputs/improvement/direction_c_narrow_completion_v1`。试跑包含合成正例、无锚点条纹反例和行列互换检查。600 张开发图用于比较四个配置，195 张验证图用于检查选中配置，冻结后评估 654 张测试图。配置见 [direction_c_narrow_completion.yaml](../../../configs/direction_c_narrow_completion.yaml)。
