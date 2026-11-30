# CrossroadNLOS

**面向遮挡路口的单光子非视域感知仿真与二维定位实验**

基于 Project Chrono 搭建包含车辆、中继墙、遮挡墙与隐藏自行车的路口场景，通过 Mitsuba 3 / mitransient 生成瞬态光子直方图，并使用 DENALI 的 1D CNN 定位基线研究仿真场景中的域迁移问题。

输入为 `3 × 3 × 128` 直方图，输出为隐藏目标的平面坐标 `(x, y)`。当前工作涵盖场景搭建、渲染、数据生成及离线定位评估；导航闭环与真实设备验证仍待完成。

> 当前发布范围：场景与导出源码、渲染与数据生成脚本、定位训练入口及保存的实验记录。大型数据与模型权重不随仓库分发。个人分工尚未逐项标注，以下统一表述为项目工作。

![已保存仿真定位结果](docs/assets/localization-mae.svg)

## 项目工作

- **构建路口场景与数据接口**：通过 Chrono 场景导出静态几何和逐帧位姿，供独立瞬态渲染流程使用。
- **建立直方图生成链路**：围绕中继墙采样位置、光程窗口、回射材质、遮挡条件和光子采样构建可配置实验。
- **组织仿真定位数据**：按目标姿态、反射配置、尺寸、光照后处理、空间位置和噪声重复生成 DENALI 风格数据。
- **比较三种模型设置**：直接迁移预训练模型、预训练初始化后微调、随机初始化训练；按空间位置分组划分数据。

模型使用 DENALI `MediumConv1DNetReg`，不将该网络结构作为本项目原创方法。

## 方法流程

```mermaid
flowchart LR
    A[Chrono 路口场景] --> B[几何与位姿 JSON]
    B --> C[Mitsuba 3 与 mitransient]
    C --> D[干净瞬态直方图]
    D --> E[光照后处理与 Poisson 采样]
    E --> F[3×3×128 输入]
    F --> G[DENALI 1D CNN 基线]
    G --> H[隐藏目标 x y 坐标]
```

TAL 噪声实验另有独立脚本。下表对应 `my-data` 的 Poisson 数据生成流程，不应表述为所有实验都使用了完整 TAL 传感器噪声模型。

## 数据与评估设置

`my-data` 数据设计包含：

| 因素 | 设置 |
| --- | --- |
| 姿态 | 15 个绕 Z 轴的角度，间隔 24° |
| 反射配置 | 整体自行车回射；仅上半身部件回射 |
| 尺寸 | 1.0 / 1.15 倍 |
| 光照条件 | `Poisson(clean)` / `Poisson(clean × 1.05 + 8)`，为后处理近似 |
| 位置 | 100 个位置，10 × 10 网格设计 |
| 重复 | 每个条件 3 次 Poisson 采样 |
| 样本 | 36,000 条展开样本；单条形状为 `(3,3,128)` |

这里的 30 种组合来自 **15 个姿态 × 2 个反射配置**，不代表 30 种不同物体语义类别。原始 `.npy` 文件将 3 次重复存为 `(3,3,3,128)`，加载时展开。

采用位置分组的 70% / 15% / 15% 划分，随机种子为 42：训练 70 个位置、25,200 条样本；验证和测试分别为 15 个位置、5,400 条样本。同一位置的不同条件及重复采样归入同一个集合。该设置测试同一场景中留出位置的泛化，不代表跨场景或实测泛化。

## 已保存的定位结果

以下数值来自现有结果 JSON，本轮未重新训练或推理。三组均使用同一自建数据和位置划分。

| 设置 | Test MAE（m） | Test RMSE（m） | X MAE（m） | Y MAE（m） |
| --- | ---: | ---: | ---: | ---: |
| DENALI 预训练模型直接迁移 | 6.2822 | 8.5914 | 0.4351 | 12.1292 |
| DENALI 预训练初始化后微调 | 0.2452 | 0.3190 | 0.2973 | 0.1931 |
| 随机初始化，从头训练 | 0.2425 | 0.3184 | 0.3042 | 0.1807 |

**指标口径**：MAE 对所有样本和两个坐标分量的绝对误差取平均，即 `(X MAE + Y MAE) / 2`；RMSE 为坐标分量 MSE 的平方根。二者均不是二维欧氏距离误差的均值。

训练设置为 Adam、学习率 `1e-3`、batch size 64、最多 60 epoch，未启用 log transform 或 normalize。依据验证 MAE 保存最佳模型；微调与从头训练记录的最佳 epoch 分别为 44、53。

直接迁移在 Y 轴上误差明显，支持进一步分析坐标范围、场景几何和计数分布差异。微调与从头训练的 MAE 接近；目前只有单种子记录，不据此宣称某种初始化策略显著更优。

结果文件：

- `render_new/data/denali0917/pretrained_zero_shot_metrics.json`
- `render_new/data/denali0917/metrics.json`
- `render_new/data/denali0917_v2/metrics.json`
- 指标实现：`denali-main/benchmark/main_table/metrics.py`

## 代码导航

| 模块 | 仓库路径 |
| --- | --- |
| 路口场景与导出 | `chrono-main/src/demos/vehicle/crossroads/` |
| 场景导出接口 | 上述目录中的 `crossroads_export.cpp` / `.h` |
| 瞬态渲染与参数处理 | `render_new/render_nlos_three_pixels.py`、`render_nlos_ht_aggregate.py` |
| 回射材质 | `render_new/retroreflective_bsdf.py` |
| 光程和峰值分析 | `render_new/nlos_geometry_expect.py`、`nlos_peak_gate.py` |
| 数据生成 | `my-data/generate_dataset.py` |
| 定位训练 | `render_new/finetune_my_data_denali0917.py` |
| 直接迁移评估 | `render_new/eval_pretrained_on_mydata.py` |
| 复现与依赖说明 | [docs/reproduction.md](docs/reproduction.md) |

## 快速查看

无需安装训练依赖，可运行 `python scripts/report_results.py` 核对已保存的指标与位置划分。

## 复现入口

仓库保留原实验目录名称及相对导入关系，只包含需要的 Chrono 场景代码和 DENALI benchmark 源码子集。完整环境尚未在全新安装中验证。需要 Chrono、Mitsuba / mitransient、PyTorch，以及脚本所引用的 DENALI benchmark 模块；渲染代码使用 `cuda_ad_rgb`。

准备好数据后，可按以下入口复现训练设置。请为输出指定新目录，避免覆盖已有实验记录。

```powershell
# 在工作区根目录执行；以下命令依据参数定义整理，本轮未运行
python render_new/finetune_my_data_denali0917.py --from-scratch --epochs 60 --batch-size 64 --lr 0.001 --seed 42 --out-dir outputs/scratch_review

python render_new/finetune_my_data_denali0917.py --epochs 60 --batch-size 64 --lr 0.001 --seed 42 --out-dir outputs/finetune_review
```

直接迁移脚本支持 `--init-ckpt`、`--data-dir`、`--positions` 和 `--out`；默认输出到 `outputs/zero_shot/metrics.json`。训练默认输出到 `outputs/finetune`，避免覆盖已保存的实验记录。数据生成脚本会调用渲染链路，不建议将完整数据重建作为首次快速体验入口。

## 局限与下一步

- 结果来自自建仿真数据，尚不能代表真实 SPAD 设备表现。
- 回射配置、光照增益与背景计数采用理想化设定；Poisson 重复不等于独立实测采集。
- 当前位置划分无法证明对新路口、墙面材质、传感器位置或目标类别的泛化。
- 光程验证需统一首尾反弹计入方式、时间窗起点和 bin 宽度；部分历史诊断图存在口径不一致，不能统一声称峰值已验证吻合。
- 反投影示例与 CNN 定位实验采用不同采样配置，分别报告。
- 后续应补充多随机种子评估、独立测试场景、实测数据及导航闭环验证。

## 来源与致谢

本项目使用 Project Chrono 场景框架、Mitsuba 3 / mitransient 渲染工具，以及 DENALI 的定位模型和评估模块。本次未包含 `paper_nature2026` 论文复现代码与 TAL 工具链。详见 [第三方说明](THIRD_PARTY_NOTICES.md)。保留第三方版权声明，不将上游框架或论文算法归为个人原创。
