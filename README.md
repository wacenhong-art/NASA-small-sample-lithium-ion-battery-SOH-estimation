# NASA 小样本电池 SOH 估计 / NASA Small-Sample Battery SOH Estimation

基于 NASA 电池老化数据的 MATLAB 小样本 SOH 研究实现，结合充电健康特征、SCF-GAN 数据增强、STL、TimesNet/iTransformer 分量预测与注意力融合。附论文、作者邮件和六类第三方参考算法。

A MATLAB small-sample SOH research implementation on NASA battery-aging data, combining charging health features, SCF-GAN augmentation, STL, TimesNet/iTransformer component forecasts and attention-based fusion. The archive includes a paper, author correspondence and six families of third-party reference algorithms.

## 功能概览 / Features

- 统一 `main.m` 提取 HF1–HF3，训练增强与分量模型，并输出融合预测和指标。 / A unified `main.m` extracts HF1–HF3, trains augmentation/component models and exports fused predictions and metrics.
- 保存模型、合成轨迹、真实数据用途表、分量预测、权重及回归结果。 / Saves models, synthetic trajectories, real-data usage tables, component forecasts, weights and regression outputs.
- 提供 SVR、GPR、RF、CNN、LSTM、Transformer 参考代码，保留来源与许可。 / Includes SVR, GPR, RF, CNN, LSTM and Transformer reference code with provenance and license records.

## 内容依据 / Source of This Overview

依据 `参考/` 的论文与作者邮件、`01/A····codes/main.m` 和已跟踪结果。算法资料是参考实现，不等于已统一适配并比较的论文基线。

Based on the paper and author correspondence under `参考/`, the current MATLAB entry point and tracked results. Reference implementations are not automatically task-adapted or uniformly evaluated paper baselines.

## 快速开始 / Quick Start

```matlab
run('01/A····codes/main.m');
```

训练需要 Deep Learning Toolbox，数据从项目相对路径定位。只重算已有最终预测指标时，先设置 `SOHEvaluationOnly=true`；此模式仍会改写结果文件。局部函数 `train_SCFGAN` 不可从命令行独立调用。

Training requires Deep Learning Toolbox and locates data relative to the project. To recompute metrics from cached predictions, set `SOHEvaluationOnly=true` first; this mode still rewrites result files. The local function `train_SCFGAN` is not a standalone command-line function.

## 结果与适用范围 / Results and Scope

已跟踪 `SCFGAN_soh_*` 属于增强训练集拟合评价，不能作为独立测试精度或论文性能复现。HF 全寿命缩放是描述性预处理；正式训练的缩放边界另由训练代码处理。RMSE/MAE 比值与乘 100 后的百分点要区分，常规 MAPE 与公式 30 的口径分别保存。

Tracked `SCFGAN_soh_*` outputs evaluate fits on augmented training data; they are not independent test accuracy or a reproduction of paper performance. Full-life HF scaling is descriptive, while training code handles its own fitting boundary. Distinguish ratio RMSE/MAE from percentage points and conventional MAPE from equation-30 MAPE.

## 文件树与用途 / File Tree and Purpose

自有源码和说明逐项列出；重复输出、数据与第三方源码按同类目录合并，并标出文件数量。历史输出不会因为出现在树中就成为当前有效结果。

Project source and documentation are listed individually. Repeated outputs, datasets and upstream source trees are grouped with file counts. Listing historical outputs does not establish their current validity.

```text
./
├── .gitignore  # Git 忽略规则 / Git ignore rules
├── 01/  # 目录 / Directory
│   ├── A····codes/  # 目录 / Directory
│   │   └── main.m  # 健康特征到融合回归统一流程 / Unified health-feature-to-fusion regression pipeline
│   └── B···results/  # 同类文件合并说明，共 20 个 / Grouped files: 20 (.csv, .mat)
├── README.md  # 项目首页 / Project homepage
├── 参考/  # 目录 / Directory
│   ├── Data-augmented SOH estimation for lithium-ion batteries under.pdf  # 参考文档：Data-augmented SOH estimation for lithium-ion batteries under / Reference document: Data-augmented SOH estimation for lithium-ion batteries under
│   ├── 作者邮件.txt  # 文本记录：作者邮件 / Text record: 作者邮件
│   └── 小样本锂离子电池SOH估计_中文翻译.pdf  # 参考文档：小样本锂离子电池SOH估计_中文翻译 / Reference document: 小样本锂离子电池SOH估计_中文翻译
├── 参考算法源代码/  # 目录 / Directory
│   ├── CNN/  # 同类文件合并说明，共 14 个 / Grouped files: 14 (.json, .m, .md)
│   ├── GPR/  # 同类文件合并说明，共 276 个 / Grouped files: 276 (.c, .cpp, .css, .f, .gif, .h, .html, .json, .m, .md, .mexa64, .mexglx, .mexmac, .mexmaci, .mexmaci64, .mexw32, .mexw64, .pdf, .png, .txt)
│   ├── LSTM/  # 同类文件合并说明，共 154 个 / Grouped files: 154 (.c, .dll, .h, .json, .m, .md, .mexa64, .mexglx, .mexmac, .mexmaci, .mexmaci64, .mexw32, .mexw64, .sh, .txt)
│   ├── README.md  # 项目首页 / Project homepage
│   ├── RF/  # 同类文件合并说明，共 8 个 / Grouped files: 8 (.json, .m, .md)
│   ├── SVR/  # 同类文件合并说明，共 232 个 / Grouped files: 232 (.c, .cpp, .def, .dll, .exe, .h, .html, .in, .jar, .java, .json, .m, .m4, .mat, .md, .mexw64, .py, .txt, .win, .yml)
│   └── Transformer/  # 同类文件合并说明，共 47 个 / Grouped files: 47 (.json, .m, .md)
└── 数据/  # 目录 / Directory
    ├── 5. Battery Data Set/  # 同类文件合并说明，共 33 个 / Grouped files: 33 (.mat, .txt)
    ├── B00018_feature.csv  # 表格数据或指标：B00018_feature / Tabular data or metrics: B00018_feature
    ├── B0005_feature.csv  # 表格数据或指标：B0005_feature / Tabular data or metrics: B0005_feature
    ├── B0006_feature.csv  # 表格数据或指标：B0006_feature / Tabular data or metrics: B0006_feature
    ├── B0007_feature.csv  # 表格数据或指标：B0007_feature / Tabular data or metrics: B0007_feature
    ├── B18Capacity.mat  # MATLAB 数据或结果 / MATLAB data or results
    ├── B5Capacity.mat  # MATLAB 数据或结果 / MATLAB data or results
    ├── B6Capacity.mat  # MATLAB 数据或结果 / MATLAB data or results
    ├── B7Capacity.mat  # MATLAB 数据或结果 / MATLAB data or results
    └── 提取特征/  # 同类文件合并说明，共 5 个 / Grouped files: 5 (.csv, .mat)
```

| 合并目录 / Group | 用途 / Purpose |
| --- | --- |
| `01/B···results/` (20) | 历史结果、配置、预测与图形；按相应运行清单解释，指标不跨协议混用。 / Archived results, configurations, predictions and figures; interpret with their run manifests and keep protocols distinct. |
| `参考算法源代码/CNN/` (14) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `参考算法源代码/GPR/` (276) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `参考算法源代码/LSTM/` (154) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `参考算法源代码/RF/` (8) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `参考算法源代码/SVR/` (232) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `参考算法源代码/Transformer/` (47) | 第三方参考算法，入口、来源及许可见该目录原说明。 / Upstream reference algorithms; see their original entry points, provenance and licenses. |
| `数据/5. Battery Data Set/` (33) | 原始或预处理电池数据；具体电池和字段以原说明为准。 / Raw or processed battery data; consult original documentation for cells and fields. |
| `数据/提取特征/` (5) | 原始或预处理电池数据；具体电池和字段以原说明为准。 / Raw or processed battery data; consult original documentation for cells and fields. |

## 文档参考 / Documentation Reference

信息组织参考 [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) 的用途、运行入口和文档导航方式；功能、参数与结果以本仓库为准。

Documentation organization draws on [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) for purpose, entry points and navigation. Features, parameters and results are specific to this repository.

## 本次更新 / This Update

2026-11-30 10:29:18 UTC+08:00：仅更新 `README.md`，增加双语概述、当前文件树与用途、运行说明及结果边界。已核对跟踪文件和文档格式；未重新训练、编译、烧录或开展实物实验。

2026-11-30 10:29:18 UTC+08:00: Updated only `README.md` with a bilingual overview, current file guide, usage and result boundaries. Tracked-file coverage and document formatting were checked; no training, compilation, flashing or hardware experiment was rerun.

## 原始说明与历史记录 / Original Documentation and History

以下完整保留原说明，包含历史参数、结果和更新记录。遇到旧路径或旧状态时，以本页当前概述、实际代码和项目治理文档为准。

The original documentation is preserved below, including historical parameters, results and updates. For obsolete paths or states, consult the current overview, actual code and project governance documents.

<details>
<summary>展开原始说明（保留原文） / Expand original documentation (verbatim)</summary>

# NASA小样本锂离子电池SOH估计

## 仓库介绍

基于NASA锂离子电池老化数据，参考小样本SOH估计论文及中文译文，整理HF1–HF3健康特征提取、预处理结果和六类算法参考源码，为研究GAN数据增强与STL、TimesNet、iTransformer融合建模提供基础。当前尚未完成论文完整模型复现。

## 论文方法与当前进度

论文采用改进GAN扩充小样本退化特征，以STL分离趋势、季节和残差分量，分别使用TimesNet建模趋势与季节分量、iTransformer建模残差，再融合估计SOH。

本仓库目前提供数据、健康特征提取、SCF-GAN增强训练入口及参考实现。六类算法来自各自论文或工具箱，并非该论文发布的六个基线；尚未完成统一的SOH任务适配和完整融合模型训练。论文报告的性能不代表本仓库实测结果。

## 文件说明

同系列数据按通配符合并说明；第三方源码的入口、依赖和来源详见各自目录中的说明与原始README。

| 文件或目录 | 简单介绍 |
|---|---|
| `01/A····codes/main.m` | MATLAB统一入口，包含HF提取、SCF-GAN增强、分量预测、动态融合和SOH性能评价；全部辅助函数位于此文件内。 |
| `01/B···results/SCFGAN_*` | GAN模型、训练历史、五组合成数据、增强训练集、纯真实验证/测试集和真实循环用途表。 |
| `01/B···results/HF_results.csv` | 逐充电记录的特征表，包含原始秒数、归一化值、有效性与条件变量。 |
| `01/B···results/HF_results.mat` | MATLAB格式结果，保存特征表、特征矩阵、条件矩阵、有效行与预处理说明。 |
| `01/B···results/HF_scalers.csv` | 每块电池各特征的最小值、最大值、范围及拟合样本数。 |
| `数据/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/` | B0005、B0006、B0007、B0018原始MAT数据及原始README；当前提取脚本读取这里。 |
| `数据/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/` | B0025–B0028另一批原始老化记录及说明。 |
| `数据/5. Battery Data Set/3. BatteryAgingARC_25-44/` | B0025–B0044范围内已有电池数据及分组说明，具体编号以实际文件为准。 |
| `数据/B5Capacity.mat`、`B6Capacity.mat`、`B7Capacity.mat`、`B18Capacity.mat` | 四块电池的容量序列。 |
| `数据/B0005_feature.csv`、`B0006_feature.csv`、`B0007_feature.csv`、`B00018_feature.csv` | 原有无表头数值矩阵，保留原文件名；不要直接当作当前HF1–HF3输出。 |
| `数据/提取特征/B0005_features.csv`、`B0006_features.csv`、`B0007_features.csv`、`B0018_features.csv` | 已有逐循环特征表，包含充放电记录索引、健康特征、容量、SOH、有效标记、划分与状态。 |
| `数据/提取特征/NASA_paper_features.mat` | 已有论文相关特征数据的MATLAB文件。 |
| `参考/Data-augmented SOH estimation for lithium-ion batteries under.pdf` | 英文参考论文。 |
| `参考/小样本锂离子电池SOH估计_中文翻译.pdf` | 论文中文翻译资料。 |
| `参考/作者邮件.txt` | 作者联系相关文本资料。 |
| `参考算法源代码/README.md` | 六类参考算法的论文、入口、来源、依赖与适用范围总览。 |
| `参考算法源代码/SVR/` | MVPA-Light与LIBSVM源码及依赖，供支持向量回归参考。 |
| `参考算法源代码/GPR/` | GPML高斯过程工具箱，主要入口为`gp.m`，附回归示例。 |
| `参考算法源代码/RF/` | 随机森林参考脚本，主要入口为`ScriptForCreatingMLModels.m`，另含缩放和分析绘图脚本。 |
| `参考算法源代码/CNN/` | 电池SOH卷积网络参考实现，含`soh_DCNN.m`、初始化、数据提取、相关性分析及回归对照脚本。 |
| `参考算法源代码/LSTM/` | LSTM参考实现，含`aStart.m`、`Main.m`、批训练、网络初始化、测试及优化依赖。 |
| `参考算法源代码/Transformer/` | TAEA项目的Transformer自编码器模块，含训练示例、注意力与编码器等实现；尚不是SOH回归模型。 |
| 各算法目录的`来源说明.md`、`论文与源码说明.md` | 对应源码的论文出处、任务差异及使用说明。 |
| 各算法目录的`download_manifest.json`、`来源清单.json`、`Zenodo_原始元数据.json` | 下载清单、文件来源或原始元数据。 |
| 第三方目录内其余源码、README、LICENSE、Copyright | 原项目的模型、工具、示例、测试、编译文件与许可说明，保留原始结构。 |

## 使用

在MATLAB中运行`01/A····codes/main.m`，结果写入`01/B···results/`。脚本通过自身位置定位数据目录；训练依赖Deep Learning Toolbox。`train_SCFGAN`为main内部局部函数，不能在命令行独立调用。

脚本按论文公式采用HF1 = tVmax − t0、HF2 = tImin − tVmax、HF3 = t4.0 − t3.8，单位为秒；对论文正文与公式中HF1/HF2命名不一致的问题，代码注释已有说明。缺失阈值保留NaN，不强行配对充放电记录。

HF_results中的每块电池全寿命缩放仅适合描述性预处理。新增SCF-GAN训练重新仅以B0005/B0006源训练集拟合四维HF/SOH缩放参数。B0007/B0018前20%真实数据与五组合成数据合并，20%–60%真实循环不用于训练，60%–80%验证、80%–100%测试。配置及实现约定见main内注释；当前不代表论文多电压窗口和完整预测模型复现。

## 来源与许可

论文、数据和第三方代码的权利归各自权利人，使用时请遵守对应来源及许可证要求。本仓库未为第三方材料授予额外许可。

## 动态融合与最终 SOH 输出

当前入口为 `01/A····codes/main.m`，各辅助函数均在该文件内。公式(27)输出 `wT/wS/wR`，公式(28)先计算三个预测分量的动态加权和，再通过全连接、ReLU、线性回归输出 SOH（容量比值）。权重头和回归头使用 SOH 均方误差联合训练，上游时间上下文固定；尚非全模型端到端复现。

结果保存在 `SCFGAN_results.mat` 的 `result.SOHPrediction`，以及 `SCFGAN_soh_predictions.csv` 和 `SCFGAN_fusion_training_history.csv`。已有时间上下文时，可在 main 内将训练调用改为 `train_SCFGAN(FusionOnly=true)` 以复用上游结果。`FusionEpochs` 控制训练轮数，`RegressionHidden` 控制回归隐藏层宽度。当前输出为增强训练数据上的拟合预测，不能视作独立验证或测试精度。


## SOH 预测性能评价（公式30）

`main.m` 在最终 SOH 回归后自动计算 RMSE、MAE、常规 MAPE（%）、R²，并输出 `SCFGAN_soh_metrics.csv`；MAT 文件内保存到 `result.SOHPrediction.Evaluation`。统计包括总体、各电池，以及真实/合成样本分组。RMSE、MAE 原值为 SOH 比值，`RMSE_pp`、`MAE_pp` 为乘100后的百分点值。

论文公式（30）中的 MAPE 写为 `sum(abs(yhat-y))/sum(y)`，与常规 `mean(abs((yhat-y)./y))` 不同，单独保存为 `Eq30_MAPE_percent`（乘100）。R²采用 `1-SSE/SST`，SST以真实值均值计算；常数真实值或单样本时返回 NaN。常规 MAPE 遇零真实值返回 NaN，论文口径分母为零时返回 NaN；非有限输入直接报错。

仅评价已有预测，在 MATLAB 中执行：

```matlab
SOHEvaluationOnly = true;
run('01/A····codes/main.m');
```

此模式读取已有 `SCFGAN_results.mat` 中的最终预测，更新 MAT 并导出指标，不重新训练。当前评价范围仍为增强训练集拟合结果，真实样本分组也不是独立验证或测试集。


</details>
