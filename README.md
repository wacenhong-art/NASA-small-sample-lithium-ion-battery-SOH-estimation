# NASA小样本锂离子电池SOH估计

## 仓库介绍

基于NASA锂离子电池老化数据，参考《Data-augmented SOH estimation for lithium-ion batteries under small-sample conditions》及中文译文，整理小样本SOH估计研究资料。包含HF1–HF3健康特征提取、预处理结果和六类算法参考源码，为研究GAN数据增强与STL、TimesNet、iTransformer融合建模提供基础。当前尚未完成论文完整模型复现。

## 论文方法与当前进度

论文采用改进GAN扩充小样本退化特征，以STL分离趋势、季节和残差分量，分别使用TimesNet建模趋势与季节分量、iTransformer建模残差，再融合估计SOH。

本仓库目前提供数据、健康特征提取代码、已有结果及参考实现。六类算法来自各自论文或工具箱，并非该论文发布的六个基线；尚未完成统一的SOH任务适配，也未提供完整GAN与融合模型训练入口。论文报告的性能不代表本仓库实测结果。

## 文件说明

同系列数据按通配符合并说明；第三方源码的入口、依赖和来源详见各自目录中的说明与原始README。

| 文件或目录 | 简单介绍 |
|---|---|
| `01/A····codes/calculate_HF123.m` | MATLAB入口，从B0005、B0006、B0007、B0018原始充电记录提取HF1–HF3，保留缺失状态，并生成归一化特征、条件变量及缩放参数。 |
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

在MATLAB中运行`01/A····codes/calculate_HF123.m`，结果写入`01/B···results/`。脚本通过自身位置定位数据目录。

脚本按论文公式采用HF1 = tVmax − t0、HF2 = tImin − tVmax、HF3 = t4.0 − t3.8，单位为秒；对论文正文与公式中HF1/HF2命名不一致的问题，代码注释已有说明。缺失阈值保留NaN，不强行配对充放电记录。

当前脚本使用每块电池全寿命数据拟合缩放参数，仅适合描述性预处理。正式评估须仅以训练数据拟合缩放参数，并明确数据划分。此次仓库整理未执行MATLAB训练或重新验证既有数值结果。

## 来源与许可

论文、数据和第三方代码的权利归各自权利人，使用时请遵守对应来源及许可证要求。本仓库未为第三方材料授予额外许可。
