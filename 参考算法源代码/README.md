# 参考算法 MATLAB 源代码

获取日期：2026-11-26。按算法分别保存下载的原始文件，未将自行编写的代码伪装成论文源码。

| 算法 | 具体论文 | 主要 MATLAB 文件 | 来源 |
|---|---|---|---|
| SVR | Treder, MVPA-Light: A Classification and Regression Toolbox for Multi-Dimensional Data, Frontiers in Neuroscience, 2020；Chang & Lin, LIBSVM: A Library for Support Vector Machines, ACM TIST, 2011 | MVPA-Light 的 train_libsvm.m / test_libsvm.m；配合 LIBSVM | https://doi.org/10.3389/fnins.2020.00289 ；https://doi.org/10.1145/1961189.1961199 |
| GPR | Rasmussen & Nickisch, Gaussian Processes for Machine Learning (GPML) Toolbox, JMLR, 2010 | gp.m、doc/demoRegression.m | https://www.jmlr.org/papers/v11/rasmussen10a.html |
| RF | Holder & Gnanadesikan, Can machine learning extract the mechanisms controlling phytoplankton growth from large-scale observations? – A proof-of-concept study, Biogeosciences, 2021 | ScriptForCreatingMLModels.m | https://doi.org/10.5194/bg-18-1941-2021 |
| CNN | Deng et al., Battery health evaluation using a short random segment of constant current charging, iScience, 2022 | soh_DCNN.m | https://doi.org/10.1016/j.isci.2022.104260 |
| LSTM | Lyu & Zhu, Revisit Long Short-Term Memory: An Optimization Perspective, NIPS 深度学习研讨会, 2014 | aStart.m、Main.m、batch_cell_lstm.m | https://github.com/huashiyiqike/LSTM-MATLAB |
| Transformer | Lin et al., Transformer Autoencoder-Embedded Evolutionary Algorithm for Scheduling Energy-Minimized Task of Human–Cyber–Physical Systems, IEEE Transactions on Cybernetics, 2026 | training/trans/transformer_forward.m、MultiHeadAttention.m、transformerEncoderLayer.m | https://doi.org/10.1109/TCYB.2026.3732980 ；https://github.com/Yisikanadai/TAEA |

## 使用前需要知道

这些是各自论文/作者工具箱的参考实现，均不是当前 G-MTC 论文对比实验发布的原始六个基线。CNN 是电池 SOH 任务，其余来自通用算法或其他应用。Transformer 是 TAEA 的自编码器模块，具有论文特定结构，尚不是普通 SOH 回归基线。

SVR 的 MATLAB 训练接口依赖 LIBSVM C/C++ MEX 内核；RF 调用 MATLAB TreeBagger；因此有 .m 文件并不意味着所有底层运算均由纯 MATLAB 编写。保留依赖文件是为了避免只给一个无法工作的空壳入口。

本次完成来源核对、模型静态检查和原始文件校验；未执行训练，未适配本项目电池数据，未声称复现论文指标。部分原始数据和模型权重未包含，具体缺失项、工具箱、版本、许可证和来源链接见各算法目录内说明。做对比实验前，应统一数据划分、健康特征、输出和评价指标，并说明移植改动。
