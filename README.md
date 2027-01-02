# Federated Clustering Research · 联邦聚类研究

当每个客户端只能看到部分样本时，服务器如何把各地的聚类结果对齐到同一组全局簇？本仓库围绕这个问题，收录了五周基础实验、集中式 VaDE，以及 k-FED、AFCL、FedVaDE、FedHCA 和 Fed-HIRE 的论文复现。

## 从哪里开始

只看结果可以直接打开下表中的 CSV、图或 Notebook。复跑前先看[环境与数据](#环境与数据)，再按对应章节执行。下文区分本地实测结果和论文引用值。

| 模块 | 研究问题 | 入口 | 代表结果 |
| --- | --- | --- | --- |
| [Preparation](#preparation) | 表示学习、客户端划分与隐私扰动怎样影响聚类？ | [五周练习](Preparation/README.md) | [Digits 九阶段汇总](Preparation/week5/result/stage9/stage9_summary.csv) |
| [VaDE](#vade) | 联合学习潜在表示和高斯混合分布能否改善聚类？ | [Replication.ipynb](VaDE/Replication.ipynb) | [MNIST 聚类准确率](VaDE/results/table2.csv) |
| [k-FED](#k-fed) | 单轮聚合怎样利用客户端异质性？ | [replication.ipynb](kfed/replication.ipynb) | [通信效率](kfed/results/experiment3_communication_003/Figure3.png) |
| [AFCL](#afcl) | 客户端异步参与时，全局种子怎样更新与收敛？ | [性能](AFCL/Performance.ipynb) · [可视化](AFCL/Visualization.ipynb) | [基准汇总](AFCL/results/performance/e3fe6ff8cc323477/summary.csv) |
| [FedVaDE](#fedvade) | 联邦环境下怎样学习共享的潜在混合分布？ | [主实验](FedVade/experiment.ipynb) | [Table 2 记录](FedVade/results/table2_local_v5.json) · [收敛曲线](FedVade/results/fig5_convergence.png) |
| [FedHCA](#fedhca) | 局部细粒度簇怎样参与全局聚合？ | [replication.ipynb](FedHCA/replication.ipynb) | [Table I](FedHCA/results/experiment1_fedhca_002/table_I.html) · [Figure 3](FedHCA/results/experiment2_clusterlets_003/figure_3.png) |
| [Fed-HIRE](#fed-hire) | 多粒度层次能否恢复被拆散的全局簇，计算代价多大？ | [replication.ipynb](FedHire/replication.ipynb) | [主实验](FedHire/results/experiment1_table2_004/table2.csv) · [消融](FedHire/results/experiment2_table2_006/table2.csv) · [效率](FedHire/results/experiment4_fig3_002/summary.csv) |

**如何比较结果**　全局聚类准确率 ACC 需要在所有客户端合并后统一匹配标签。Purity 按每个预测簇的多数类计分，需同时检查实际簇数。两者和 ARI、NMI、Silhouette、CH 都是越高越好。聚类代价 SSE、分类错误率、训练损失和耗时越低越好。不同模块的数据划分、目标簇数、评估样本和运行设备不同，跨论文比较前要先核对这些条件。

## 环境与数据

### Python 环境

所有终端命令从含有本 README 的仓库根目录执行。本地工作区中它是 `Research/Code/`。本机使用 Python 3.14.6，Jupyter 或 VS Code 选择 `.venv/bin/python` 内核。已有环境可以直接执行导入检查。

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python numpy scipy pandas scikit-learn matplotlib ipykernel \
  torch torchvision joblib threadpoolctl tqdm spams-bin progressbar2 jinja2 \
  h5py keras pyarrow pillow certifi
.venv/bin/python -c "import numpy, pandas, scipy, sklearn, torch, matplotlib, ipykernel, spams, progressbar, jinja2, h5py, pyarrow, tqdm; print('OK')"
```

这是跨模块的主要依赖清单。仓库未提供统一的版本锁，`Preparation/uv.lock` 仅覆盖准备阶段。AFCL 和 FedVaDE 的性能实验使用 `fcntl`，建议在 macOS 或 Linux 上运行。两者部分单元格指定了 Apple MPS，其他设备请核对对应的 `device`，例如改用 `"cpu"`。

### 首次克隆

按目标模块准备数据即可。Preparation 的 MNIST、AFCL 的公开 CSV、FedVaDE 的 UCI 压缩包和各模块已保存的结果随仓库提供。k-FED 实验二下载的 Parquet 文件保存在本地 `kfed/data/`。论文 PDF 位于本地仓库外的 `../Paper/`。本地的 `PROGRESS.md`、`EXPERIMENTS.md` 和 `AGENTS.md` 由 Git 忽略。

仓库中 `FedHCA/FedHCA`、`FedHire/Fed-HIRE`、`kfed/kfed` 仅记录 Git 提交指针，未配置 `.gitmodules`。`VaDE/VaDE` 和 `FedHire/upstream/` 由 Git 忽略。下面按模块固定作者版本，**只在目标目录为空或不存在时执行对应命令**。直接看已保存的图表无需下载作者源码。

```sh
# VaDE
git clone https://github.com/slim1017/VaDE.git VaDE/VaDE
git -C VaDE/VaDE checkout --detach eca52b4b57e32a68f578de7a54eda5d39907b0fe

# k-FED
git clone https://github.com/metastableB/kfed.git kfed/kfed
git -C kfed/kfed checkout --detach 39879fcd8edf58f6a6aa48a8abcc99c9c08779e6

# FedHCA
git clone https://github.com/hongdream/FedHCA.git FedHCA/FedHCA
git -C FedHCA/FedHCA checkout --detach 7223c180b67bf718a9985de3bcb9cdb8f3954e61

# Fed-HIRE 和四条基线
git clone https://github.com/hongdream/Fed-HIRE.git FedHire/Fed-HIRE
git -C FedHire/Fed-HIRE checkout --detach c116c8354f988d4c3080bbd9b1ab685117e78787
git clone https://github.com/SongjieXie/Fed-SC.git FedHire/upstream/Fed-SC
git -C FedHire/upstream/Fed-SC checkout --detach ac073692f02af92f758b716078cd5fed71da47c1
git clone https://github.com/mlyizhang/nnfc.git FedHire/upstream/nnfc
git -C FedHire/upstream/nnfc checkout --detach 404af20bf4abd524dd1c5bc0968e0e1a2491f828
git clone https://github.com/mlyizhang/FKDC.git FedHire/upstream/FKDC
git -C FedHire/upstream/FKDC checkout --detach 37f10faa27fbc6bc0335882909cf744b8a2c237e
```

### 保存与续跑

- 每次新对照使用独立目录，保留旧结果。自动编号的实验以运行时打印的路径为准。使用固定路径的 Notebook 先调整输出目录、权重和断点路径。
- 只在继续同一配置的中断任务时复用断点。打开 Notebook 时优先使用新内核，避免沿用其他项目的 `CONFIG`、模块或路径。
- 部分目录仅保留论文对应的表格和图。缺少逐种子记录或中间缓存时，按下文重新生成所需输入。

## Preparation

[训练任务](Preparation/Research%20Preparation%20Assignment_%20Federated%20Clustering.md) 按周组织。前四周共有 12 个 Notebook，第五周提供可从命令行运行的完整流程。

| 周次 | 内容 |
| --- | --- |
| [Week 1](Preparation/week1_python_ml/) | Python、NumPy、基础机器学习和客户端划分 |
| [Week 2](Preparation/week2/) | 从头实现 K-means、拟合 GMM、比较不同特征表示 |
| [Week 3](Preparation/week3/) | 自编码器、变分自编码器与深度聚类 |
| [Week 4](Preparation/week4/) | FedAvg、联邦自编码器和[隐私威胁模型](Preparation/week4/week4_threat_model.md) |
| [Week 5](Preparation/week5/README.md) | 在 Digits 上对比集中式、仅本地和联邦训练，加入隐私扰动、消融、可视化及综合评估 |

Week 5 使用 scikit-learn 的 1,797 个 Digits 样本和 5 个客户端。以下命令只运行阶段 2，检查 IID 和 Non-IID 划分。完整流程将 `--stage 2` 改为 `--stage all`。已有产物见[阶段结果](Preparation/week5/result/)和[报告](Preparation/week5/Report.docx)。

```sh
(
  cd Preparation || exit 1
  out=$(mktemp -d week5/partition.XXXXXX) || exit 1
  ../.venv/bin/python -m week5.main --stage 2 --output-dir "$out"
)
```

## VaDE

[集中式复现 Notebook](VaDE/Replication.ipynb) 以 MNIST 为主。作者目录提供 `dataset/mnist/mnist.pkl.gz`、HHAR、Reuters-10K 和预训练权重。完整 Reuters、STL-10 另需本地数据，可在 `VaDE/VaDE/dataset/{reuters,stl10}/` 各放置 `X.npy` 与 `y.npy`。

1. 按顺序执行数据、基线和 VaDE 定义。Table 2 的 `run_table2(resume=True)` 会继续未完成的方法。[聚类准确率](VaDE/results/table2.csv)中 VaDE 为 92.32%，带 † 的 LDMGI 和 DEC 为文献引用值。
2. Table 3 的 `run_table3(retrain=False)` 优先复用已保存权重。[kNN 测试错误率](VaDE/results/table3.csv)按不同邻居数展示。
3. 查看[样本生成](VaDE/results/figure4.png)、[嵌入可视化](VaDE/results/figure5.png)和[簇数影响](VaDE/results/figure6.png)。各图对应的权重或嵌入保存在 [results](VaDE/results/)。

## k-FED

[复现 Notebook](kfed/replication.ipynb) 直接加载 `kfed/kfed/fkms/algorithms.py`。每项实验的配置和调用在对应标题下。

| 实验 | 输入与设置 | 仓库中保留的结果 |
| --- | --- | --- |
| 1 · 高斯混合 | 15 组参数 × 10 个种子，每个分量 400 个样本 | [Table 1](kfed/results/experiment1_gaussians_001/Table1.csv) · [Figure 1](kfed/results/experiment1_gaussians_001/Figure1.png) |
| 2 · 异质性 | FEMNIST 和 Shakespeare，每组 12,000 条样本，25 台设备，全局 K=60，局部 K 为 3、4、5 | [Figure 2 数据](kfed/results/experiment2_heterogeneity_001/Figure2.csv) · [图](kfed/results/experiment2_heterogeneity_001/Figure2.png) |
| 3 · 通信效率 | 35 台设备，样本量 12,000、30,000、60,000，种子 66–75 | [汇总](kfed/results/experiment3_communication_003/summary.csv) · [SSE](kfed/results/experiment3_communication_003/Figure3.png) · [相对差距](kfed/results/experiment3_communication_003/Figure3_gap.png) |
| 4 · 个性化学习 | Rotated MNIST，比较 Global、IFCA、k-FED 及样本分配策略 | [Table 2](kfed/results/experiment4_final_001/Table2.csv) |
| 5 · 客户端选择 | 比较 Random、pow-d、pow-d+k-FED 的聚合后训练损失 | [Figure 4 数据](kfed/results/experiment5_selection_001/Figure4.csv) · [图](kfed/results/experiment5_selection_001/Figure4.png) |

### 重跑实验二和三

实验二使用 `EXP2_FILES` 下载并校验 FEMNIST 和 Shakespeare 的 Parquet 文件。**当前实验二 001 只有 Figure 2 的 CSV 和 PNG**，实验三还需要 `config.json`、`trials.csv` 和两份 `*_oracle.npz`。从当前仓库重跑实验三时按以下顺序操作。

1. 依次运行实验二到 `exp2_dir, exp2_trials, figure2 = run_experiment2(**EXP2)`，保留新目录。
2. 运行 Communication-Efficiency 的第一个代码单元格，随后在调用 `run_experiment3` 前执行 `EXP3["oracle_dir"] = exp2_dir.name`，再运行余下单元格。重启内核后须重新运行实验二前三个定义单元格，并将 `oracle_dir` 指向刚才生成的目录名。
3. 仅在中断后给 `run_experiment3` 传入 `resume="experiment3_communication_NNN"`。同种子的样本子集相互嵌套，只有 12,000 条、种子 66 的组合复用实验二对应的 Oracle。图中误差范围为跨种子的一个样本标准差。

### 个性化学习与客户端选择

实验四读取 [MNIST 原始文件](Preparation/data/MNIST/raw/)，每张图保留四个旋转版本。运行 `run_experiment4(EXP4)` 重新训练，章节最后一格可单独读取最新 Table 2。与[论文附录 B.1](https://proceedings.mlr.press/v139/dennis21a/dennis21a-supp.pdf#page=7)相比，本地使用 100 轮、学习率 0.03、每个子集本地更新 10 步。现存表中部分组合为空，空值不计作零分。

实验五需要实验二的三份 Parquet 缓存。FEMNIST 使用前十类、500 台设备、160 轮，Shakespeare 使用 109 个角色、500 轮。每轮从 20 台候选设备中选 5 台，本地 SGD 5 步。默认用固定的 8,192 个训练样本估计损失。最后一格读取已有的 `experiment5_selection_001`。如需重新训练，运行本节前五个定义单元格，执行以下调用，并在展示时使用返回的目录。

```python
exp5_dir, frame = run_experiment5(EXP5)
```

中断时把启动时打印的临时目录传给 `resume`。训练完成后清理临时权重，在新编号目录中保存曲线和图。

## AFCL

[作者 MATLAB 源码与数据](AFCL/AFCL-master/AFCL_source_code_AAAI/)和本地 Python 实验共存。[experiment_setup.py](AFCL/experiment_setup.py) 定义 2 个合成数据集、11 个公开数据集，以及客户端划分和调度。

- [Performance.ipynb](AFCL/Performance.ipynb) 按顺序加载定义后，在“执行实验”调用 `run_benchmark`。默认比较 DK++、k-FED、FFCM-avg1、FFCM-avg2、Fed-SC、FedSC、AFCL，种子 11–30。Fed-SC 和 FedSC 是两条不同的基线。无 MPS 时先改 `CONFIG["afcl"]["device"]`。
- [Visualization.ipynb](AFCL/Visualization.ipynb) 展示 SD1、IR、SE、AL 的种子更新与收敛过程。首格的模块路径写为本机绝对路径，换机器时将它改为当前仓库的 AFCL 目录。
- [性能结果](AFCL/results/performance/)按配置分目录，`checkpoint.sqlite3` 记录任务状态。同一批次可重跑执行单元格续跑。新对照需要新的结果路径。可用 `LIMIT_NEW_JOBS` 限制本轮新增任务。

Notebook 保存的批次 `e3fe6ff8cc323477` 有 13 × 7 × 20 = 1,820 条[逐次记录](AFCL/results/performance/e3fe6ff8cc323477/trials.csv)。[Table 3](AFCL/results/performance/e3fe6ff8cc323477/table3_sc.csv) 对应当前配置的平方欧氏距离 Silhouette，[Table 4](AFCL/results/performance/e3fe6ff8cc323477/table4_ch.csv) 使用 Calinski–Harabasz 指数。另有[多方法比较](AFCL/results/performance/e3fe6ff8cc323477/bonferroni_dunn.csv)。历史目录中的不同距离版本应分开解读。

## FedVaDE

五个 Notebook 共用 [UCI 数据缓存](FedVade/uci_cache/)。换机器时先搜索 `/Users/kenny/`，核对 `WORKDIR`、`UCI_CACHE_DIR`、`NOTEBOOK_PATH` 和每个输出文件的位置。主实验最后一格的 `make_methods` 指定了 `device="mps"`。保留同一断点文件可以续跑，新对照请更换断点和图表路径。

| 任务 | 运行入口 | 已保存结果 |
| --- | --- | --- |
| Table 2 · 聚类性能 | [experiment.ipynb](FedVade/experiment.ipynb)，10 个数据集、9 种方法、10 个种子，`standardize=False` | [v5 断点](FedVade/results/table2_local_v5.json) |
| Figure 2 · 消融 | [ablation.ipynb](FedVade/ablation.ipynb) | [数据](FedVade/results/ablation_v5.json) · [图](FedVade/results/fig2_ablation_v5.svg) |
| Figure 3 · 客户端规模 | [scalability.ipynb](FedVade/scalability.ipynb)，BC 和 BA，100–1,000 个客户端 | [v5 数据](FedVade/results/scalability_v5.json) · [v5 图](FedVade/results/fig3_scalability_v5.png) |
| Figure 4 · 参数敏感性 | [sensitivity.ipynb](FedVade/sensitivity.ipynb) | [数据](FedVade/results/sensitivity_v6.json) · [图](FedVade/results/fig4_sensitivity_v6.png) |
| Figure 5 · 收敛 | [convergence.ipynb](FedVade/convergence.ipynb)，会读取同目录的主实验代码 | [本地测量](FedVade/results/convergence_v5.json) · [论文参考](FedVade/results/fig5_paper_reference.json) · [图](FedVade/results/fig5_convergence.pdf) |

注意版本差异。规模实验的当前代码写入 `scalability_v6.json` 和 `fig3_scalability_v6.svg`，仓库保留的是 v5。敏感性实验的现有图是 PNG，当前代码导出 SVG。

## FedHCA

[复现 Notebook](FedHCA/replication.ipynb) 已有性能、局部簇可视化和参数敏感性三个实验章节。作者的客户端数据位于 `FedHCA/FedHCA/dataset/`。如需单独运行作者流程，可在仓库根目录执行以下命令，单次 CA 测试未固定随机种子。

```sh
(cd FedHCA/FedHCA && ../../.venv/bin/python -B main.py --dataset CA --runs 1 --rate 0.03)
```

**实验一 · Table I**　当前表中 FedHCA 一列使用本地 Fine-CD 加按原型样本数加权的 K-means。七条基线从已有表格读取汇总值。Notebook 的 `REFERENCE_TABLE` 仍指向已移除的 001，执行到 `make_table_i` 定义后，在调用实验前运行以下代码，改读[现有的 002](FedHCA/results/experiment1_fedhca_002/table_I.html)。

```python
REFERENCE_TABLE = RESULTS / "experiment1_fedhca_002" / "table_I.html"
means, stds = fixed_baselines()
assert means.shape == stds.shape == (70, 2)
```

然后执行 `trials = run_experiment1()` 和 `display(make_table_i(trials))`。重新执行旧路径定义后要再次设置 `REFERENCE_TABLE`。

**实验二 · Figure 3**　执行 Clusterlets Visualization 章节，查看 CA 两个客户端的[二维投影](FedHCA/results/experiment2_clusterlets_003/figure_3.png)、[点表](FedHCA/results/experiment2_clusterlets_003/clusterlets.csv)与[绘图配置](FedHCA/results/experiment2_clusterlets_003/settings.json)。

**实验四 · Figure 5**　Parameter Sensitivity Analysis 中的 `run_experiment4()` 调用作者的 Fine-CD、Multi-CA 和集成流程，服务端与实验一不同。YE 和 CA 共 112 组参数，每组 10 次。[原始汇总](FedHCA/results/experiment4_sensitivity_001/sensitivity.csv)有 908 次得到目标簇数，[重试后汇总](FedHCA/results/experiment4_sensitivity_001_retry/sensitivity.csv)为 971 次。重试使用了替代种子，详见[重试日志](FedHCA/results/experiment4_sensitivity_001_retry/retry_trials.json)。比较 Purity 时同时查看每组的 `successful` 和 `runs`。

## Fed-HIRE

[replication.ipynb](FedHire/replication.ipynb) 复现《Stitch the Fragments: One-Shot Hierarchical Federated Clustering》。从仓库根目录、上一级 Research 或 FedHire 目录启动内核均可。实验一至三读取 [IR、YE、WQ 压缩包](FedVade/uci_cache/)和 [Accent CSV](AFCL/AFCL-master/AFCL_source_code_AAAI/public_data/accent-mfcc-data-1.csv)。实验四自行生成数据。四项实验都需要先准备 Fed-HIRE 和基线源码。

### 运行顺序和结果

| 实验 | 从新内核执行 | 当前学习率 | 已保存结果 |
| --- | --- | ---: | --- |
| 1 · Table 2 上半部分 | 1.1–1.7 | 0.0001 | 004 · [排名](FedHire/results/experiment1_table2_004/table2.csv) · [200 次预测评估](FedHire/results/experiment1_table2_004/trials.csv) |
| 2 · Table 2 消融 | 1.1–1.5 → 2.1–2.3 | 0.0001 | 006 · [消融表](FedHire/results/experiment2_table2_006/table2.csv) · [160 次记录](FedHire/results/experiment2_table2_006/trials.csv) |
| 3 · Figure 2 层次贡献 | 1.1–1.5 → 3.1–3.3 | 0.05 | [002](FedHire/results/experiment3_fig2_002/summary.csv) · [003](FedHire/results/experiment3_fig2_003/summary.csv) · [逐种子对比](FedHire/results/experiment3_fig2_003/comparison.csv) |
| 4 · Figure 3 效率 | 直接执行 4.1–4.3 | 0.05 | [001](FedHire/results/experiment4_fig3_001/summary.csv) · [002](FedHire/results/experiment4_fig3_002/summary.csv) · [逐点对比](FedHire/results/experiment4_fig3_002/comparison.csv) |

实验三 002 和实验四 001 使用论文第 6969 页的学习率 0.0001。当前 3.1 和 4.1 分别覆盖学习率，采用作者 `main.py` 默认的 0.05，同时用于客户端 ACD 和服务器 MHR。复跑旧配置要在对应章节改回 0.0001。

### 数据、算法和本地调整

- [fedhire_setup.py](FedHire/fedhire_setup.py) 定义默认参数和划分。按特征列归一化到 [0, 1]，K-means 划分 30 个碎片，再无放回地分给 10 个客户端，每个客户端 2–4 个碎片。划分种子 42。IR、AC、YE、WI 的目标类别数依次为 3、6、10、7。
- [author_methods.py](FedHire/author_methods.py) 在内存中适配 Fed-SC、NN-FC、SFK、FKDC 和 Fed-HIRE。ACD 与 MHR 初始候选簇数均按各自输入数量的一半设置。MHR 连续三次簇数不变才停止，簇数变化后重新计数，少于两个簇时立即停止。编码不足时最多尝试三次。
- 本地加权 K-modes 对固定层次编码初始化 10 次，根据匹配得分选优。零匹配原型按原特征空间中各簇正匹配原型的均值就近分配。真实标签只用于评估。实验一、二日志中的 `zero_samples` 和 `changed_samples` 分别记录零匹配所涉及的样本数和实际改簇样本数。

### 怎样解读四项实验

**聚类性能与消融**　四个数据集各用种子 0–9。实验一 Fed-HIRE 的全局 Purity 跨数据集均值为 0.5882，平均排名 1.50。实验二 Full 与实验一逐种子一致。移除 ACD 时每个客户端以全局类别数 K 为局部 K-means 簇数，移除 MHR 时服务器用 K-means 聚合原型。双移除、仅移除 ACD、仅移除 MHR 相对 Full 的平均变化依次为 −1.97%、−0.79%、−0.26%。移除 ACD 也会改变上传原型数。

**层次贡献**　[hierarchy.py](FedHire/hierarchy.py) 在同一份层次编码上逐层累加或单独删层。对 `remove` 行，`mean_drop` 表示同一批有效种子的 Full 减去删层后的 Purity。空子集或唯一编码不足 K 时记为 `unavailable`。003 的 40 个 Full 均完成，另有 22 条子集无法评估，比较前请看有效数量 `n`。

**运行效率**　[efficiency.py](FedHire/efficiency.py) 使用本地生成的十类高斯混合数据，每类三个子中心。SN 固定 20 维，SD 固定 1,000 个样本，另一维从 1 万到 10 万。每点 5 种方法、种子 0，串行计时涵盖客户端和服务器预测，不含数据准备与网络传输。Fed-HIRE 按样本分块计算竞争分数，整轮结束后更新参数。

两轮各完成 100 项。10 万样本下，学习率从 0.0001 调至 0.05 后，Fed-HIRE 耗时从 701.83 秒升至 1,073.43 秒，上传原型从 26,611 降至 2,865。10 万维下耗时从 29.99 秒降至 26.28 秒。每点只测一次，机器负载也会影响耗时。002 中 SFK 有 17 项实际非空簇数不足 10，详见[逐次日志](FedHire/results/experiment4_fig3_002/trials.csv)。

### 查看和恢复

每轮结果保存在 [FedHire/results](FedHire/results/) 下的独立编号目录。1.7、3.3、4.3 按 `trials.csv` 最近写入时间选取各自的批次，2.3 使用本轮的 `ablation_dir`。仅查看已有结果时可直接打开上表链接。若要在新内核中重新显示消融表，先执行 1.1–1.5 和 2.1，再设置 `ablation_dir = project / "results/experiment2_table2_006"` 后执行 2.3。

实验四可先把 4.1 的 `EFF_SIZES` 改成 `[500, 1000]` 做小规模检查。正式运行时恢复原列表。4.2 写入 `plan.csv` 和 `trials.csv`。若中断，把 4.2 中的 `resume=None` 改为该批次的目录名，例如 `resume="experiment4_fig3_003"`。程序核对计划后跳过成功项，4.3 在记录完整后生成 `summary.csv` 和图。
