# Federated Clustering Research · 联邦聚类研究

这个项目研究数据分散在多个客户端时，如何把各地的样本划到一致的全局簇中。实验从本地 K-means、AE 和 VAE 出发，比较上传簇中心、异步更新种子、联合学习潜在表示和聚合局部原型等方法。对照时重点看算法预先知道哪些簇数、客户端怎样划分数据，以及服务器实际收到什么。

[当前进度与下一步](PROGRESS.md) · [实验配置与结果](EXPERIMENTS.md) · [Codex 协作规范](AGENTS.md)

## 目录与入口

本地工作区为 `Research/`，其中 `Code/` 是 Git 仓库，`../Paper/` 存放论文 PDF。下文命令均从仓库根目录开始。只查结果时直接打开实验记录中的文件即可，无需启动训练。

| 目录 | 先看这里 | 数据或产物 |
| --- | --- | --- |
| [FedHire](FedHire/) | [replication.ipynb](FedHire/replication.ipynb) 第 1.1–1.7 节对应 Table 2 上半部分，第 2 节实现消融对照，第 3 节复现 Figure 2，第 4 节对比运行时间 | 读取 FedVade 的 IR、YE、WQ 缓存和 AFCL 的 Accent CSV，见 [结果](FedHire/results/) |
| [FedHCA](FedHCA/) | [replication.ipynb](FedHCA/replication.ipynb) 中的 Table I 和 Figure 3 | 作者数据在 `FedHCA/FedHCA/dataset/`，本地对照见 [results](FedHCA/results/) |
| [AFCL](AFCL/) | [Performance](AFCL/Performance.ipynb) 跑基准，[Visualization](AFCL/Visualization.ipynb) 看种子变化 | [划分与调度](AFCL/experiment_setup.py) · [按配置分组的结果](AFCL/results/performance/) |
| [FedVade](FedVade/) | [experiment](FedVade/experiment.ipynb) 定义主实验，另有 [消融](FedVade/ablation.ipynb)、[规模](FedVade/scalability.ipynb)、[敏感性](FedVade/sensitivity.ipynb)、[收敛](FedVade/convergence.ipynb) | [UCI 缓存](FedVade/uci_cache/) · [结果](FedVade/results/) |
| [VaDE](VaDE/) | [Replication.ipynb](VaDE/Replication.ipynb) 复现集中式深度聚类和基线 | `VaDE/VaDE/dataset/` · [MNIST 表格、图和权重](VaDE/results/) |
| [kfed](kfed/) | [实验一至五](kfed/replication.ipynb) · [作者算法](kfed/kfed/fkms/algorithms.py) | 高斯混合、FEMNIST、Shakespeare、Rotated MNIST，结果保存在 `kfed/results/` |
| [Preparation](Preparation/) | 前四周的基础练习及 [Week 5 说明](Preparation/week5/README.md) | [Digits 分阶段结果](Preparation/week5/result/) |

## Python 环境

本机使用 `.venv/bin/python`，核对时为 Python 3.14.6。在 VS Code 的 Notebook 内核选择器中选择这个解释器，工作目录设为对应 Notebook 所在目录。可先检查核心依赖。

```sh
.venv/bin/python -c "import numpy, pandas, scipy, sklearn, torch, matplotlib, ipykernel, spams, h5py, tqdm; print('OK')"
```

新机器可用以下命令创建研究环境。这里列的是主要依赖，未锁定完整环境。`Preparation/uv.lock` 只覆盖准备阶段。使用独立的 Jupyter 前端时可另外安装 JupyterLab。

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python numpy scipy pandas scikit-learn torch matplotlib ipykernel joblib threadpoolctl tqdm spams-bin h5py keras pyarrow pillow
```

运行前在内核中检查 `sys.executable`、`Path.cwd()` 和实际设备。AFCL 性能实验使用 `fcntl`，默认在 MPS 上更新服务器种子。无 MPS 时可把 `CONFIG["afcl"]["device"]` 设为 `"cpu"` 并记录变更。FedVaDE 有本机绝对路径，换机器后搜索 `/Users/kenny/`，核对 `WORKDIR`、`UCI_CACHE_DIR` 和 `NOTEBOOK_PATH`。收敛实验会读取同目录的 `experiment.ipynb`。

## 首次克隆后的数据准备

当前仓库没有 `.gitmodules`。`FedHCA/FedHCA` 仅记录了 Git 提交指针，`VaDE/VaDE` 被忽略。已有本地数据时跳过本节。以下命令只用于目标目录为空或尚不存在的新副本。

```sh
git clone https://github.com/hongdream/FedHCA.git FedHCA/FedHCA
git -C FedHCA/FedHCA checkout --detach 7223c180b67bf718a9985de3bcb9cdb8f3954e61
git clone https://github.com/slim1017/VaDE.git VaDE/VaDE
git -C VaDE/VaDE checkout --detach eca52b4b57e32a68f578de7a54eda5d39907b0fe
git clone https://github.com/metastableB/kfed.git kfed/kfed
git -C kfed/kfed checkout --detach 39879fcd8edf58f6a6aa48a8abcc99c9c08779e6
```

VaDE 的提交来自本项目早期固定的作者版本。它提供 MNIST、HHAR、Reuters-10K 和预训练权重。完整 Reuters 和 STL-10 另需本地数据，`VaDE/VaDE/dataset/{reuters,stl10}/` 各自可放 `X.npy` 和 `y.npy`。

## 运行示例

**新对照必须使用新的输出目录。** 部分 Notebook 会在绘图、恢复或导出时写回固定文件。先检查所有写入路径，再执行目标章节。仅查看历史结果时不要直接运行全部单元格。

### Fed-HIRE

实验一和二使用第 1.1 节的学习率 0.0001，实验三在 3.1 单独将 ACD 和 MHR 的学习率设为 0.05。实验一的 Fed-HIRE、实验二的 Full 和 w/o F 均在 10 次加权 K-modes 初始化选优后做一次零匹配修正。只有与所有中心的加权匹配分数均为零的原型才重新分配，使用每簇正匹配原型在连续特征空间的均值，按欧氏距离就近分配。真实标签只用于计算修正前后的全局 Purity。

单独运行实验二时执行 1.1–1.5，然后跳到 2.1–2.3。2.2 将 Full 和三种消融的 160 次运行写入新目录 `FedHire/results/experiment2_table2_NNN/`，2.3 读取本轮 trials.csv 并生成 summary.csv 和 table2.csv。当前采用方案 B。四项实验共用 1.1 中的 `mhr_patience=3`，MHR 连续三次输出簇数与当次输入相同才停止，变化时清零。仍保留首层和后续簇数变化的层，簇数小于 2 时立即停止。移除 ACD 时，每个客户端直接以全局类别数为 K 运行 K-means，IR、AC、YE、WI 分别为 3、6、10、7。移除 MHR 时仍对原型做服务器 K-means。2.3 分别核对这两组的局部 K 和保留 ACD 的两组是否得到相同原型数量。

实验三先执行 1.1–1.5，再执行 3.1–3.3。若内核在代码更新前已启动，先重跑 1.1–1.5 刷新配置和数据。3.1 会重载 author_methods 与 hierarchy，并显示学习率和 MHR 停止参数。已有完整结果时可跳过 3.2，直接运行 3.3 查看。依赖 Matplotlib。每个种子复用完整 MHR 编码，在 [hierarchy.py](FedHire/hierarchy.py) 中逐层累加或移除后重新拟合。3.2 新建 `FedHire/results/experiment3_fig2_NNN/` 并写入 trials.csv。3.3 读取最近的运行，生成 summary.csv 和 Notebook 内嵌图。各层有效种子数可能不同，删层损失以 remove 行的 mean_drop 为准。

实验四从 Research、Code 或 FedHire 目录启动新内核，直接运行 4.1–4.3。默认从 [fedhire_setup.py](FedHire/fedhire_setup.py) 读取配置和划分函数。4.1 为实验四单独设置 ACD 和 MHR 学习率 0.05，其他参数沿用当前 CONFIG 或共享默认值。001 的学习率为 0.0001。按表 1、图 3 构造 SN 和 SD，本地用十类高斯混合数据，每类三个子中心。4.1 默认每轴 10 个点、5 种算法、每点一个种子。4.2 在 `FedHire/results/experiment4_fig3_NNN/` 保存 plan.csv 和 trials.csv。耗时仅包含串行客户端和服务器预测，不含数据准备或网络传输。中断后把 4.2 的 resume 设成已有目录名，配置一致时只补缺失和失败的运行。4.3 读取最近日志，完整后生成 summary.csv 和内嵌图。完整规模计算量较大，先试运行可在 4.1 将 EFF_SIZES 改为 [500, 1000]。

当前保留[实验一 004](FedHire/results/experiment1_table2_004/table2.csv) 和 [实验二 006](FedHire/results/experiment2_table2_006/table2.csv)。trials.csv 中的 zero_prototypes、zero_samples 和 changed_samples 分别表示零匹配原型数、对应的样本数和实际改簇的样本数。

按顺序执行实验一。第 1.6 节每次新建 `FedHire/results/experiment1_table2_NNN/`。第 1.7 节读取本次运行日志生成全局 Purity 和平均排名。运行时生成逐次记录 `trials.csv`、统计汇总 `summary.csv` 和最终对比表 `table2.csv`。依赖包括 NumPy、pandas、SciPy、scikit-learn、threadpoolctl、tqdm、spams-bin、progressbar2 和 Jinja2。

当前工作区已准备好作者源码。新副本中若缺少对应目录，从 Code 运行以下命令恢复已验证的版本。[适配代码](FedHire/author_methods.py) 只在内存中适配这些版本，具体差异见 Notebook 第 1.5 节。

```sh
git clone https://github.com/hongdream/Fed-HIRE.git FedHire/Fed-HIRE
git -C FedHire/Fed-HIRE checkout --detach c116c8354f988d4c3080bbd9b1ab685117e78787
git clone https://github.com/SongjieXie/Fed-SC.git FedHire/upstream/Fed-SC
git -C FedHire/upstream/Fed-SC checkout --detach ac073692f02af92f758b716078cd5fed71da47c1
git clone https://github.com/mlyizhang/nnfc.git FedHire/upstream/nnfc
git -C FedHire/upstream/nnfc checkout --detach 404af20bf4abd524dd1c5bc0968e0e1a2491f828
git clone https://github.com/mlyizhang/FKDC.git FedHire/upstream/FKDC
git -C FedHire/upstream/FKDC checkout --detach 37f10faa27fbc6bc0335882909cf744b8a2c237e
```

### FedHCA

作者代码使用 Fine-CD、Multi-CA 和集成步骤。以下命令在终端输出单次 CA 结果，未固定随机种子。

```sh
(cd FedHCA/FedHCA && ../../.venv/bin/python -B main.py --dataset CA --runs 1 --rate 0.03)
```

本地 Notebook 的实验一默认使用 **Fine-CD + 按原型样本数加权的 K-means**。按顺序执行至 `make_table_i` 定义后，先在临时单元格中运行以下代码。原先引用的 `001` 目录已改名，现存 `002` 表与旧表内容相同。

```python
REFERENCE_TABLE = RESULTS / "experiment1_fedhca_002" / "table_I.html"
means, stds = fixed_baselines()
assert means.shape == stds.shape == (70, 2)
```

接着执行 `trials = run_experiment1()` 和 `display(make_table_i(trials))`。这会运行 100 个组合，七个基线只读取汇总值。实验二可跳过这两个调用，执行 `Clusterlets Visualization` 章节。两个实验均自动建立编号目录。若重新执行定义 `REFERENCE_TABLE` 的单元格，需重新设置路径。

实验四在 `Parameter Sensitivity Analysis` 章节调用作者实现。运行 `run_experiment4()` 前先查 [进度](PROGRESS.md) 和现有任务，避免两个进程同时写入同一断点。

### 准备阶段和 k-FED

先查看 Week 5 参数，再单独运行划分可视化。`mktemp` 为这次运行创建独立目录。完整流程使用 `--stage all`，从 `Preparation/` 启动。

```sh
(
  cd Preparation || exit 1
  ../.venv/bin/python -m week5.main --help
  out=$(mktemp -d week5/partition.XXXXXX) || exit 1
  ../.venv/bin/python -m week5.main --stage 2 --output-dir "$out"
)
```

在 [k-FED Notebook](kfed/replication.ipynb) 中按顺序运行实验一。直接加载作者的 `fkms/algorithms.py`，无需安装 fkms。每次执行 `run_experiment1()` 都新建 `kfed/results/experiment1_gaussians_NNN/`，默认完成 15 组参数 × 10 个种子。最后两节展示 Table 1 并保存 Figure 1。数据生成假设见 §1.2，具体参数和逐次结果见输出目录的 `config.json`、`trials.csv`。旧版 DermaMNIST 实验 2–5 在提交 `a40f73f` 的 `fkms/` 下。

实验三先执行实验二前三个代码单元格，加载支持多档样本量的 `exp2_features`、划分和作者算法。已有 `kfed/results/experiment2_heterogeneity_001/` 时，接着运行 Communication-Efficiency 下的五个单元格。若缺少该批次，先运行实验二生成它。每次执行默认新建 `kfed/results/experiment3_communication_NNN/`，仅在继续中断批次时给 `run_experiment3` 加上 `resume="experiment3_communication_NNN"`。确认配置与源码一致后，已成功的组合会跳过。

`EXP3` 默认按种子 66–75 分别抽取 12,000、30,000、60,000 条样本，较大子集完整包含同种子较小子集。只有与实验二匹配的 12,000 条、种子 66 复用其 Oracle，其他组合重新调用作者算法。每组 35 台设备，k-FED 以最近全局中心分配样本。每个 `n样本量/数据集_种子/` 目录保存输入行号、Oracle、设备划分、预测、基线中心、逐轮代价和状态。批次汇总见 `summary.csv`，`Figure3.png` 展示 SSE，`Figure3_gap.png` 展示按种子相对于基线末轮的百分比差距。两张图的误差范围均为跨种子的一个样本标准差。

实验四 Personalized Federated Learning 的最后一个单元格独立展示最新的 `kfed/results/experiment4_final_NNN/Table2.csv`。前五个单元格定义数据划分、CNN、分组与训练，第六个调用 `run_experiment4(EXP4)` 执行训练并新建编号目录，只保存最终表格。训练读取 `Preparation/data/MNIST/raw/` 的四个 IDX 文件，每张图保留四个旋转版本，合计 240,000 张训练图和 40,000 张测试图。

[论文 Table 2](https://proceedings.mlr.press/v139/dennis21a/dennis21a.pdf#page=8) 和[附录 B.1](https://proceedings.mlr.press/v139/dennis21a/dennis21a-supp.pdf#page=7) 采用 CNN、200 单元隐藏层、本地更新 10 步，学习率为 0.01。本地调整为 100 轮、学习率 0.03、SGD 动量 0.9，每个客户端子集独立重置动量。像素先除以 255，再按 0.1307 和 0.3081 标准化。种子 66，全员参与，批大小 50。IFCA 用设备全部训练样本选模型，k-FED 用作者算法得到训练局部中心到全局中心的固定映射。Nearest 直接使用最近全局中心，Oracle 使用真实旋转方向。每个非空设备子集均更新 10 步，Nearest 可能产生更多子集。表中为全体测试图数字分类准确率（%）。

实验五可从新内核按顺序执行 Client Selection 下的六个代码单元格。前五个定义函数和参数，最后一个运行两份数据的三种方法。读取实验二缓存的 `kfed/data/femnist.parquet` 和两份 `shakespeare-*.parquet`。若缺文件，先执行实验二的下载定义并用 `exp2_file(*item)` 获取 `EXP2_FILES` 中各项。

[论文 Figure 4](https://proceedings.mlr.press/v139/dennis21a/dennis21a.pdf#page=9) 比较聚合后的训练损失。按[附录 B.1](https://proceedings.mlr.press/v139/dennis21a/dennis21a-supp.pdf#page=7) 选 FEMNIST 前十类，每台设备两类，500 台设备之间采用幂律分配。Shakespeare 随机抽取 109 个角色，保留自然分区。两者分别运行 160、500 轮。

本地设定见 `EXP5`。FEMNIST 使用共享 Pareto 权重、CNN 和原始像素聚类，局部两簇。Shakespeare 使用 80 字符窗口预测下一个字符，双层 LSTM，按字符频率聚类，局部一簇。两者均调用作者 k-FED，目标全局簇数 10。训练标签用于数据划分（仅 FEMNIST）、监督学习和损失计算。三种方法共享初始权重及每轮按样本量不放回抽出的 20 台候选设备。Random 取前 5 台，pow-d 按候选设备全部训练样本的平均交叉熵取前 5 台，pow-d+k-FED 在同样的损失排序中优先取簇集合不重叠的设备，不足时按排名补齐。每台设备本地 SGD 5 步，按样本数聚合。曲线在固定的 8,192 个训练样本上估计交叉熵，可将 `eval_samples` 设为 `None` 使用全部训练样本。

中断时可给 `run_experiment5(EXP5, resume=...)` 传入启动时打印的临时目录，恢复到最近十轮或末轮断点。成功后清除临时权重，仅在新建的 `kfed/results/experiment5_selection_NNN/` 保留曲线数据 `Figure4.csv` 和双图 `Figure4.png`。

### k-FED 实验五 · Shakespeare 单独复跑

[独立输出](kfed/results/experiment5_shakespeare_001/) 和 Notebook 末尾的独立展示单元格只涉及 Shakespeare。保留 001 的 109 个角色、种子 66、80 字符输入、双层 256 单元 LSTM、固定 8,192 条训练样本的下一字符交叉熵。末轮另用 374,749 条训练样本计算同一指标。CSV 中 full_train_loss_at_500 是每种方法的末轮全量值，在各行重复。没有测试集评估。

本地调整包括将每个角色的单字符频率向量减去 109 个角色的等权均值再做 L2 归一化，调用作者 k-FED 对局部原型聚为 10 类。以样本量平方根为抽样权重，20 个候选选 10 个，候选损失用每个角色至多 128 个样本估计。三种主方法共用候选池和初始化。额外对照在 k-FED 排序时优先考虑最近五轮未入选的角色，层内按降序损失排序，仍然优先选择不同簇。每个设备 SGD 5 步、批大小 128、学习率 0.25、梯度裁剪 1。训练对窗口内 80 个位置使用因果下一字符监督，按样本数加权模型差，再使用服务器 Adam 更新。优化预算与初版不同。

从 Code 目录运行下列命令。每次复跑用独立临时目录，若中断则在同一路径重发对应训练命令。汇总脚本只发布最终结果到新编号目录。
```bash
work=$(mktemp -d)
echo "$work"
.venv/bin/python kfed/shakespeare_selection.py "$work/main" --dense --lr 0.25 --clip 1 --server 0.008 --batch 128 --full --order 1 --clients 10
.venv/bin/python kfed/shakespeare_selection.py "$work/extra" --dense --lr 0.25 --clip 1 --server 0.008 --batch 128 --full --order 1 --clients 10 --cooldown 5 --method pow-d+k-FED
.venv/bin/python kfed/shakespeare_report.py "$work/main" "$work/extra"
```
