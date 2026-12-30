# Federated Clustering Research · 联邦聚类研究

这个项目研究数据分散在多个客户端时，如何把各地的样本划到一致的全局簇中。实验从本地 K-means、AE 和 VAE 出发，比较上传簇中心、异步更新种子、联合学习潜在表示和聚合局部原型等方法。对照时重点看算法预先知道哪些簇数、客户端怎样划分数据，以及服务器实际收到什么。

[当前进度与下一步](PROGRESS.md) · [实验配置与结果](EXPERIMENTS.md) · [Codex 协作规范](AGENTS.md)

## 目录与入口

本地工作区为 `Research/`，其中 `Code/` 是 Git 仓库，`../Paper/` 存放论文 PDF。下文命令均从仓库根目录开始。只查结果时直接打开实验记录中的文件即可，无需启动训练。

| 目录 | 先看这里 | 数据或产物 |
| --- | --- | --- |
| [FedHCA](FedHCA/) | [replication.ipynb](FedHCA/replication.ipynb) 中的 Table I 和 Figure 3 | 作者数据在 `FedHCA/FedHCA/dataset/`，本地对照见 [results](FedHCA/results/) |
| [AFCL](AFCL/) | [Performance](AFCL/Performance.ipynb) 跑基准，[Visualization](AFCL/Visualization.ipynb) 看种子变化 | [划分与调度](AFCL/experiment_setup.py) · [按配置分组的结果](AFCL/results/performance/) |
| [FedVade](FedVade/) | [experiment](FedVade/experiment.ipynb) 定义主实验，另有 [消融](FedVade/ablation.ipynb)、[规模](FedVade/scalability.ipynb)、[敏感性](FedVade/sensitivity.ipynb)、[收敛](FedVade/convergence.ipynb) | [UCI 缓存](FedVade/uci_cache/) · [结果](FedVade/results/) |
| [VaDE](VaDE/) | [Replication.ipynb](VaDE/Replication.ipynb) 复现集中式深度聚类和基线 | `VaDE/VaDE/dataset/` · [MNIST 表格、图和权重](VaDE/results/) |
| [kfed](kfed/) | [实验一至四](kfed/replication.ipynb) · [作者算法](kfed/kfed/fkms/algorithms.py) | 高斯混合、FEMNIST、Shakespeare、Rotated MNIST，结果保存在 `kfed/results/` |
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

实验四可从新内核直接顺序执行 Personalized Federated Learning 下的六个代码单元格。读取 `Preparation/data/MNIST/raw/` 中四个未压缩的 IDX 文件。每张图保留 0°、90°、180°、270° 四个版本，共 240,000 个训练样本和 40,000 个测试样本。每个旋转版本只分配一次，同一设备的训练集和测试集拥有相同的方向组合。

按 [Table 2 第 8 页](https://proceedings.mlr.press/v139/dennis21a/dennis21a.pdf#page=8) 比较 100、200 台设备与每台 1、2 个方向的四组设置。[附录 B.1 第 7 页](https://proceedings.mlr.press/v139/dennis21a/dennis21a-supp.pdf#page=7) 给出 CNN、单个 200 单元隐藏层、学习率 0.01 和每轮本地更新 10 步。本地选择两层卷积、像素除以 255、均衡划分方向、种子 66、全员参与 10 轮、每步有放回抽取 50 张图，按各子集样本数聚合。Global 训练一个模型，IFCA 每轮和最终评估前按设备训练集交叉熵从四个模型中选一个。k-FED 调用作者算法对训练图像聚类一次，以最近训练局部中心及其全局簇确定训练和测试样本各自使用的模型。数字标签用于监督训练、IFCA 选模和最终分类评估。测试准确率为全体测试样本中数字预测正确的百分比。

`run_experiment4(EXP4)` 新建 `kfed/results/experiment4_personalization_NNN/`。仅续跑中断批次时传入 `resume="experiment4_personalization_NNN"`。查看 `trials.csv` 跟踪任务状态，`Table2.csv` 汇总最终准确率。每组保留 `split.npz`，每种方法保留最近完整轮的 `checkpoint.pt`、逐轮统计 `history.json` 和测试预测 `predictions.npz`。
