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
| [fkms](fkms/) | [k-FED 阅读笔记](fkms/docs/k-fed.md) · [算法](fkms/fkms/algorithms.py) · [实验脚本](fkms/fkms/) | DermaMNIST 数据和图 |
| [Preparation](Preparation/) | 前四周的基础练习及 [Week 5 说明](Preparation/week5/README.md) | [Digits 分阶段结果](Preparation/week5/result/) |

## Python 环境

本机使用 `.venv/bin/python`，核对时为 Python 3.14.6。在 VS Code 的 Notebook 内核选择器中选择这个解释器，工作目录设为对应 Notebook 所在目录。可先检查核心依赖。

```sh
.venv/bin/python -c "import numpy, pandas, scipy, sklearn, torch, matplotlib, ipykernel, spams, h5py, tqdm; print('OK')"
```

新机器可用以下命令创建研究环境。这里列的是主要依赖，未锁定完整环境。`Preparation/uv.lock` 只覆盖准备阶段。使用独立的 Jupyter 前端时可另外安装 JupyterLab。

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python numpy scipy pandas scikit-learn torch matplotlib ipykernel joblib threadpoolctl tqdm spams-bin h5py keras
```

运行前在内核中检查 `sys.executable`、`Path.cwd()` 和实际设备。AFCL 性能实验使用 `fcntl`，默认在 MPS 上更新服务器种子。无 MPS 时可把 `CONFIG["afcl"]["device"]` 设为 `"cpu"` 并记录变更。FedVaDE 有本机绝对路径，换机器后搜索 `/Users/kenny/`，核对 `WORKDIR`、`UCI_CACHE_DIR` 和 `NOTEBOOK_PATH`。收敛实验会读取同目录的 `experiment.ipynb`。

## 首次克隆后的数据准备

当前仓库没有 `.gitmodules`。`FedHCA/FedHCA` 仅记录了 Git 提交指针，`VaDE/VaDE` 被忽略。已有本地数据时跳过本节。以下命令只用于目标目录为空或尚不存在的新副本。

```sh
git clone https://github.com/hongdream/FedHCA.git FedHCA/FedHCA
git -C FedHCA/FedHCA checkout --detach 7223c180b67bf718a9985de3bcb9cdb8f3954e61
git clone https://github.com/slim1017/VaDE.git VaDE/VaDE
git -C VaDE/VaDE checkout --detach eca52b4b57e32a68f578de7a54eda5d39907b0fe
```

VaDE 的提交来自本项目早期固定的作者版本。它提供 MNIST、HHAR、Reuters-10K 和预训练权重。完整 Reuters 和 STL-10 另需本地数据，`VaDE/VaDE/dataset/{reuters,stl10}/` 各自可放 `X.npy` 和 `y.npy`。k-FED 的实验 2、3 还需要本地 `fkms/fkms/dermamnist.csv`，实验 4、5 使用仓库中的 `dermamnist.npz`。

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

有 DermaMNIST CSV 时，从仓库根目录运行 `.venv/bin/python fkms/fkms/experiment2.py` 查看 k-FED 代价对比。其余脚本分别见 [实验 3](fkms/fkms/experiment3.py)、[实验 4](fkms/fkms/experiment4.py) 和 [实验 5](fkms/fkms/experiment5.py)。
