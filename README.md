# Federated clustering research

| Directory | Contents |
| --- | --- |
| [Preparation](Preparation/) | Original five-week assignment, datasets, figures and Python environment files |
| [AFCL](AFCL/) | AFCL experiments and visualizations |
| [FedVade](FedVade/) | FedVaDE experiments and results |
| [VaDE](VaDE/Replication.ipynb) | VaDE replication and clustering baselines |
| [fkms](fkms/) | Federated k-means experiments |

Run the original coursework from `Preparation/` to preserve relative paths.

## VaDE reference code and data

After cloning, run the following from the repository root to fetch the original VaDE implementation, pretrained weights, MNIST, HHAR and Reuters-10K.

```sh
git submodule update --init --recursive
```

Run the replication notebook from `VaDE/`. Full Reuters and STL-10 need additional local files under `VaDE/VaDE/dataset/reuters/` and `VaDE/VaDE/dataset/stl10/`. The notebook accepts preprocessed `X.npy` and `y.npy` in each directory. These large files are excluded from Git.
