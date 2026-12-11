# EDRep

**Efficient distributed representations with linear-time SoftMax normalization**

[![PyPI version](https://img.shields.io/pypi/v/EDRep.svg)](https://pypi.org/project/EDRep/)
[![Documentation](https://img.shields.io/badge/docs-online-blue.svg)](https://lorenzodallamico.github.io/software/edrep/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENCE)

**[📖 Documentation](https://lorenzodallamico.github.io/software/edrep/)** · **[📦 PyPI](https://pypi.org/project/EDRep/)** · **[📄 Paper (TMLR)](https://openreview.net/forum?id=9M4NKMZOPu)**

---

## Installation

EDRep is available on [PyPI](https://pypi.org/project/EDRep/):

```bash
pip install EDRep
```

## Quick start

```python
from EDRep import CreateEmbedding, NodeEmbedding

# embed a (sparse) row-stochastic probability matrix P
res = CreateEmbedding([P], dim=32)
X = res.X  # n x dim embedding matrix

# or embed the nodes of a graph from its (sparse) adjacency matrix A
res = NodeEmbedding(A, dim=32)
```

## Documentation

> 📖 **The full documentation is at [lorenzodallamico.github.io/software/edrep](https://lorenzodallamico.github.io/software/edrep/).**
> It contains worked examples, rendered from Jupyter notebooks that you can download and run, and the complete API reference.

| Page | What it covers |
|---|---|
| [Using EDRep](https://lorenzodallamico.github.io/software/edrep/using-edrep/) | The `CreateEmbedding` function: inputs, outputs and options |
| [Use case: node embeddings](https://lorenzodallamico.github.io/software/edrep/node-embeddings/) | Embedding graph nodes with `NodeEmbedding` |
| [Estimating the SoftMax normalization](https://lorenzodallamico.github.io/software/edrep/softmax-normalization/) | Linear-time normalization constants with `computeZest` |
| [API reference](https://lorenzodallamico.github.io/software/edrep/api/) | Signatures, parameters and outputs of all public functions |

## What is EDRep?

EDRep is a Python package to learn distributed representations (embeddings) of any entity described by a probability matrix $P$, such as the nodes of a graph, users and items, or words. It implements the *2Vec*-like algorithm presented in [Dall'Amico, Belliardo — *Learning distributed representations with efficient SoftMax normalization* (TMLR 2025)](https://openreview.net/forum?id=9M4NKMZOPu).

Given $n$ objects and a matrix $P \in \mathbb{R}^{n\times n}$ whose entries $P_{ij}$ measure the affinity between objects $i$ and $j$, EDRep learns an embedding $X \in \mathbb{R}^{n\times d}$ by minimizing the cross-entropy between $P$ and ${\rm SoftMax}(XX^T)$. Computing the SoftMax normalization constants exactly takes quadratic time: EDRep estimates them in **linear time** with a mixture-of-Gaussians approximation, making the method fast, interpretable and easy to adapt to arbitrary embedding problems.

The package also handles rectangular matrices $P \in \mathbb{R}^{n\times m}$, learning two embeddings $X \in \mathbb{R}^{n\times d}$ and $Y \in \mathbb{R}^{m\times d}$ (`sym=False`). See the [documentation](https://lorenzodallamico.github.io/software/edrep/) for details.

## Conda environment

We also share the Anaconda environment in which all the code was run and tested:

```bash
conda env create -f EDRep_env.yml
conda activate EDRep
```

## Citation

If you use EDRep, please cite:

```bibtex
@article{dallamico2025learning,
  title={Learning distributed representations with efficient SoftMax normalization},
  author={Lorenzo Dall'Amico and Enrico Maria Belliardo},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2025},
  url={https://openreview.net/forum?id=9M4NKMZOPu}
}
```

## Authors

* [Lorenzo Dall'Amico](https://lorenzodallamico.github.io/) - lorenzo.dallamico@isi.it
* Enrico Maria Belliardo - enrico.m.belliardo@gmail.com

## License

This software is released under the GNU Affero General Public License v3 (see the included [LICENCE](LICENCE) file).
