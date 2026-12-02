# Spatiotemporal GNN Forecasting

Research framework for benchmarking **Spatio-Temporal Graph Neural Networks (STGNNs)** for node-level time series forecasting across heterogeneous graph domains.

Developed within the Graduate Program in Computer Science at the Federal University of Ouro Preto (UFOP), this project investigates the interplay between architectural design, temporal dynamics, input representations, graph topology, graph-signal properties, and forecasting performance.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--39892--5__2-blue)](https://doi.org/10.1007/978-3-032-39892-5_2)

## Publication

**Benchmarking Spatio-Temporal Graph Neural Networks for Time Series Forecasting Across Heterogeneous Graph Domains**

Gabriel F. Costa, Eduardo J. S. Luz, and Vander L. S. Freitas.

*Brazilian Conference on Intelligent Systems (BRACIS 2026)*  
Lecture Notes in Computer Science, vol. 17106, pp. 19–33, Springer.

[Published paper](https://doi.org/10.1007/978-3-032-39892-5_2) · [Conference materials](BRACIS_2026/) · [Master's dissertation](master_thesis/)

The ongoing research extends the original benchmark toward a comprehensive investigation of architecture–dataset relationships, forecasting regimes, input representations, graph-signal characterization, and computational efficiency.

## Research Scope

- 21 spatio-temporal graph neural networks.
- 9 forecasting baseline implementations.
- Heterogeneous graph and time series datasets.
- Scalar and lagged temporal representations.
- Short-, mid-, and long-range forecasting.
- Input-projection ablation.
- Temporal, structural, and spectral characterization.
- Graph-signal coupling and frequency analysis.
- Statistical comparisons and architectural robustness.
- Computational cost and experimental reproducibility.

## Model Taxonomy

The STGNN architectures are organized according to their dominant temporal modeling mechanism.

| Family | Architectures | Count |
|---|---|---:|
| [Attention](models/attention/) | CaST, GMAN, STAEformer, STGNN, STGraformer, TGAT | 6 |
| [Convolutional](models/convolutional/) | AAGCN, GraphWaveNet, LSGCN, MTGNN, SLCNN, STGCN | 6 |
| [Recurrent](models/recurrent/) | DCRNN, DyGrAE, EvolveGCN-O, EvolveGCN-H, GCLSTM, GConvGRU, GConvLSTM, MPNNLSTM, TGCN | 9 |
| **Total** | | **21** |

### Baselines

| Baseline | Category | Inter-node communication |
|---|---|---|
| Historical Mean | Statistical | No |
| Persistence | Naive | No |
| Seasonal Persistence | Naive | No |
| Least Squares | Linear regression | No |
| Ridge-AR | Regularized autoregression | No |
| DLinear | Linear neural forecasting | No |
| xLSTM | Recurrent neural forecasting | No |
| GCN-Lag | Graph convolution | Yes |
| GCN-Lag-Identity | Graph ablation | No |

GCN-Lag and GCN-Lag-Identity isolate the contribution of inter-node communication while controlling for temporal history and model architecture.

All implementations are available in [models/baseline/](models/baseline/).

> The public experiment runner currently registers Persistence, Seasonal Persistence, Least Squares, and xLSTM. Additional baseline implementations are available but are not yet integrated into the public CLI.

## Datasets

| Dataset | Domain |
|---|---|
| Chickenpox Hungary | Epidemiology |
| England COVID-19 | Epidemiology |
| WikiVital Mathematics | Online activity |
| Montevideo Bus | Public transportation |
| PedalMe London | Urban mobility |
| Twitter Tennis RG17 | Social networks |
| Twitter Tennis UO17 | Social networks |
| PeMS-Bay | Traffic forecasting |
| AQI36 | Air quality |
| AQI437 | Air quality |
| RioNegro | Hydrology |
| Grid2Op IEEE11 | Power systems |
| Windmill Output Small | Wind energy |
| Windmill Output Medium | Wind energy |
| Windmill Output Large | Wind energy |
| [US Influenza](data/us_influenza.json) | Epidemiology |
| [Japan Influenza](data/japan_influenza.json) | Epidemiology |
| [Traffic Flow (Northern Virginia)](data/traffic_flow.json) | Traffic forecasting |
| [Ireland Wind](data/ireland_wind.json) | Meteorology |

Dataset availability, characterization coverage, and completed forecasting experiments may differ.

Dataset preprocessing is available in [loaders/](loaders/). Some large or externally distributed data files must be obtained separately.

## Forecasting Formulation

Given a graph

$$
\mathcal{G}=(\mathcal{V},\mathcal{E}),
$$

with $N=|\mathcal{V}|$ nodes and a temporal context of length $L$, the objective is to predict the next $H$ observations at each node:

$$
\widehat{\mathbf{Y}}_{t+1:t+H}
=
f_{\theta}
\left(
\mathbf{X}_{t-L+1:t},
\mathcal{G}
\right).
$$

The benchmark evaluates the interaction between graph structure, temporal context, forecasting horizon, input representation, and architectural design.

### Input Representations

| Representation | Input shape | Effective temporal support |
|---|---|---|
| Scalar | $(B,L,N,1)$ | $L$ |
| Lagged | $(B,L,N,L)$ | Up to $2L-1$ |

Here, $B$ denotes batch size, $L$ the external temporal context, and $N$ the number of nodes.

The lagged representation exposes additional historical observations through node-level feature vectors. Consequently, comparisons between representations account for differences in effective temporal support.

### Forecasting Regimes

| Regime | Context $L$ | Horizon $H$ | Input projection |
|---|---|---|---|
| `short-mid` | 2, 4, 8, 12 | 1, 5, 10 | Enabled |
| `long` | 50 | 20 | Enabled |
| `noipj-long` | 50 | 20 | Disabled |

Dataset-specific configurations accommodate shorter time series:

| Dataset | Long-range context | Long-range horizon |
|---|---:|---:|
| England COVID-19 | 20 | 10 |
| PedalMe London | 9 | 10 |
| Twitter Tennis RG17 | 20 | 20 |
| Twitter Tennis UO17 | 20 | 20 |

PedalMe also uses contexts of 2, 4, 6, and 8 in the short-mid regime.

The input-projection ablation uses paired `_w.py` implementations to investigate the contribution of the initial learned feature projection.

## Experimental Protocol

| Parameter | Configuration |
|---|---|
| Random seeds | 10 (0–9) |
| Hidden dimensions | 32, 64 |
| Training split | 70% |
| Validation split | 15% |
| Test split | 15% |
| Optimizer | AdamW |
| Learning rate | $10^{-3}$ |
| Weight decay | $10^{-4}$ |
| Batch size | 32 |
| Dropout | 0.2 |
| Edge dropout | 0.1 |
| Maximum epochs | 200 |
| Warmup | 5 epochs |
| Early stopping patience | 20 epochs |
| Learning rate scheduler | Cosine annealing |

Experiments use chronological data splits, validation-based early stopping, fixed hyperparameter grids, and restoration of the best validation state.

Deterministic baselines do not require repeated random initializations.

The public forecasting runner currently uses the first graph snapshot as its fixed adjacency representation, including for datasets with time-varying graph structures.

### Evaluation Metrics

- Root Mean Squared Error (RMSE).
- Mean Squared Error (MSE).
- Mean Absolute Error (MAE).
- Mean Absolute Percentage Error (MAPE).
- Global and horizon-wise coefficient of determination ($R^2$).
- Computational runtime.

RMSE is the primary predictive metric.

## Dataset Characterization

The characterization framework investigates intrinsic dataset properties independently of forecasting model training.

| Dimension | Properties |
|---|---|
| Temporal dynamics | Autocorrelation, partial autocorrelation, mutual information, temporal dependence, persistence |
| Temporal complexity | Permutation entropy, spectral entropy, Hurst exponent, DFA |
| Stationarity and dynamics | ADF, KPSS, relaxation times, exploratory Lyapunov analysis |
| Graph topology | Degree, strength, density, connectivity, reciprocity, clustering, assortativity |
| Graph spectra | Laplacian spectrum, spectral gap, algebraic connectivity |
| Graph signals | Dirichlet energy, smoothness, graph-frequency energy distribution |
| Graph-signal coupling | Spatial dependence and relationships between topology and node-level dynamics |

The descriptors support investigations into how temporal dynamics and graph properties relate to architectural performance, stability, and specialization.

## Statistical Analysis

The extended research investigates:

- Architecture and family-level performance.
- Context and forecasting horizon sensitivity.
- Scalar versus lagged representations.
- Input-projection sensitivity.
- Relative performance and regret.
- Ranking stability and robustness.
- Variability across random seeds.
- Worst-case performance.
- Relationships between dataset descriptors and forecasting behavior.
- Performance–computational cost trade-offs.

The statistical framework includes Friedman tests, Nemenyi post-hoc comparisons, Wilcoxon tests, Critical Difference diagrams, Pearson and Spearman correlations, and false discovery rate correction in extended analyses.

Ongoing exploratory analyses are distinguished from statistically confirmed and published findings.

## Installation

```bash
git clone https://github.com/gabrielxcosta/Spatiotemporal-GNN-Forecasting.git
cd Spatiotemporal-GNN-Forecasting

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
```

### Core Environment

| Framework | Version |
|---|---|
| PyTorch | 2.4.0 |
| CUDA | 12.1 |
| PyTorch Geometric | 2.4.0 |
| PyTorch Geometric Temporal | 0.54.0 |

The complete environment is specified in [requirements.txt](requirements.txt). PyTorch and PyG dependencies must be compatible with the local hardware and CUDA environment.

## Usage

### STGNN Benchmark

```bash
python -u main_family.py \
    --dataset wikimaths \
    --family recurrent \
    --regime short-mid \
    --representation scalar
```

### Long-Range Forecasting

```bash
python -u main_family.py \
    --dataset wikimaths \
    --family attention \
    --regime long \
    --representation lagged
```

### Input-Projection Ablation

```bash
python -u main_family.py \
    --dataset wikimaths \
    --family recurrent \
    --regime noipj-long \
    --representation lagged \
    --no-plots
```

### Selected Architectures

```bash
python -u main_family.py \
    --dataset pemsbay \
    --models DCRNN MPNNLSTM STGCN GMAN \
    --regime long \
    --representation scalar
```

### Baselines

```bash
python -u main_family_baselines.py \
    --dataset wikimaths \
    --regime all \
    --representation all
```

### Temporal Characterization

```bash
python -u utils/time_series_analysis.py --workers 4
```

### Structural and Spectral Characterization

```bash
python -u utils/graph_spectra_analysis.py --help
```

### Result Auditing

```bash
python -u utils/check_results.py --help
```

### Available Arguments

```bash
python main_family.py --help
python main_family_baselines.py --help
```

CUDA is the default execution device. Use `--device cpu` for CPU execution.

## Repository Structure

```text
Spatiotemporal-GNN-Forecasting/
│
├── BRACIS_2026/                 # Published paper materials
├── ENREDANDO_2026/              # Poster and presentation
├── master_thesis/               # Dissertation materials
│
├── data/                        # Dataset files
├── loaders/                     # Dataset preprocessing
│
├── models/
│   ├── attention/              # Attention-based STGNNs
│   ├── convolutional/          # Convolutional STGNNs
│   ├── recurrent/              # Recurrent STGNNs
│   └── baseline/               # Forecasting baselines
│
├── utils/
│   ├── training.py
│   ├── metrics.py
│   ├── input_features.py
│   ├── dataloaders.py
│   ├── time_series_analysis.py
│   ├── graph_spectra_analysis.py
│   ├── network_visualization.py
│   ├── computational_time.py
│   ├── context_horizon_reporting.py
│   ├── check_results.py
│   ├── gpu_queue.py
│   └── ...
│
├── main.py                     # Original experimental runner
├── main_family.py              # Unified STGNN runner
├── main_family_baselines.py    # Baseline runner
├── results_analysis.py
├── results_analysis_long.py
├── network_analysis_and_EDA.ipynb
│
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Reproducibility

The experimental framework provides:

- Shared dataset loaders and preprocessing.
- Standardized forecasting configurations.
- Fixed random seeds and hyperparameter grids.
- Chronological training, validation, and test splits.
- Consistent evaluation metrics.
- Machine-readable experimental metadata.
- Automated completeness auditing.
- GPU scheduling and failure tracking.
- Automatic reuse of completed experiments.

Results are organized by dataset, representation, regime, architecture, configuration, and seed.

```text
results_<dataset>_<representation>_<regime>/
└── <model>/
    └── <configuration>/
        └── seed_<seed>/
            └── metrics.json
```

The directory naming above is schematic; default representations and regimes may omit their corresponding suffixes.

Each result records predictive metrics, training configurations, random seeds, runtime, graph policy, and execution metadata.

## Research Outputs

| Research output | Materials |
|---|---|
| BRACIS 2026 | [Published paper](https://doi.org/10.1007/978-3-032-39892-5_2) |
| BRACIS 2026 | [Conference materials](BRACIS_2026/) |
| Enredando 2026 | [Poster and lightning talk](ENREDANDO_2026/) |
| Master's dissertation | [Research materials](master_thesis/) |
| Extended journal study | In preparation |

## Citation

If you use this repository or the associated benchmark, please cite:

```bibtex
@inproceedings{costa2027benchmarking,
  author    = {Costa, Gabriel F. and
               Luz, Eduardo J. S. and
               Freitas, Vander L. S.},
  title     = {Benchmarking Spatio-Temporal Graph Neural Networks
               for Time Series Forecasting Across Heterogeneous
               Graph Domains},
  booktitle = {Intelligent Systems},
  series    = {Lecture Notes in Computer Science},
  volume    = {17106},
  pages     = {19--33},
  publisher = {Springer},
  address   = {Cham},
  year      = {2027},
  doi       = {10.1007/978-3-032-39892-5_2},
  note      = {BRACIS 2026; first online 2 October 2026}
}
```

## Authors

- **[Gabriel F. Costa](https://gabrielxcosta.github.io/)**
- **Eduardo J. S. Luz**
- **Vander L. S. Freitas**

Federal University of Ouro Preto (UFOP)  
Graduate Program in Computer Science (PPGCC)  
Ouro Preto, Minas Gerais, Brazil.

## Acknowledgments

This research builds upon the open-source PyTorch, PyTorch Geometric, and [PyTorch Geometric Temporal](https://doi.org/10.1145/3459637.3482014) ecosystems.

This study was financed in part by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior — Brasil (CAPES) — Finance Code 001.

## License

The source code is distributed under the [MIT License](LICENSE). Individual datasets may be subject to their respective licenses.
