"""Offline JapanInfluenza loader: weekly influenza surveillance in Japan.

The local dataset contains 348 weekly records across Japan's 47 prefectures.
Its epidemiological context includes abrupt epidemic peaks and substantial
spatial synchronization. These are descriptive characteristics, not constraints
or transformations applied by the loader.

Source: Cola-GNN (2020), https://github.com/amy-deng/colagnn.
The local JSON stores FX (348, 47), node_ids, and 219 binary edges, including
47 self-loops. Stored directions and loops are retained without generating
additional connections. Prefecture geography is supplied by the dataset
provenance; local node labels alone do not recover the prefecture names or
the graph-construction procedure. The JSON has no explicit calendar.
"""

import json
from pathlib import Path

import numpy as np
from torch_geometric_temporal.signal import StaticGraphTemporalSignal


class JapanInfluenzaDatasetLoaderLocal:
    """Load JapanInfluenza with train-only normalization and contract v1.

    Parameters
    ----------
    data_path : str or pathlib.Path, default="data/japan_influenza.json"
        JSON containing FX (time, prefectures), edges (edge, endpoint), and
        node_ids. Reading is entirely offline.

    Notes
    -----
    configure_forecasting(L, H) sets the external forecast context and horizon;
    get_dataset(F) returns StaticGraphTemporalSignal snapshots with features
    (47, F) and next-step targets (47,). The shared runner supplies F=1 for scalar
    and F=L for lagged inputs, builds L/H windows, and performs the existing
    chronological 70/15/15 split.

    Normalization uses zscore_train_per_node_v1, fitted only on training input
    histories. Constant training series use unit scale; raw values are retained.
    The loader version and fitting cutoff follow the existing metadata path.
    Weekly cadence follows the supplied provenance: sampling_rate is "1 week".
    No dates are fabricated from the timestamp-free JSON.
    """

    LOADER_VERSION = "static_fx_train_per_node_v1"
    SAMPLING_RATE = '1 week'

    def __init__(self, data_path="data/japan_influenza.json"):
        self.data_path = Path(data_path)
        with self.data_path.open(encoding="utf-8") as stream:
            self._dataset = json.load(stream)
        missing = {"FX", "edges", "node_ids"}.difference(self._dataset)
        if missing:
            raise ValueError(f"{self.data_path.name}: campos ausentes: {sorted(missing)}")
        self.values = np.asarray(self._dataset["FX"], dtype=np.float32)
        if (self.values.ndim != 2 or min(self.values.shape) < 1
                or not np.isfinite(self.values).all()):
            raise ValueError("FX deve ser uma matriz (T, N) finita e não vazia")
        n = self.values.shape[1]
        nodes = self._dataset["node_ids"]
        if (not isinstance(nodes, dict) or len(nodes) != n
                or any(isinstance(v, bool) or not isinstance(v, int) for v in nodes.values())
                or sorted(nodes.values()) != list(range(n))):
            raise ValueError("node_ids deve mapear exatamente os índices 0..N-1")
        self.node_ids = dict(nodes)
        self.node_names = sorted(nodes, key=nodes.get)
        edges = np.asarray(self._dataset["edges"])
        if edges.shape == (0,):
            edges = np.empty((0, 2), dtype=np.int64)
        if (edges.ndim != 2 or edges.shape[1:] != (2,)
                or not np.issubdtype(edges.dtype, np.integer)
                or (edges < 0).any() or (edges >= n).any()):
            raise ValueError("edges deve conter pares de índices inteiros válidos")
        if len(set(map(tuple, edges))) != len(edges):
            raise ValueError("edges contém arestas duplicadas")
        self._edges = edges.astype(np.int64).T
        self._edge_weights = np.ones(len(edges), dtype=np.float32)
        self.metadata = {"loader_version": self.LOADER_VERSION,
                         "num_steps": len(self.values), "num_nodes": n,
                         "num_edges": len(edges), "sampling_rate": self.SAMPLING_RATE,
                         "sampling_rate_source": (
                             "documented_dataset_provenance" if self.SAMPLING_RATE else None)}
        self.sampling_rate = self.SAMPLING_RATE
        self.forecast_lags = None
        self.forecast_horizon = 1

    @staticmethod
    def _positive_integer(value, name):
        """Validate temporal parameters, rejecting booleans and fractional values.
        """
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or value < 1):
            raise ValueError(f"{name} deve ser um inteiro positivo")
        return int(value)

    def configure_forecasting(self, lags, horizon):
        """Set external L/H before constructing and normalizing snapshots.
        """
        lags = self._positive_integer(lags, "lags")
        horizon = self._positive_integer(horizon, "horizon")
        self.forecast_lags, self.forecast_horizon = lags, horizon

    def _normalize(self):
        """Fit per-node z-scores only on the union of training input histories.
        """
        context = self.forecast_lags or self.lags
        windows = len(self.values) - self.lags - context - self.forecast_horizon + 1
        n_train = int(0.70 * windows)
        n_val = int(0.15 * windows)
        if min(n_train, n_val, windows - n_train - n_val) < 1:
            raise ValueError("Série insuficiente para treino, validação e teste")
        stop = n_train + context + self.lags - 2
        fit = self.values[:stop].astype(np.float64)
        mean, std = fit.mean(axis=0), fit.std(axis=0)
        scale = np.where(std > 0, std, 1.0)
        self.normalized_values = ((self.values.astype(np.float64) - mean) / scale).astype(np.float32)
        self.normalization = {
            "method": "zscore_train_per_node_v1", "axis": "node",
            "loader_version": self.LOADER_VERSION,
            "mean": mean.tolist(), "std": std.tolist(), "scale": scale.tolist(),
            "constant_nodes": np.flatnonzero(std <= 0).tolist(),
            "fit_end_exclusive": int(stop), "fit_observed_count": int(fit.size),
        }

    def _get_targets_and_features(self):
        """Build historical features and next-step targets without changing edges.
        """
        self.features = [self.normalized_values[i:i + self.lags].T
                         for i in range(len(self.values) - self.lags)]
        self.targets = [self.normalized_values[i + self.lags]
                        for i in range(len(self.values) - self.lags)]
        self.observed_masks = [np.ones_like(v, dtype=np.int8) for v in self.features]
        self.target_masks = [np.ones_like(v, dtype=np.int8) for v in self.targets]

    def get_dataset(self, lags=4):
        """Return StaticGraphTemporalSignal with features shaped (N, lags).

        Fully observed masks carry normalization metadata through the same generic
        runner path used by the RioNegro and Grid2Op loaders.
        """
        self.lags = self._positive_integer(lags, "lags")
        if self.lags >= len(self.values):
            raise ValueError("lags deve ser menor que o comprimento da série")
        self._normalize()
        self._get_targets_and_features()
        dataset = StaticGraphTemporalSignal(
            self._edges, self._edge_weights, self.features, self.targets,
            observed_mask=self.observed_masks, target_observed_mask=self.target_masks,
        )
        dataset.normalization = self.normalization.copy()
        dataset.metadata = self.metadata.copy()
        dataset.loader_version = self.LOADER_VERSION
        dataset.sampling_rate = self.sampling_rate
        return dataset
