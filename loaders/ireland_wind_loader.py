"""Offline IrelandWind loader for 12 Irish meteorological stations.

The original Irish Wind Data contain daily average wind speeds at 12 stations
in the Republic of Ireland from 1961 through 1978. The local benchmark version
contains 939 weekly aggregated records and is described by high temporal
irregularity and spatial dependence. Weekly aggregation belongs to the local
preparation, not to the original daily gstat dataset.

Source: gstat, Irish Wind Data, https://r-spatial.github.io/gstat/reference/wind.html.
Original reference: Haslett, J. and Raftery, A. E. (1989), Space-time Modelling
with Long-memory Dependence: Assessing Ireland's Wind Power Resource,
Applied Statistics, 38, 1-50. Original station measurements are reported in
knots; the local JSON has no explicit unit or aggregation-boundary metadata.

The local file stores FX (939, 12), node_ids, and 66 binary edges, including
12 self-loops. Station codes are RPT, VAL, ROS, KIL, SHA, BIR, DUB, CLA, MUL,
CLO, BEL, and MAL, ordered by node_ids. The loader retains all supplied nodes,
connections and values; it does not apply a square-root transform or infer
missing dates, geographic coordinates, or graph-construction rules.
"""

import json
from pathlib import Path

import numpy as np
from torch_geometric_temporal.signal import StaticGraphTemporalSignal


class IrelandWindDatasetLoaderLocal:
    """Load weekly aggregated IrelandWind under the local forecasting contract v1.

    Parameters
    ----------
    data_path : str or pathlib.Path, default="data/ireland_wind.json"
        Offline JSON containing FX (time, stations), edges (edge, endpoint), and
        node_ids mapping station codes to signal columns.

    Notes
    -----
    configure_forecasting(L, H) sets the external forecast window; get_dataset(F)
    returns features (12, F) and next-step targets (12,). The runner supplies
    F=1 for scalar and F=L for lagged, constructs the external L/H windows, and
    uses the existing chronological 70/15/15 split.

    The zscore_train_per_node_v1 transform is fitted per station only on training
    input histories, preserving raw values and versioned fitting metadata.
    sampling_rate is "1 week", based on the supplied local-dataset provenance,
    not an explicit JSON timestamp or frequency field. Static edges and self-loops receive unit weights and
    are preserved as stored.
    """

    LOADER_VERSION = "static_fx_train_per_node_v1"
    SAMPLING_RATE = '1 week'

    def __init__(self, data_path="data/ireland_wind.json"):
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
