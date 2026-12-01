"""Offline TrafficFlow loader for Northern Virginia, United States.

The project dataset describes traffic volume from 36 road sensors collected
in 2017 in the Northern Virginia/Washington, D.C. region. The local version
contains 2,112 reconstructed records at a nominal 15-minute interval and is
characterized by strong daily periodicity (96 native steps per day).

Source: UCI Traffic Flow Forecasting, dataset 734:
https://archive.ics.uci.edu/dataset/734/traffic+flow+forecasting
UCI describes 36 sensors on two major highways with 15-minute measurements
and lists 2,101 instances. The 2,112 local records are a reconstruction, not
a claim that the original UCI table contains 2,112 rows. The collection year
and local reconstruction details follow the supplied project provenance.

The local JSON contains FX (2112, 36), node_ids, and 122 binary edges,
including 36 self-loops. FX is already in [0, 1]; the preceding scaling method
and exact timestamps are not recorded. This loader preserves the supplied
values and topology, then fits its own normalization exclusively on training
inputs. It does not recreate calendar or road-attribute covariates.
"""

import json
from pathlib import Path

import numpy as np
from torch_geometric_temporal.signal import StaticGraphTemporalSignal


class TrafficFlowDatasetLoaderLocal:
    """Load the reconstructed TrafficFlow series using forecasting contract v1.

    Parameters
    ----------
    data_path : str or pathlib.Path, default="data/traffic_flow.json"
        Local JSON with FX (time, sensors), edges (edge, endpoint), and node_ids.

    Notes
    -----
    Use configure_forecasting(L, H) followed by get_dataset(F). Features have
    shape (36, F), with next-step targets (36,). The runner uses F=1 for scalar
    and F=L for lagged, then builds external L/H windows and chronological
    70/15/15 splits. Existing horizons remain expressed in native sample steps.

    Per-sensor z-scores use only the union of training input histories, with
    method zscore_train_per_node_v1 and loader-version metadata. This does not
    establish whether the earlier [0, 1] source scaling was fitted without future
    data. sampling_rate is "15 min", from the documented dataset provenance;
    no timestamps are invented. Graph self-loops and directions are
    preserved, with unit edge weights.
    """

    LOADER_VERSION = "static_fx_train_per_node_v1"
    SAMPLING_RATE = '15 min'

    def __init__(self, data_path="data/traffic_flow.json"):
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
