from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LABEL_COLUMN = "type particle"
ENERGY_COLUMN = "energy"
PSD_COLUMN = "PSD"


def read_labeled_pair(pair: dict[str, Path | str], sep: str = ";") -> pd.DataFrame:
    gamma_df = pd.read_csv(pair["gamma"], header=None, sep=sep)
    neutron_df = pd.read_csv(pair["neutron"], header=None, sep=sep)
    if gamma_df.shape[1] < 3 or neutron_df.shape[1] < 3:
        raise ValueError("CSV must contain waveform samples, energy and PSD.")

    gamma_df.columns = list(range(gamma_df.shape[1] - 2)) + [ENERGY_COLUMN, PSD_COLUMN]
    neutron_df.columns = list(range(neutron_df.shape[1] - 2)) + [ENERGY_COLUMN, PSD_COLUMN]
    gamma_df[LABEL_COLUMN] = 0
    neutron_df[LABEL_COLUMN] = 1
    return pd.concat([gamma_df, neutron_df], ignore_index=True)


def normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    row_max = X.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    return X / row_max


def build_features(X: np.ndarray, dt_ns: float = 2.0) -> pd.DataFrame:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] < 495:
        raise ValueError("Feature extraction requires at least 495 waveform samples.")

    total = X[:, 24:451]
    head = X[:, 25:66]
    mean_window = X[:, 70:86]

    q_total = total.sum(axis=1)
    q_head = head.sum(axis=1)
    q_total_safe = np.where(np.abs(q_total) < 1e-12, 1e-12, q_total)
    r_head = q_head / q_total_safe

    mean_time = np.arange(70, 86, dtype=float) * dt_ns
    q_mean = mean_window.sum(axis=1)
    q_mean_safe = np.where(np.abs(q_mean) < 1e-12, 1e-12, q_mean)
    t_mean_q = (mean_window * mean_time[None, :]).sum(axis=1) / q_mean_safe

    time = np.arange(24, 451, dtype=float) * dt_ns
    weights = total
    wsum = weights.sum(axis=1)
    wsum_safe = np.where(np.abs(wsum) < 1e-12, 1e-12, wsum)
    mu = (weights * time[None, :]).sum(axis=1) / wsum_safe
    centered = time[None, :] - mu[:, None]
    m2 = (weights * centered ** 2).sum(axis=1) / wsum_safe
    m4 = (weights * centered ** 4).sum(axis=1) / wsum_safe
    c2 = np.where(np.abs(m2) < 1e-12, 1e-12, m2)
    kappa_sigma2 = (m4 - 3.0 * m2 ** 2) / c2

    return pd.DataFrame({
        "R_head": r_head,
        "t_mean_Q": t_mean_q,
        "kappa_sigma2": kappa_sigma2,
    })


def fit_iqr_bounds(features: pd.DataFrame, k: float = 1.5) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for column in features.columns:
        values = features[column]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        bounds[column] = (float(q1 - k * iqr), float(q3 + k * iqr))
    return bounds


def apply_iqr_bounds(
    features: pd.DataFrame,
    bounds: dict[str, tuple[float, float]],
) -> np.ndarray:
    mask = np.ones(len(features), dtype=bool)
    for column, (low, high) in bounds.items():
        mask &= features[column].between(low, high).to_numpy()
    return mask


def make_dataset(
    name: str,
    indices: np.ndarray,
    X_signal: np.ndarray,
    y: np.ndarray,
    energy: np.ndarray,
    psd: np.ndarray,
    calibration: dict[str, Any],
    calibration_path: Path | str,
    features: pd.DataFrame | None = None,
    preprocessing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    indices = np.asarray(indices, dtype=np.int64)
    return {
        "name": name,
        "X_signal": X_signal[indices].astype(np.float32),
        "X_features": None if features is None else features.iloc[indices].reset_index(drop=True),
        "y": y[indices].astype(np.int64),
        "energy": energy[indices].astype(np.float32),
        "PSD": psd[indices].astype(np.float32),
        "original_indices": indices,
        "calibration": calibration,
        "calibration_path": str(calibration_path),
        "normalization": {"method": "row_max", "enabled": True, "zero_row_replacement": 1.0},
        "preprocessing": preprocessing or {},
    }


def process_waveforms(
    signals: np.ndarray,
    config: dict[str, Any],
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals = np.asarray(signals, dtype=np.float32)
    start = int(config["integration_start_idx"])
    baseline_gap = int(config.get("baseline_gap", 10))
    if start <= baseline_gap or start >= signals.shape[1]:
        raise ValueError("integration_start_idx is outside the waveform.")

    baseline_stop = start - baseline_gap
    means = signals[:, :baseline_stop].mean(axis=1)
    polarity = bool(config.get("polarity", False))
    processed = (signals - means[:, None]) * (1.0 if polarity else -1.0)
    processed = np.maximum(processed, 0)

    charge_scale = calibration["charge_to_channel"]
    q_min = float(charge_scale["Q_min"])
    q_max = float(charge_scale["Q_max"])
    n_channels = int(calibration["N_CHANNELS"])
    q_long = processed[:, start:].sum(axis=1)
    channel = (q_long - q_min) / (q_max - q_min) * n_channels
    energy = channel * float(calibration["k"]) + float(calibration["b"])

    short_window = int(config["short_window"])
    long_window = int(config["long_window"])
    short_stop = min(processed.shape[1], start + short_window)
    long_stop = min(processed.shape[1], start + long_window)
    q_short = processed[:, start:short_stop].sum(axis=1)
    q_long_window = processed[:, start:long_stop].sum(axis=1)
    psd = q_short / np.where(np.abs(q_long_window) < 1e-12, 1e-12, q_long_window)
    return processed, energy, psd
