"""Preparation of trusted PKL event tables; no waveform copies or file I/O."""
import numpy as np
import pandas as pd


def prepare_events(frame):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("PKL must contain pandas.DataFrame.")
    required = ["samples_ch1", "qdc_lg_ch1", "qdc_sg_ch1", "tof_ch2", "tofE_ch2"]
    missing = [key for key in required if key not in frame]
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Missing fields: {missing}; column names must be unique.")
    numeric, errors = {}, []
    for key in required[1:]:
        try:
            numeric[key] = pd.to_numeric(frame[key], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        except (ValueError, TypeError):
            errors.append(key)
    bad_signals = []
    for row, signal in enumerate(frame["samples_ch1"]):
        a = np.asarray(signal)
        if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            if len(bad_signals) < 10:
                bad_signals.append(row)
    if errors or bad_signals:
        raise ValueError(f"Invalid numeric fields: {errors}; samples_ch1 rows: {bad_signals}")
    ql, qs = numeric["qdc_lg_ch1"], numeric["qdc_sg_ch1"]
    finite_q = np.isfinite(ql) & np.isfinite(qs)
    valid = finite_q & (ql > 0)
    psd = np.full(len(frame), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(qs, ql, out=psd, where=valid)
        tof = numeric["tof_ch2"] * 1e9
    valid_psd = valid & np.isfinite(psd)
    psd[~valid_psd] = np.nan
    result = pd.DataFrame({"event_id": np.arange(len(frame)),
                           "samples_ch1": frame["samples_ch1"].to_numpy(copy=False),
                           "Q_long": ql, "Q_short": qs, "PSD": psd,
                           "tof_ns": tof, "valid_tof": np.isfinite(tof),
                           "valid_psd": valid_psd}, copy=False)
    result.attrs["exclusions"] = {"nonfinite_integrals": int((~finite_q).sum()),
        "nonpositive_Q_long": int((finite_q & (ql <= 0)).sum()),
        "nonfinite_ratio": int((valid & ~valid_psd).sum()),
        "invalid_tof": int((~np.isfinite(tof)).sum())}
    return result


def label_window(events, left, right):
    """Update derived columns only; inclusive window, positional event identity."""
    if not np.isfinite([left, right]).all() or left >= right:
        raise ValueError("Expected finite bounds tof_left_ns < tof_right_ns.")
    inside = events["valid_tof"].to_numpy() & events["tof_ns"].between(left, right).to_numpy()
    events["in_tof_window"] = inside
    events["class_label"] = inside.astype(np.int8)
    events.attrs["tof_window_ns"] = [float(left), float(right)]
    return events
