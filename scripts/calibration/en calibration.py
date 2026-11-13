"""Калибровка E = k * channel + b по JSON из spectra_processing.ipynb."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import odr

# Фиксированные энергии краёв, кэВ, по возрастанию канала.
en_mean = [393.31, 857.64, 1546.95, 4158.52]


def linear_model(B, x):
    k, b = B
    return k * x + b


def load_peaks(path):
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or payload.get("schema_version") != 2:
        raise ValueError("Нужен JSON schema_version=2 из spectra_processing.ipynb.")
    peaks = payload.get("peaks")
    if not isinstance(peaks, list) or len(peaks) != len(en_mean):
        raise ValueError(f"Для фиксированных энергий нужны ровно {len(en_mean)} выбранных края.")
    scales = []
    for peak in peaks:
        try:
            channel, error = float(peak["channel"]), float(peak["channel_std_error"])
            processing = peak["processing"]
            n_channels = processing["N_CHANNELS"]
            charge_scale = processing["charge_to_channel"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Некорректные channel, channel_std_error или параметры шкалы.") from exc
        if not isinstance(n_channels, int) or n_channels < 2:
            raise ValueError("N_CHANNELS должен быть целым числом >= 2.")
        if not np.isfinite(channel) or not 0 <= channel < n_channels:
            raise ValueError("Номер канала должен быть конечным и находиться в пределах шкалы.")
        if not np.isfinite(error) or error <= 0:
            raise ValueError("channel_std_error должна быть конечной и строго положительной для ODR.")
        if charge_scale is not None:
            try:
                q_min, q_max = float(charge_scale["Q_min"]), float(charge_scale["Q_max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Некорректные Q_min/Q_max.") from exc
            if not np.isfinite([q_min, q_max]).all() or q_max <= q_min:
                raise ValueError("Нужны конечные Q_max > Q_min.")
            charge_scale = {"Q_min": q_min, "Q_max": q_max}
        scales.append({"N_CHANNELS": n_channels, "charge_to_channel": charge_scale})
        peak["channel"], peak["channel_std_error"] = channel, error
    if any(scale != scales[0] for scale in scales[1:]):
        raise ValueError("Края используют разные шкалы N_CHANNELS/Q_min/Q_max.")
    peaks = sorted(peaks, key=lambda peak: peak["channel"])
    if len({peak["channel"] for peak in peaks}) != len(peaks):
        raise ValueError("Каналы трёх краёв должны различаться.")
    return peaks, scales[0]


def energy_calibration(ch, ch_err, E):
    """Исходный метод ODR; ошибки out.sd_beta соответствуют 1σ."""
    ch, ch_err, E = (np.asarray(values, dtype=float) for values in (ch, ch_err, E))
    if ch.ndim != 1 or ch.shape != ch_err.shape or ch.shape != E.shape or len(ch) < 3:
        raise ValueError("Нужны одинаковые одномерные массивы минимум из трёх точек.")
    if not all(np.isfinite(v).all() for v in (ch, ch_err, E)) or np.any(ch_err <= 0) or np.ptp(ch) == 0:
        raise ValueError("Некорректные каналы, энергии или ошибки.")
    k0 = np.ptp(E) / np.ptp(ch)
    b0 = E.mean() - k0 * ch.mean()
    out = odr.ODR(odr.RealData(ch, E, sx=ch_err), odr.Model(linear_model), beta0=[k0, b0]).run()
    if out.info not in (1, 2, 3):
        raise ValueError("ODR не сошёлся: " + "; ".join(out.stopreason))
    # cov_beta не масштабирована; согласуем её с sd_beta через res_var.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.odr.Output.html
    covariance = out.cov_beta * out.res_var
    if not all(np.isfinite(v).all() for v in (out.beta, out.sd_beta, covariance)):
        raise ValueError("ODR вернул неконечные коэффициенты или ошибки.")
    k, b = out.beta
    dk, db = out.sd_beta
    calibration = {
        "formula": "E_keV = k * channel + b", "energy_unit": "keV",
        "k": float(k), "b": float(b), "k_std_error": float(dk), "b_std_error": float(db),
        "uncertainty": "1_sigma", "covariance_order": ["k", "b"],
        "covariance": covariance.tolist(), "residual_variance": float(out.res_var),
        "odr_stop_reason": out.stopreason,
    }
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(ch, E, xerr=ch_err, fmt="o", color="#1f77b4", ecolor="gray", capsize=3,
                label="Калибровочные точки")
    ch_fit = np.linspace(ch.min() * 0.95, ch.max() * 1.05, 200)
    ax.plot(ch_fit, linear_model([k, b], ch_fit), color="#d62728", linewidth=2,
            label=f"E = k·ch + b\nk = {k:.5f} ± {dk:.5f}\nb = {b:.3f} ± {db:.3f}")
    ax.set(xlabel="Номер канала", ylabel="Энергия, кэВ", title="Энергетическая калибровка")
    ax.legend()
    fig.tight_layout()
    return fig, calibration


def calibrate_file(input_path):
    input_path = Path(input_path)
    peaks, scale = load_peaks(input_path)
    # The notebook's export filename is authoritative for the full detector/source
    # identifier (for example PSGN_9_207Bi). Do not split it on underscores:
    # underscores are part of the identifier.
    filename_match = re.fullmatch(
        r"compton_edges_(?P<source>.+)_\d{8}T\d{6}_\d+Z",
        input_path.stem,
    )
    source_names = {str(peak.get("source", "")).strip() for peak in peaks}
    embedded_source = next(iter(source_names)) if len(source_names) == 1 else ""
    source_name = filename_match.group("source") if filename_match else embedded_source
    if not source_name:
        raise ValueError("Не удалось определить имя источника из имени JSON или его содержимого.")
    source_filename = re.sub(r"[^A-Za-z0-9А-Яа-яЁё._-]+", "_", source_name).strip("._")
    if not source_filename:
        raise ValueError("Имя источника не подходит для имени выходного файла.")
    peak_mean = [peak["channel"] for peak in peaks]
    peak_mean_delta = [peak["channel_std_error"] for peak in peaks]
    print("Соответствие: каналы по возрастанию -> фиксированные энергии:")
    for peak, energy in zip(peaks, en_mean):
        print(f"  {peak['channel']:.6g} ± {peak['channel_std_error']:.6g} -> {energy} кэВ"
              f"  [{source_name}; {peak.get('peak_label', '')}]")
    fig, calibration = energy_calibration(peak_mean, peak_mean_delta, en_mean)
    result = {
        "schema_version": 1, "artifact_type": "energy_calibration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_peaks_json": str(input_path.resolve()), "method": "scipy.odr",
        "source": source_name, "source_filename": source_filename,
        "point_order": "ascending_channel", **calibration, **scale,
        "points": [{**peak, "energy_keV": energy} for peak, energy in zip(peaks, en_mean)],
    }
    if scale["charge_to_channel"] is None:
        print("Q_min/Q_max неизвестны: калибровка применима к каналам. Для интегралов нужно согласовать шкалу заряда.")
    output_path = input_path.parent / ("energy_calibration_" + source_filename + "_" +
                                       datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"k = {result['k']:.6g} ± {result['k_std_error']:.6g} кэВ/канал (1 sigma)")
    print(f"b = {result['b']:.6g} ± {result['b_std_error']:.6g} кэВ (1 sigma)")
    print("Калибровка сохранена:", output_path.resolve())
    return fig, output_path, result


def main():
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    try:
        selected = filedialog.askopenfilename(parent=root, title="Выберите JSON с тремя краями Комптона",
                                              filetypes=[("JSON", "*.json")])
    finally:
        root.destroy()
    if not selected:
        print("Выбор файла отменён.")
        return
    try:
        calibrate_file(selected)
    except (ValueError, OSError) as exc:
        print(f"Ошибка калибровки: {exc}")
        return
    plt.show()


if __name__ == "__main__":
    main()
