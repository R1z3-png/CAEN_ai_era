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
        raise ValueError(f"Для заданных энергий нужны ровно {len(en_mean)} выбранных края.")
    scales = []
    for peak in peaks:
        try:
            channel, error = float(peak["channel"]), float(peak["channel_std_error"])
            processing = peak["processing"]
            n_channels = processing["N_CHANNELS"]
            charge_scale = processing["charge_to_channel"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Некорректные channel, channel_std_error или параметры шкалы; корректный χ² не определён.") from exc
        if isinstance(n_channels, bool) or not isinstance(n_channels, int) or n_channels < 2:
            raise ValueError("N_CHANNELS должен быть целым числом >= 2.")
        if not np.isfinite(channel) or not 0 <= channel < n_channels:
            raise ValueError("Номер канала должен быть конечным и находиться в пределах шкалы.")
        if not np.isfinite(error) or error <= 0:
            raise ValueError("channel_std_error должна быть конечной и строго положительной; корректный χ² не определён.")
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
        raise ValueError("Каналы выбранных краёв должны различаться.")
    return peaks, scales[0]


def energy_calibration(ch, ch_err, E, ax=None, label="Калибровка", color="#1f77b4"):
    """Взвешенный МНК по каналам при точных энергиях; ошибки параметров 1σ."""
    ch, ch_err, E = (np.asarray(values, dtype=float) for values in (ch, ch_err, E))
    if ch.ndim != 1 or ch.shape != ch_err.shape or ch.shape != E.shape or len(ch) < 3:
        raise ValueError("Нужны одинаковые одномерные массивы минимум из трёх точек.")
    if not all(np.isfinite(v).all() for v in (ch, ch_err, E)) or np.any(ch_err <= 0) or np.ptp(ch) == 0:
        raise ValueError("Некорректные каналы, энергии или ошибки; корректный χ² не определён.")
    k0 = np.ptp(E) / np.ptp(ch)
    b0 = E.mean() - k0 * ch.mean()
    inverse_model = odr.Model(lambda beta, energy: (energy - beta[1]) / beta[0])
    fit = odr.ODR(odr.RealData(E, ch, sy=ch_err), inverse_model, beta0=[k0, b0])
    fit.set_job(fit_type=2)
    out = fit.run()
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
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        chi2 = float(np.sum(((ch - (E - b) / k) / ch_err) ** 2)) if k != 0 else float("nan")
    ndof = len(ch) - 2
    valid = np.isfinite(chi2)
    calibration.update({
        "chi2": chi2 if valid else None, "ndof": ndof,
        "chi2_reduced": chi2 / ndof if valid else None,
        "chi2_status": "defined" if valid else "undefined",
        "chi2_reason": None if valid else "Вырожденная прямая или неконечные остатки",
        "chi2_method": "sum(((channel_i - (E_i - b) / k) / channel_std_error_i) ** 2); fixed energies; original 1-sigma errors",
    })
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 8))
    else:
        fig = ax.figure
    ax.errorbar(ch, E, xerr=ch_err, fmt="o", color=color, ecolor=color, capsize=3)
    ch_fit = np.linspace(ch.min() * 0.95, ch.max() * 1.05, 200)
    ax.plot(ch_fit, linear_model([k, b], ch_fit), color=color, linewidth=2,
            label=label)
    ax.set_xlabel("Номер канала края комптоновского рассеяния", fontsize=16)
    ax.set_ylabel("Энергия края комптоновского рассеяния, кэВ", fontsize=16)
    ax.set_title("Энергетическая калибровка", fontsize=18)
    ax.tick_params(axis="both", labelsize=14)
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.5)
    ax.legend(fontsize=14)
    fig.tight_layout()
    return fig, calibration


def calibrate_file(input_path, detector=None, confirm_source=None, ax=None, color="#1f77b4"):
    input_path = Path(input_path)
    peaks, scale = load_peaks(input_path)
    with input_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)

    def identity(field, allow_multiple=False):
        values = {str(record[field]).strip()
                  for record in [metadata, *peaks, *(peak["processing"] for peak in peaks)]
                  if record.get(field) is not None and str(record[field]).strip()}
        if len(values) > 1 and not allow_multiple:
            raise ValueError(f"В JSON смешаны значения {field}: {sorted(values)}")
        if allow_multiple:
            return sorted(values)
        return next(iter(values), None)

    declared_detector = identity("detector")
    if detector and declared_detector and detector.strip() != declared_detector:
        raise ValueError("Указанный детектор противоречит JSON.")
    detector = declared_detector or (detector.strip() if detector else None)
    if not detector:
        raise ValueError("В старом JSON отсутствует detector: укажите его явно.")
    sources = identity("source", allow_multiple=True)
    if not sources:
        raise ValueError("В JSON необходимо явно указать source.")
    declared_source = " + ".join(sources)
    measurement_ids = (identity("measurement_id", allow_multiple=True)
                       or identity("input_path", allow_multiple=True)
                       or [str(input_path.resolve())])
    measurement_id = measurement_ids[0] if len(measurement_ids) == 1 else str(input_path.resolve())
    if confirm_source is None or not confirm_source(input_path, detector, declared_source, peaks):
        raise ValueError("Не подтверждено соответствие выбранных краёв энергиям en_mean.")
    # The notebook's export filename is authoritative for the full detector/source
    # identifier (for example PSGN_9_207Bi). Do not split it on underscores:
    # underscores are part of the identifier.
    filename_match = re.fullmatch(
        r"compton_edges_(?P<source>.+)_\d{8}T\d{6}_\d+Z",
        input_path.stem,
    )
    source_name = (filename_match.group("source") if filename_match and len(sources) == 1
                   else declared_source)
    if not source_name:
        raise ValueError("Не удалось определить имя источника из имени JSON или его содержимого.")
    source_filename = re.sub(r"[^A-Za-z0-9А-Яа-яЁё._-]+", "_", source_name).strip("._")
    if not source_filename:
        raise ValueError("Имя источника не подходит для имени выходного файла.")
    detector_filename = re.sub(r"[^A-Za-z0-9А-Яа-яЁё._-]+", "_", detector).strip("._")
    if not detector_filename:
        raise ValueError("Название детектора не подходит для имени выходного файла.")
    peak_mean = [peak["channel"] for peak in peaks]
    peak_mean_delta = [peak["channel_std_error"] for peak in peaks]
    print(f"\nВходной JSON: {input_path.resolve()}")
    print(f"Детектор: {detector}; источники: {declared_source}")
    print("Соответствие: каналы по возрастанию -> фиксированные энергии:")
    for peak, energy in zip(peaks, en_mean):
        print(f"  {peak['channel']:.6g} ± {peak['channel_std_error']:.6g} -> {energy} кэВ"
              f"  [{peak.get('source', declared_source)}; {peak.get('peak_label', '')}]")
    fig, calibration = energy_calibration(
        peak_mean, peak_mean_delta, en_mean, ax=ax, color=color,
        label=f"{detector}; {declared_source}")
    result = {
        "schema_version": 1, "artifact_type": "energy_calibration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_peaks_json": str(input_path.resolve()),
        "method": "scipy.odr: weighted least squares in channel; fixed energies",
        "detector": detector, "measurement_id": measurement_id,
        "sources": sources, "measurement_ids": measurement_ids,
        "declared_source": declared_source, "energy_assignment_confirmed": True,
        "source": source_name, "source_filename": source_filename,
        "point_order": "ascending_channel", **calibration, **scale,
        "points": [{**peak, "energy_keV": energy} for peak, energy in zip(peaks, en_mean)],
    }
    if scale["charge_to_channel"] is None:
        print("Q_min/Q_max неизвестны: калибровка применима к каналам. Для интегралов нужно согласовать шкалу заряда.")
    output_path = input_path.parent / ("energy_calibration_" + detector_filename + "_" + source_filename + "_" +
                                       datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"k = {result['k']:.6g} ± {result['k_std_error']:.6g} кэВ/канал (1 sigma)")
    print(f"b = {result['b']:.6g} ± {result['b_std_error']:.6g} кэВ (1 sigma)")
    if result["chi2_status"] == "defined":
        print(f"χ² = {result['chi2']:.6g}; ndof = {result['ndof']}; "
              f"χ²/ndof = {result['chi2_reduced']:.6g}")
    else:
        print(f"χ² не определён: {result['chi2_reason']}; ndof = {result['ndof']}")
    print("Калибровка сохранена:", output_path.resolve())
    return fig, output_path, result


def main():
    from tkinter import Tk, filedialog, messagebox, simpledialog
    root = Tk()
    root.withdraw()
    fig, ax = plt.subplots(figsize=(12, 8))
    completed = 0
    try:
        selected = filedialog.askopenfilenames(
            parent=root, title="Выберите JSON с калибровочными краями", filetypes=[("JSON", "*.json")])
        if not selected:
            return

        def confirm_source(path, detector, source, peaks):
            channels = ", ".join(f"{peak['channel']:.6g}" for peak in peaks)
            return messagebox.askyesno(
                parent=root, title="Проверка калибровочных точек",
                message=(f"{path.name}\nДетектор: {detector}\nИсточник: {source}\n"
                         f"Каналы по возрастанию: {channels}\n"
                         f"Подтверждаете соответствие энергиям en_mean {en_mean} кэВ?"))

        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for index, path in enumerate(dict.fromkeys(selected)):
            try:
                with Path(path).open(encoding="utf-8") as stream:
                    payload = json.load(stream)
                records = [payload, *payload.get("peaks", [])] if isinstance(payload, dict) else []
                records += [record.get("processing", {}) for record in records.copy() if isinstance(record, dict)]
                has_detector = any(isinstance(record, dict) and str(record.get("detector") or "").strip()
                                   for record in records)
                detector = None
                if not has_detector:
                    detector = simpledialog.askstring(
                        parent=root, title="Детектор", prompt=f"Введите название детектора для {Path(path).name}:")
                    if not detector or not detector.strip():
                        print(f"Пропущен {path}: детектор не указан.")
                        continue
                calibrate_file(path, detector=detector, confirm_source=confirm_source,
                               ax=ax, color=colors[index % len(colors)])
                completed += 1
            except (ValueError, OSError, TypeError, AttributeError) as exc:
                print(f"Ошибка калибровки {path}: {exc}")
    finally:
        root.destroy()
        if not completed:
            plt.close(fig)
    if completed:
        plt.show()


if __name__ == "__main__":
    main()
