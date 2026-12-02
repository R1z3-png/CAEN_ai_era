"""Время спада первых 1000 neutron/gamma-сигналов из CSV preprocessing.

Запуск без аргументов: два диалога выбора CSV и ввод шага времени в нс.
CLI: python decay_time_comparison.py --neutrons n.csv --gammas g.csv --dt-ns 2

CSV: разделитель ';', без заголовка, строка = событие. По умолчанию
последние два столбца (энергия, PSD) исключаются, как в экспорте
classic_2_window. Для CSV только с отсчётами задайте --metadata-columns 0.
Сигналы уже должны иметь вычтенный baseline и положительную полярность.
Для расчёта дополнительная фильтрация, нормировка и обрезка не выполняются.
После отчёта показывается пара сигналов в общих осях: время в нс,
амплитуда каждого сигнала нормирована на собственный максимум.
Индекс пары задаётся через --pair-index (с нуля, одинаковый для обоих
файлов) либо вводится перед построением. Пустой ввод — автоматический выбор.

Для каждого события tau = t(Amax/e) - t(Amax): первое пересечение после
глобального максимума, линейная интерполяция между соседними отсчётами.
95% ДИ среднего: mean +/- t(0.975, n-1) * s / sqrt(n), s с ddof=1.
Это статистический интервал среднего, без систематики шага времени,
baseline и шума измерения. Среднее считается по индивидуальным tau,
а не по усреднённой форме. Непригодные события учитываются отдельно;
они не заменяются следующими строками за пределами первых 1000.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


SAMPLE_SIZE = 1000


def load_signals(path, metadata_columns=2):
    """Прочитать первые 1000 строк в формате preprocessing.load_bin_df."""
    if metadata_columns < 0:
        raise ValueError("Число служебных столбцов должно быть неотрицательным.")
    frame = pd.read_csv(path, sep=";", header=None, nrows=SAMPLE_SIZE,
                        skip_blank_lines=False)
    sample_count = frame.shape[1] - metadata_columns
    if sample_count < 2:
        raise ValueError(f"{path}: после исключения служебных столбцов нужно >= 2 отсчётов.")
    # Только waveform: большие значения энергии не должны стать максимумом.
    return frame.iloc[:, :sample_count].to_numpy(dtype=float)


def decay_time(signal, dt_ns):
    """Вернуть (tau в нс, None) либо (None, причина исключения)."""
    if not np.isfinite(dt_ns) or dt_ns <= 0:
        raise ValueError("Шаг времени должен быть конечным положительным числом.")
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or signal.size < 2:
        return None, "меньше двух отсчётов"
    if not np.isfinite(signal).all():
        return None, "NaN/inf в сигнале"
    peak_idx = int(np.argmax(signal))
    peak = signal[peak_idx]
    if peak <= 0:
        return None, "нет положительного максимума"
    target = peak / np.e
    crossings = np.flatnonzero(signal[peak_idx + 1:] <= target)
    if not crossings.size:
        return None, "уровень Amax/e не достигнут до конца записи"
    right = peak_idx + 1 + int(crossings[0])
    left = right - 1
    fraction = (signal[left] - target) / (signal[left] - signal[right])
    tau = ((left - peak_idx) + fraction) * dt_ns
    return float(tau), None


def analyze_signals(signals, dt_ns):
    """Статистика индивидуальных времён спада и причины исключений."""
    if not np.isfinite(dt_ns) or dt_ns <= 0:
        raise ValueError("Шаг времени должен быть конечным положительным числом.")
    times = []
    rejected = Counter()
    for signal in signals:
        tau, reason = decay_time(signal, dt_ns)
        if reason is None:
            times.append(tau)
        else:
            rejected[reason] += 1
    values = np.asarray(times, dtype=float)
    n = len(values)
    mean = float(values.mean()) if n else None
    std = float(values.std(ddof=1)) if n >= 2 else None
    half_width = float(t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n >= 2 else None
    return {"count": n, "mean_ns": mean, "std_ns": std,
            "ci95_half_width_ns": half_width, "rejected": rejected}


def print_report(label, path, signals, result):
    print(f"\n{label}: {Path(path).resolve()}")
    print(f"Выбрано первых строк: {len(signals)} из запрошенных {SAMPLE_SIZE}; "
          f"пригодно: {result['count']}; исключено: {sum(result['rejected'].values())}")
    if len(signals) < SAMPLE_SIZE:
        print("В файле меньше 1000 строк: использованы все имеющиеся строки.")
    for reason, count in result["rejected"].items():
        print(f"  Исключено ({reason}): {count}")
    if result["mean_ns"] is None:
        print("Среднее время спада не определено: нет пригодных сигналов.")
    elif result["count"] < 2:
        print(f"Среднее время спада: {result['mean_ns']:.6g} нс; "
              "СКО и 95% ДИ не определены: нужен минимум 2 сигнала.")
    else:
        mean, error = result["mean_ns"], result["ci95_half_width_ns"]
        print(f"Среднее время спада: {mean:.6g} ± {error:.6g} нс (95% ДИ среднего)")
        print(f"95% ДИ: [{mean - error:.6g}; {mean + error:.6g}] нс")
        print(f"Выборочное СКО времён спада: {result['std_ns']:.6g} нс")
    if result["rejected"]:
        print("Среднее относится только к пригодным сигналам; исключения могут смещать оценку.")


def choose_file(title):
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(parent=root, title=title,
                                          filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")])
    finally:
        root.destroy()
    if not path:
        raise ValueError("Выбор файла отменён.")
    return path


def plot_signal_pair(neutron_signals, gamma_signals, dt_ns, pair_index=None):
    """Выбранная пара или первые пригодные сигналы, без сдвига по времени."""
    import matplotlib.pyplot as plt

    selected = []
    for label, signals in [("Нейтрон", neutron_signals), ("Гамма-квант", gamma_signals)]:
        if pair_index is not None:
            if not 0 <= pair_index < len(signals):
                raise ValueError(f"{label}: индекс пары {pair_index} вне диапазона "
                                 f"0..{len(signals) - 1}.")
            signal = signals[pair_index]
            if not np.isfinite(signal).all() or np.max(signal) <= 0:
                raise ValueError(f"{label}: сигнал с индексом {pair_index} содержит NaN/inf "
                                 "или не имеет положительного максимума.")
            selected.append((label, pair_index, signal))
            continue
        for row_idx, signal in enumerate(signals):
            if np.isfinite(signal).all() and np.max(signal) > 0:
                selected.append((label, row_idx, signal))
                break
        else:
            print(f"График пары не построен: нет пригодного для отображения сигнала ({label}).")
            return

    fig, ax = plt.subplots(figsize=(10, 6))
    for (label, row_idx, signal), color in zip(selected, ("blue", "red")):
        time_ns = np.arange(signal.size) * dt_ns
        ax.plot(time_ns, signal / np.max(signal), label=label, color=color)
        print(f"График: {label}, индекс {row_idx}, строка CSV {row_idx + 1}.")
    ax.set_xlabel("Время, нс", fontsize=18)
    ax.set_ylabel("Нормированная амплитуда, A / Amax", fontsize=18)
    ax.set_title("Профили нейтронного и гамма-сигналов", fontsize=20)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=16)
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--neutrons", type=Path, help="CSV нейтронных сигналов")
    parser.add_argument("--gammas", type=Path, help="CSV гамма-сигналов")
    parser.add_argument("--dt-ns", type=float, help="Шаг между отсчётами в нс (явно для обоих файлов)")
    parser.add_argument("--pair-index", type=int,
                        help="Индекс сигнала в обоих файлах, с нуля; иначе запросить ввод")
    parser.add_argument("--metadata-columns", type=int, choices=(0, 2), default=2,
                        help="Число последних служебных столбцов: 2 (энергия, PSD) или 0")
    args = parser.parse_args()
    try:
        dt_ns = args.dt_ns
        if dt_ns is None:
            dt_ns = float(input("Шаг между отсчётами обоих файлов, нс: ").replace(",", "."))
        if not np.isfinite(dt_ns) or dt_ns <= 0:
            raise ValueError("Шаг времени должен быть конечным положительным числом.")
        neutron_path = args.neutrons or choose_file("Выберите CSV нейтронных сигналов")
        gamma_path = args.gammas or choose_file("Выберите CSV гамма-сигналов")
        if Path(neutron_path).resolve() == Path(gamma_path).resolve():
            raise ValueError("Для нейтронов и гамма-квантов выберите разные файлы.")
        # Прочитать оба файла до вывода результатов, чтобы ошибки формата были явными.
        neutron_signals = load_signals(neutron_path, args.metadata_columns)
        gamma_signals = load_signals(gamma_path, args.metadata_columns)
        print(f"Шаг времени: {dt_ns:g} нс; служебных столбцов в конце: {args.metadata_columns}.")
        print("Вход: положительные сигналы с уже вычтенным baseline; без дополнительного сглаживания.")
        for label, path, signals in [("Нейтроны", neutron_path, neutron_signals),
                                     ("Гамма-кванты", gamma_path, gamma_signals)]:
            print_report(label, path, signals, analyze_signals(signals, dt_ns))
        pair_index = args.pair_index
        if pair_index is None:
            index_text = input("Индекс пары для графика (с нуля; Enter — автоматический выбор): ").strip()
            if index_text:
                pair_index = int(index_text)
        plot_signal_pair(neutron_signals, gamma_signals, dt_ns, pair_index)
    except (ValueError, OSError, pd.errors.ParserError, EOFError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
