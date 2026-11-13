from tkinter import filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.stats import t

'''
выставляемые параметры - подбирай для конкретного набора данных
'''
polarity = False  # полярность True - положительная, False - отрицательная
peak_width = 120  # +- ширина пика psd в каналах (всего 1000)
# нужно для поиска второго пика на гистограмме - правь если плохо их обнаруживает

baseline_points = 20  # число первых точек в сигнале для вычисления baseline - сейчас не используетс, определяем автоматичекси

# long_window = 600 # ширина длинного окна (нс)
# short_window = 60 # ширина короткого окна (нс)

num_signals = 0  # число сигналов (строк) для чтения из файла. Поставить 0, если читаем все

amp_range = [[0, 250], [250, 400], [400, 500], [500, 1500], [1500, 3000], [3000, 7000], [7000, 8500]]
long_windows = np.array([500, 600, 700, 900, 900, 900, 900])
short_windows = np.array([100, 100, 100, 120, 140, 160, 200])

amplitude_low_threshold = 50  # нижний порог амплитуды у.е. Поставить 0 если не используем
amplitude_high_threshold = 100  # верхний порог  у.е. Поставить 0 если не используем

alpha = 0.05  # доверительный интервал - для погрешности FOM


def find_psd_bimodal_peaks(psd_data):
    """
    Строит гистограмму PSD (bins=1000) и находит значения двух максимумов
    и минимума между ними. С проверкой на пустой срез.
    """
    hist, bin_edges = np.histogram(psd_data, bins=1000)

    # Первый пик
    hist_peak = np.max(hist)
    left_peak_idx = np.argmax(hist)
    left_peak_val = (bin_edges[left_peak_idx] + bin_edges[left_peak_idx + 1]) / 2

    # Второй пик (исключая окрестность первого)
    mask = np.ones_like(hist, dtype=bool)
    exclude_left = max(0, left_peak_idx - peak_width)
    exclude_right = min(len(hist), left_peak_idx + peak_width)
    mask[exclude_left:exclude_right] = False

    right_peak_idx = np.argmax(mask * hist)
    right_peak_val = (bin_edges[right_peak_idx] + bin_edges[right_peak_idx + 1]) / 2

    # ПРОВЕРКА: если второй пик левее первого, меняем местами
    if right_peak_idx <= left_peak_idx:
        left_peak_idx, right_peak_idx = right_peak_idx, left_peak_idx
        left_peak_val, right_peak_val = right_peak_val, left_peak_val

    # Минимум между ними
    hist_between = hist[left_peak_idx:right_peak_idx + 1]
    valley_idx = np.argmin(hist_between) + left_peak_idx
    valley_val = (bin_edges[valley_idx] + bin_edges[valley_idx + 1]) / 2

    return left_peak_val, valley_val, right_peak_val, hist_peak


def gaussian(x, amplitude, mean, stddev):
    """Одна гауссиана"""
    return amplitude * np.exp(-(x - mean) ** 2 / (2 * stddev ** 2))


def double_gaussian(x, a1, mu1, sigma1, a2, mu2, sigma2):
    """Сумма двух гауссиан"""
    return gaussian(x, a1, mu1, sigma1) + gaussian(x, a2, mu2, sigma2)


def fit_psd_histogram(PSD, left_val, valley_val, right_val, hist_peak, bins=1000):
    """
    Аппроксимирует гистограмму PSD двумя гауссианами.

    Returns: параметры [a1, mu1, sigma1, a2, mu2, sigma2]
    """
    # Строим гистограмму
    hist, bin_edges = np.histogram(PSD, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Начальные параметры из найденных центроид
    p0 = [
        hist_peak, left_val, 0.01,  # левый пик: амплитуда, центр, ширина
        hist_peak, right_val, 0.01  # правый пик (чуть меньше)
    ]

    # Подгонка
    popt, pcov = curve_fit(double_gaussian, bin_centers, hist, p0=p0,
                           bounds=([0, left_val * 0.8, 0, 0, right_val * 0.8, 0],
                                   [hist_peak, left_val * 1.2, 1, hist_peak, right_val * 1.2, 1]))
    dof = len(bin_centers)  # число степеней свободы для аппроксимации
    return popt, bin_centers, hist, pcov, dof


file = filedialog.askopenfilename(title='Choose file to read', filetypes=[('CSV File', '*.csv')])
data = pd.read_csv(file, header=None, sep=';', skiprows=1, nrows=1)

num_last_column = data.shape[1]
columns = list(range(7, num_last_column))

if num_signals == 0:
    df = pd.read_csv(file, header=None, sep=';', usecols=columns, skiprows=1)
else:
    df = pd.read_csv(file, header=None, sep=';', usecols=columns, skiprows=1, nrows=num_signals)

print('\nвсего прочитано сигналов: ', df.shape[0])
print('длина одного сигнала (точек): ', num_last_column - 7, '\n')

signals_array = df.values  # массив с сигналами как в экселе

first_signal = signals_array[0]
first_signal = gaussian_filter1d(first_signal, sigma=3)
signal_deriv = np.diff(first_signal)
signal_deriv = gaussian_filter1d(signal_deriv, sigma=3)

'''
growth_start_idx - индекс, с которого начинается полезный сигнал
'''
# проверяем полярность сигнала
if polarity:
    growth_start_idx = np.argmax(signal_deriv > 0)
    means = np.mean(signals_array[:, :growth_start_idx - 5], axis=1)  # средние по первым 20 точкам для каждого сигнала
    print('для расчета baseline взято', growth_start_idx - 5, 'первых точек')
    print('baseline для первых трех сигналов', means[:3])
    signals_array = signals_array - means[:, np.newaxis]
else:
    growth_start_idx = np.argmax(signal_deriv < 0)
    means = np.mean(signals_array[:, :growth_start_idx - 5], axis=1)  # средние по первым 20 точкам для каждого сигнала
    print('для расчета baseline взято', growth_start_idx - 5, 'первых точек')
    print('baseline для первых трех сигналов', means[:3])
    signals_array = 2 * means[:, np.newaxis] - signals_array  # симметризация относительно mean
    signals_array = signals_array - means[:, np.newaxis]

plt.figure(figsize=(12, 6))
plt.plot(signals_array[0], 'b-', linewidth=2, label='Сигнал')
plt.plot(signal_deriv, 'r-', linewidth=2, label='Производная')
plt.vlines(growth_start_idx, plt.ylim()[0], plt.ylim()[1],
           color='green', linestyle='--', linewidth=2, label=f'Минимум deriv (t={growth_start_idx})')
plt.xlabel('Время (образцы)')
plt.ylabel('Значение')
plt.title('Первый сигнал и его производная')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

signals_array[signals_array < 0] = 0  # избавляемся от отрицательных амплитуд
amplitudes = np.max(signals_array, axis=1)


def smart_window(signals_array, amplitudes, amp_range, long_window, short_window):
    amplitude_low_threshold, amplitude_high_threshold = amp_range

    if amplitude_high_threshold != 0:
        mask = (amplitudes > amplitude_low_threshold) & (amplitudes < amplitude_high_threshold)
    else:
        mask = (amplitudes > amplitude_low_threshold)

    # Фильтруем сигналы и амплитуды
    signals_array = signals_array[mask]
    amplitudes = amplitudes[mask]  # соответствующие амплитуды
    max_indices = np.argmax(signals_array, axis=1)

    cumsum_from_end = np.cumsum(signals_array[:, ::-1], axis=1)[:, ::-1]
    cumsum_fwd = np.cumsum(signals_array, axis=1)

    short_window = int(short_window / 2)
    long_window = int(long_window / 2)

    """end_indices = np.minimum(max_indices + short_window, signals_array.shape[1])
    row_idx = np.arange(signals_array.shape[0])
    Q_long = cumsum_from_end[np.arange(signals_array.shape[0]), max_indices]
    Q_short = (cumsum_fwd[row_idx, end_indices - 1] -
    np.where(max_indices > 0, cumsum_fwd[row_idx, max_indices - 1], 0))"""

    """
    в данном случае мы интегрируем с индекса, определенного только для первого сигнала.
    можно докрутить и сделать так, чтобы для каждого сигнала этот индекс определялся отдельно.
    но пока и так ок работает, так что это выглядит лишним.
    """
    Q_long = np.sum(signals_array[:, growth_start_idx + 5:growth_start_idx + 5 + long_window], axis=1)
    Q_short = np.sum(signals_array[:, growth_start_idx + 5:growth_start_idx + 5 + short_window], axis=1)

    PSD = Q_short / Q_long

    left_val, valley_val, right_val, hist_peak = find_psd_bimodal_peaks(PSD)

    # Булевы маски по PSD (индексы совпадают с signals_array)
    mask_low = PSD < valley_val
    mask_high = PSD >= valley_val

    # Разделение signals_array по PSD
    signals_low = signals_array[mask_low]
    signals_high = signals_array[mask_high]

    left_indices = np.abs(PSD - left_val).argmin()  # ближайший к left_val
    right_indices = np.abs(PSD - right_val).argmin()  # ближайший к right_val

    """left_indices = np.abs(PSD - 0.5).argmin()   # ближайший к left_val
    right_indices = np.abs(PSD - 0.8).argmin() # ближайший к right_val"""

    # Извлекаем соответствующие сигналы
    signal_left_peak = signals_array[left_indices]
    signal_right_peak = signals_array[right_indices]
    signal_left_peak_norm = signals_array[left_indices] / np.max(np.abs(signals_array[left_indices]))
    signal_right_peak_norm = signals_array[right_indices] / np.max(np.abs(signals_array[right_indices]))

    print('параметры PSD для initial guess:')
    print(f"PSD левого пика: {PSD[left_indices]:.4f} (истинное: {left_val:.4f})")
    print(f"PSD правого пика: {PSD[right_indices]:.4f} (истинное: {right_val:.4f})")
    print(f"локальный минимум PSD: {valley_val:.4f}", '\n')

    print(f"Низкий PSD: {len(signals_low)} сигналов")
    print(f"Высокий PSD: {len(signals_high)} сигналов", '\n')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(signal_left_peak_norm, 'b-', label=f'Левый пик (PSD={PSD[left_indices]:.3f})')
    ax1.plot(signal_right_peak_norm, 'r-', label=f'Правый пик (PSD={PSD[right_indices]:.3f})')
    ax1.vlines(growth_start_idx + 5, 0, 1, color='green', linestyle='-', linewidth=2, label='левая граница')
    ax1.vlines(growth_start_idx + 5 + long_window, 0, 1, color='orange', linestyle='-', linewidth=2,
               label='правая граница')
    ax1.vlines(growth_start_idx + 5 + short_window, 0, 1, color='purple', linestyle='-', linewidth=2,
               label='короткое окно')
    ax1.legend()

    ax2.plot(signal_left_peak, 'b-', label=f'Левый пик (PSD={PSD[left_indices]:.3f})')
    ax2.plot(signal_right_peak, 'r-', label=f'Правый пик (PSD={PSD[right_indices]:.3f})')
    ax2.legend()

    plt.show()

    popt, x_fit, hist, pcov, dof = fit_psd_histogram(PSD, left_val, valley_val, right_val, hist_peak)

    t_std = t.ppf(1 - alpha / 2, df=dof)  # квантиль распредедения стьюдента

    # Расшифровка параметров
    a1, mu1, sigma1, a2, mu2, sigma2 = popt
    errors = np.sqrt(np.diag(pcov)) * t_std
    a1_err, mu1_err, sigma1_err, a2_err, mu2_err, sigma2_err = errors
    print(errors)
    FOM = (mu2 - mu1) / (2.36 * (sigma1 + sigma2))

    FOM_err = np.sqrt((mu2_err * 1 / (2.36 * (sigma1 + sigma2))) ** 2 +
                      (sigma2_err / 2.36 * (mu2 - mu1) / (sigma1 + sigma2) ** 2) ** 2 +
                      (mu1_err * 1 / (2.36 * (sigma1 + sigma2))) ** 2 +
                      (sigma1_err / 2.36 * (mu2 - mu1) / (sigma2 + sigma1) ** 2) ** 2)

    print(f"параметры PSD гистограммы после аппроксимации", '\n')
    print(f"Левый пик: A={a1:.3f}, μ={mu1:.4f}, σ={sigma1:.3f}")
    print(f"Правый пик: A={a2:.3f}, μ={mu2:.4f}, σ={sigma2:.3f}\n")
    print(f"FOM = {FOM:.3f} +- {FOM_err:.3f}\n")
    psd_border = 1 / 2 * (mu2 - mu1) + mu1
    print(
        f"граница разделения PSD (1/2 μ)  {psd_border:.5f} +- {np.sqrt((3 / 2 * mu1_err) ** 2 + (1 / 2 * mu2_err) ** 2):.5f}")

    # График с аппроксимацией
    plt.figure(figsize=(10, 6))
    plt.hist(PSD, bins=1000, alpha=0.6, label='Исходные данные', color='gray')

    x_smooth = np.linspace(min(x_fit), max(x_fit), 1000)
    fit_curve = double_gaussian(x_smooth, *popt)
    plt.plot(x_smooth, fit_curve, 'r-', linewidth=3, label='Двойная гауссиана')

    # Отдельно пики
    plt.plot(x_smooth, gaussian(x_smooth, a1, mu1, sigma1), 'b--', label=f'Левый пик (μ={mu1:.3f})')
    plt.plot(x_smooth, gaussian(x_smooth, a2, mu2, sigma2), 'g--', label=f'Правый пик (μ={mu2:.3f})')
    plt.vlines(valley_val, 0, hist_peak / 2, color='black', linestyle='-', linewidth=2, label='локальный минимум PSD')
    plt.vlines(psd_border, 0, hist_peak / 2, color='orchid', linestyle='-', linewidth=2, label='граница PSD')
    plt.xlabel('PSD')
    plt.ylabel('Плотность')
    plt.title('Гистограмма PSD')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    Amp_psd = np.vstack([amplitudes, PSD])
    z = gaussian_kde(Amp_psd)(Amp_psd)

    # Нормируем к 1 для наглядности
    z_normalized = z / z.max()

    plt.scatter(amplitudes, PSD, c=z_normalized, s=5, alpha=0.7,
                cmap='viridis', vmin=0, vmax=1)
    plt.grid(True)
    cbar = plt.colorbar()
    cbar.set_label('Плотность точек (% от max)')

    plt.show()

    return

for i in range(0, len(short_windows)):
    smart_window(signals_array, amplitudes, amp_range[i], long_windows[i], short_windows[i])