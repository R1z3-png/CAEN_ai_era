from tkinter import filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.stats import t
from scipy.signal import find_peaks, savgol_filter
import os
from mpl_toolkits.axes_grid1 import make_axes_locatable

########################################################################################
'''
выставляемые параметры - подбирай для конкретного набора данных
'''

polarity = False # полярность True - положительная, False - отрицательная
fix_window = True # если не хотим перебирать все окна
peak_width = 80 # +- ширина пика psd в каналах (всего 1000)
                # нужно для поиска второго пика на гистограмме - правь если плохо их обнаруживает

baseline_points = 20 # число первых точек в сигнале для вычисления baseline - сейчас не используетс, определяем автоматичекси

num_signals = 0 # число сигналов (строк) для чтения из файла. Поставить 0, если читаем все

amplitude_low_threshold = 0 # нижний порог амплитуды у.е. Поставить 0 если не используем
amplitude_high_threshold = 0 # верхний порог  у.е. Поставить 0 если не используем

alpha = 0.05 # доверительный интервал - для погрешности FOM

### МИНИМАЛЬНЫЕ ЗНАЧЕНИЯ ОКОН - С НИХ НАЧИНАЕМ ИНТЕГРИРОВАТЬ ###

long_window_min = 800 # ширина длинного окна (нс)
short_window_min = 100 # ширина короткого окна (нс)

short_window_max = 0 # ширина короткого окна (нс)

### если используем фиксированные окна ###

short_window_fix = 118
long_window_fix = 910

### Энергетическая калбровка ###

Q_min = 2174 # минимальное значение интегрального заряда
Q_max = 640_000 # максимальное значение интегрального заряда
N_CHANNELS = 2048 # число каналов спектрометра, выставленное при калибровке

# коэф-ты калибровочной кривой
koeff_k = 3.79
koeff_b = 133
Q_long_threshold_low = 0 # порог мин. амплитуды (в э.э. кэВ)
Q_long_threshold_high = 10000 # порог макс. амплитуды (в э.э. кэВ)
### !!!! Q_long_threshold должен быть больше koeff_b !!! ###

########################################################################################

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
    
    # Строим гистограмму
    hist, bin_edges = np.histogram(PSD, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Начальные параметры из найденных центроид
    p0 = [
        hist_peak , left_val, 0.01,  # левый пик: амплитуда, центр, ширина
        hist_peak, right_val, 0.01  # правый пик (чуть меньше)
    ]
    print('параметры p0 для initial guess:', p0)
    # Подгонка
    popt, pcov = curve_fit(double_gaussian, bin_centers, hist, p0=p0, bounds=([0, left_val*0.8, 0, 0, right_val*0.8, 0],
                                                                            [hist_peak, left_val*1.2, 1, hist_peak, right_val*1.2, 1]))
    dof = len(bin_centers) # число степеней свободы для аппроксимации
    return popt, bin_centers, hist, pcov, dof

"""аппроксимация по краю распределения"""
"""def fit_psd_histogram(PSD, left_val, valley_val, right_val, hist_peak, bins=1000):

    hist, bin_edges = np.histogram(PSD, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Индексы максимумов, ближайших к left_val и right_val
    left_idx = np.argmin(np.abs(bin_centers - left_val))
    right_idx = np.argmin(np.abs(bin_centers - right_val))

    if left_idx >= right_idx:
        raise ValueError("left_val должен быть меньше right_val")

    # Ищем локальный минимум между двумя пиками по гистограмме
    valley_slice = hist[left_idx:right_idx + 1]
    valley_idx = left_idx + np.argmin(valley_slice)
    valley_x = bin_centers[valley_idx]

    # Маска только для области между пиками:
    # правая часть левого пика + левая часть правого пика
    left_part = (bin_centers >= bin_centers[left_idx]) & (bin_centers <= valley_x)
    right_part = (bin_centers >= valley_x) & (bin_centers <= bin_centers[right_idx])
    fit_mask = left_part | right_part

    x_fit = bin_centers[fit_mask]
    y_fit = hist[fit_mask]

    # Амплитуды лучше брать из реальной гистограммы в окрестности максимумов
    a1_0 = hist[left_idx]
    a2_0 = hist[right_idx]

    # Начальные параметры
    p0 = [
        a1_0, left_val, max((valley_x - left_val) / 2, 1e-4),
        a2_0, right_val, max((right_val - valley_x) / 2, 1e-4)
    ]

    # Ограничения:
    # mu1 слева от минимума, mu2 справа от минимума
    bounds = (
        [0, bin_centers[left_idx], 1e-6, 0, valley_x, 1e-6],
        [max(hist_peak, a1_0) * 1.5, valley_x, 1.0,
         max(hist_peak, a2_0) * 1.5, bin_centers[right_idx], 1.0]
    )

    popt, pcov = curve_fit(
        double_gaussian,
        x_fit,
        y_fit,
        p0=p0,
        bounds=bounds,
        maxfev=20000
    )

    dof = len(x_fit)
    return popt, bin_centers, hist, pcov, dof"""

def reject_pileups(signals_array, height_factor=0.1, min_distance=70):
    """Режеция: ≥2 пика = наложение"""
    mask = np.ones(len(signals_array), dtype=bool)

    for i, signal in enumerate(signals_array):
        peaks, _ = find_peaks(signal, height=[height_factor * np.max(signal), np.max(signal)], prominence=50, width=30, distance=min_distance)
        if len(peaks) >= 2: # Только это!
            mask[i] = False

    print(f"Отрезано: {np.sum(~mask)}/{len(signals_array)} ({100 * np.mean(~mask):.1f}%)")

    return mask # True = одиночный

def PSD_integration(short_window, long_window):
    Q_long = np.sum(signals_array[:, growth_start_idx + 5:growth_start_idx + 5 + long_window], axis=1)
    Q_short = np.sum(signals_array[:, growth_start_idx + 5:growth_start_idx +5 + short_window], axis=1)

    PSD = Q_short / Q_long

    left_val, valley_val, right_val, hist_peak = find_psd_bimodal_peaks(PSD)

    popt, x_fit, hist, pcov, dof = fit_psd_histogram(PSD, left_val, valley_val, right_val, hist_peak)

    # Расшифровка параметров
    a1, mu1, sigma1, a2, mu2, sigma2 = popt

    FOM = (mu2 - mu1) / (2.36 * (sigma1 + sigma2))

    return FOM, PSD


file = filedialog.askopenfilename(title='Choose file to read', filetypes=[('CSV File', '*.csv')])
print('читаю файл', file)
data = pd.read_csv(file, header=None, sep=';', skiprows=1, nrows=1)

num_last_column = data.shape[1]
columns = list(range(7, num_last_column))

if num_signals == 0:
    df = pd.read_csv(file, header=None, sep=';', usecols=columns, skiprows=1)
else:
    df = pd.read_csv(file, header=None, sep=';', usecols=columns, skiprows=1, nrows=num_signals)

print('\nвсего прочитано сигналов: ',df.shape[0])
print('длина одного сигнала (точек): ',num_last_column - 7, '\n')

signals_array = df.values # массив с сигналами как в экселе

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
plt.plot( signals_array[0], 'b-', linewidth=2, label='Сигнал')
plt.plot( signal_deriv, 'r-', linewidth=2, label='Производная')
plt.vlines(growth_start_idx, plt.ylim()[0], plt.ylim()[1],
           color='green', linestyle='--', linewidth=2, label=f'Минимум deriv (t={growth_start_idx})')
plt.xlabel('Время (образцы)')
plt.ylabel('Значение')
plt.title('Первый сигнал и его производная')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

signals_array[signals_array < 0] = 0 # избавляемся от отрицательных амплитуд

amplitudes = np.max(signals_array, axis=1)


ch_mask_low = (Q_long_threshold_low - koeff_b) / koeff_k
ch_mask_high= (Q_long_threshold_high - koeff_b) / koeff_k

Q_long = np.sum(signals_array[:, growth_start_idx + 5:], axis=1)
Q_long_threshold_low_mask = ch_mask_low / N_CHANNELS * (Q_max - Q_min) + Q_min
Q_long_threshold_high_mask = ch_mask_high / N_CHANNELS * (Q_max - Q_min) + Q_min

mask = (Q_long > Q_long_threshold_low_mask) & (Q_long < Q_long_threshold_high_mask)

### алгоритм селекции по амплитуде - раскомментить, если хочешь выбирать порог по значению амплитуды, у.е. ###
"""if amplitude_high_threshold !=0:
    mask = (amplitudes > amplitude_low_threshold) & (amplitudes < amplitude_high_threshold)
else:
    mask = (amplitudes > amplitude_low_threshold)"""

# Фильтруем сигналы и амплитуды
signals_array = signals_array[mask]
amplitudes = amplitudes[mask]     # соответствующие амплитуды
Q_long = Q_long[mask]

"""pileups_mask = reject_pileups(signals_array_prev)
signals_array = signals_array_prev[pileups_mask]
print(f"Осталось чистых: {len(signals_array)}")
amplitudes = amplitudes[pileups_mask]

pileups = signals_array_prev[~pileups_mask]"""

"""plt.figure(figsize=(12, 6))
for idx in range(0, 201):
    plt.plot(pileups[idx], alpha=0.7)
plt.grid(True, alpha=0.3)
plt.show()"""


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

best_short = 0
best_long = 0
best_FOM = 0
best_PSD = None

short_window_min = int(short_window_min / 2)
long_window_min = int(long_window_min / 2)

short_window_max = int(short_window_max / 2)


if fix_window:
    FOM, best_PSD = PSD_integration(int(short_window_fix/2), int(long_window_fix/2))
    print('использую ваши фикисрованные окна (длинное и короткое, нс)', long_window_fix, short_window_fix)
else:
    print('запускаю перебор всех окон, ищу оптимальные')
    for long_window in range(long_window_min, num_last_column - 7 - growth_start_idx - 5):
        # for long_window in range(long_window_min, long_window_max):
        for short_window in range(short_window_min, short_window_max):
            FOM, PSD = PSD_integration(short_window, long_window)

            if FOM > best_FOM and FOM < 3:
                best_FOM = FOM
                best_PSD = PSD
                best_short = short_window
                best_long = long_window
    print('лучшее короткое, длинное окно (нс) = ', best_short * 2, best_long * 2, 'лучший FOM = ', best_FOM)

PSD = best_PSD

left_val, valley_val, right_val, hist_peak = find_psd_bimodal_peaks(PSD)

# Булевы маски по PSD (индексы совпадают с signals_array)
mask_low = PSD < valley_val
mask_high = PSD >= valley_val

# Разделение signals_array по PSD
signals_low = signals_array[mask_low]
signals_high = signals_array[mask_high]

left_indices = np.abs(PSD - left_val).argmin()   # ближайший к left_val
right_indices = np.abs(PSD - right_val).argmin() # ближайший к right_val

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

popt, x_fit, hist, pcov, dof = fit_psd_histogram(PSD, left_val, valley_val, right_val, hist_peak)

t_std = t.ppf(1 - alpha / 2, df=dof - 6 - 1) # квантиль распредедения стьюдента


# Расшифровка параметров
a1, mu1, sigma1, a2, mu2, sigma2 = popt
errors = np.sqrt(np.diag(pcov)) * t_std
a1_err, mu1_err, sigma1_err, a2_err, mu2_err, sigma2_err = errors

FOM = (mu2 - mu1) / (2.36 * (sigma1 + sigma2))

FOM_err = np.sqrt((mu2_err * 1 / (2.36 * (sigma1 + sigma2))) ** 2 +
(sigma2_err / 2.36 * (mu2 - mu1) / (sigma1 + sigma2) ** 2) ** 2 +
(mu1_err * 1 / (2.36 * (sigma1 + sigma2))) ** 2 +
(sigma1_err / 2.36 * (mu2 - mu1) / (sigma2 + sigma1) ** 2) ** 2)

print(f"параметры PSD гистограммы после аппроксимации", '\n')
print(f"Левый пик: A={a1:.3f} +- {a1_err:.3f}\n μ={mu1:.3f} +- {mu1_err:.3f}\n σ={sigma1:.3f} +- {sigma1_err:.3f}\n")
print(f"Правый пик: A={a2:.3f} +- {a2_err:.3f}\n μ={mu2:.3f} +- {mu2_err:.3f}\n σ={sigma2:.3f} +- {sigma2_err:.3f}\n")
print(f"FOM = {FOM:.3f} +- {FOM_err:.3f}\n")

print(f"граница разделения PSD (1/2 μ)  {1/2 * (mu2 - mu1) + mu1:.5f} +- {np.sqrt((3/2 * mu1_err) ** 2 + (1/2 * mu2_err) ** 2):.5f}")


mask1 = (PSD >= mu1 - 3*sigma1) & (PSD <= mu1 + 3*sigma1)
PSD_filtered1 = PSD[mask1]
integral_counts1 = len(PSD_filtered1)  # количество точек в пике

mask2 = (PSD >= mu2 - 3*sigma2) & (PSD <= mu2 + 3*sigma2)
PSD_filtered2 = PSD[mask2]
integral_counts2 = len(PSD_filtered2)

print(f"Точек в пике 1 (±3σ): {integral_counts1}")
print(f"Точек в пике 2 (±3σ): {integral_counts2}")

err1 = np.sqrt(integral_counts1)
err2 = np.sqrt(integral_counts2)
print('n/y соотношение =', integral_counts1 / integral_counts2, '+-', np.sqrt((1/integral_counts2 * err1)**2 +
                                                                              (integral_counts1/integral_counts2**2 * err2)**2))
print('всего импульсов в выбранной области', len(PSD))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(signal_left_peak_norm, 'b-', label=f'Левый пик (PSD={PSD[left_indices]:.3f})')
ax1.plot(signal_right_peak_norm, 'r-', label=f'Правый пик (PSD={PSD[right_indices]:.3f})')
ax1.vlines(growth_start_idx + 5, 0, 1, color='green', linestyle='-', linewidth=2, label='левая граница')
ax1.vlines(growth_start_idx + 5 + best_long, 0, 1, color='orange', linestyle='-', linewidth=2, label='правая граница')
ax1.vlines(growth_start_idx + 5 + best_short, 0, 1, color='purple', linestyle='-', linewidth=2, label='короткое окно')
ax1.legend()

ax2.plot(signal_left_peak, 'b-', label=f'Левый пик (PSD={PSD[left_indices]:.3f})')
ax2.plot(signal_right_peak, 'r-', label=f'Правый пик (PSD={PSD[right_indices]:.3f})')
ax2.legend()

plt.show()

# График с аппроксимацией
plt.figure(figsize=(6, 6))
plt.hist(PSD, bins=1000, alpha=0.6, label='Исходные данные', color='gray')

x_smooth = np.linspace(min(x_fit), max(x_fit), 1000)
fit_curve = double_gaussian(x_smooth, *popt)
plt.plot(x_smooth, fit_curve, 'r-', linewidth=3, label='Двойная гауссиана')

# Отдельно пики
plt.plot(x_smooth, gaussian(x_smooth, a1, mu1, sigma1), 'b--', label=f'Левый пик (μ={mu1:.3f})')
plt.plot(x_smooth, gaussian(x_smooth, a2, mu2, sigma2), 'g--', label=f'Правый пик (μ={mu2:.3f})')
plt.vlines(valley_val, 0, hist_peak / 2, color='black', linestyle='-', linewidth=2, label='локальный минимум PSD')
plt.xlabel('PSD')
plt.ylabel('Плотность')
plt.title('Гистограмма PSD')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

### значения центроид и сигма для пкиво PSD распределения ###
### левый пик ###
mu_l =mu1
sigma_l = sigma1
### правый пик ###
mu_r =mu2
sigma_r = sigma2

Ksigma_l = (PSD - mu_l ) / sigma_l
Ksigma_r = (PSD - mu_r ) / sigma_r

def norm_hist(data, right):
    hist_vals, bin_edges = np.histogram(data , bins=1000)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_vals_norm = hist_vals / hist_vals.max()

    x_fit_data = bin_centers
    y_fit_data = hist_vals_norm

    left_val, valley_val, right_val, hist_peak = find_psd_bimodal_peaks(data)

    p0 = [1.0,   left_val, 1.0,
        1.0,    right_val, 1.0   ]

    bounds = ([0, -20, 1e-3, 0, -20, 1e-3],
            [2,  20, 10,   2,  20, 10])

    popt, pcov = curve_fit(double_gaussian, x_fit_data, y_fit_data,
        p0=p0, bounds=bounds, maxfev=20000)

    A1, mu1, sigma1, A2, mu2, sigma2 = popt

    # Гладкие кривые
    x_smooth = np.linspace(bin_centers.min(), bin_centers.max(), 1000)
    fit_curve = double_gaussian(x_smooth, *popt)
    left_peak = gaussian(x_smooth, A1, mu1, sigma1)
    right_peak = gaussian(x_smooth, A2, mu2, sigma2)


    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
        bin_centers, hist_vals_norm,
        'o',
        color='gray',
        markersize=3,
        label='Исходные данные'
    )

    if right:
        ax.fill_between(x_smooth,0,fit_curve,where=(x_smooth > 3),
                    color='green',alpha=0.35,interpolate=True, label='данные для обучения')
        ax.set_xlabel('Ksigma_n')
    else:
        ax.fill_between(x_smooth, 0, fit_curve, where=(x_smooth < -3),
                        color='blue', alpha=0.35, interpolate=True, label='данные для обучения')
        ax.set_xlabel('Ksigma_y')

    # Аппроксимация и отдельные пики
    ax.plot(x_smooth, left_peak, 'b--', linewidth=2, label=f'Левый пик, аппроксимация')
    ax.plot(x_smooth, right_peak, 'g--', linewidth=2, label=f'Правый пик, аппроксимация ')

    ax.set_ylabel('Плотность')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')


"""folder_path = filedialog.askdirectory(title="Выберите папку для сохранения всех waveform и psd")


if folder_path:
    file_path = os.path.join(folder_path, f"{Q_long_threshold_low}_{Q_long_threshold_high}_pure_waveforms.CSV")

    N_signals, N_samples = signals_array.shape

    # делаем общий массив: сигналы + psd как последний столбец
    combined = np.hstack([
        signals_array,
        PSD.reshape(-1, 1)
    ])

    df = pd.DataFrame(combined)

    # сохранить в CSV
    df.to_csv(file_path, index=False)

    print("Файлы сохранены в:", folder_path )
else:
    print("Папка не выбрана")"""

norm_hist(Ksigma_l, True)
norm_hist(Ksigma_r, False)
plt.show()

signals_low_psd = signals_array[Ksigma_r < -3 ]
signals_high_psd = signals_array[Ksigma_l > 3]


folder_path = filedialog.askdirectory(title="Выберите папку для сохранения")

print('Q_long_threshold_low, Q_long_threshold_high =',Q_long_threshold_low, Q_long_threshold_high)
if folder_path:
    file_path_low = os.path.join(folder_path, f"{Q_long_threshold_low}_{Q_long_threshold_high}_3sigma_neutrons.csv")
    np.savetxt(file_path_low, signals_low_psd, delimiter=";", fmt="%g")

    file_path_high = os.path.join(folder_path, f"{Q_long_threshold_low}_{Q_long_threshold_high}_3sigma_gammas.csv")
    np.savetxt(file_path_high, signals_high_psd, delimiter=";", fmt="%g")
    print("Файлы сохранены в:", folder_path )
else:
    print("Папка не выбрана")


n_left  = len(signals_low_psd)    # число элементов слева от первой границы
n_right = len(signals_high_psd)

categories = ['левый пик', 'правый пик']
values     = [n_left, n_right]

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(categories, values, color=['C0', 'C1'])
ax.bar_label(bars)
ax.set_ylabel('Число элементов')


plt.tight_layout()
plt.show()

# границы PSD, в которых ищем аномалию
anomaly_val = 0.127

anomaly_indices = np.abs(PSD - anomaly_val).argmin()   # ближайший к anomaly_val

# Извлекаем соответствующие сигналы
signal_anomaly = signals_array[anomaly_indices]


ch = ((Q_long - Q_min) / (Q_max - Q_min) * N_CHANNELS)

Energies = ch * koeff_k + koeff_b

fig1, ax1 = plt.subplots(figsize=(8, 6))

hb = ax1.hexbin(
    Energies, PSD,
    gridsize=1000,
    cmap='viridis',
    mincnt=1
)

counts = hb.get_array()
counts_norm = counts / counts.max()
hb.set_array(counts_norm)
hb.set_clim(0, 1)

cbar = fig1.colorbar(hb, ax=ax1)
cbar.set_label('Плотность точек (% от max)', fontsize=15)

ax1.grid(True, alpha=0.3)
ax1.tick_params(axis="both", which="major", labelsize=15)
ax1.set_xlabel('Энергия, э.э. кэВ', fontsize=20)
ax1.set_ylabel('PSD', fontsize=20)
fig1.tight_layout()

"""Amp_psd = np.vstack([Energies, PSD])
z = gaussian_kde(Amp_psd)(Amp_psd)

# Нормируем к 1 для наглядности
z_normalized = z / z.max()

# ОКНО 1: Scatter PSD
fig1, ax1 = plt.subplots(figsize=(8, 6))
scatter = ax1.scatter(
    Energies, PSD,
    c=z_normalized,
    s=5,
    alpha=0.7,
    cmap='viridis',
    vmin=0,
    vmax=1
)
cbar = fig1.colorbar(scatter, ax=ax1)
cbar.set_label('Плотность точек (% от max)', fontsize=15)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('Энергия, э.э. кэВ', fontsize=20)
ax1.set_ylabel('PSD', fontsize=20)
fig1.tight_layout()
"""
# ОКНО 2: Аномальный сигнал
fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.plot(
    signal_anomaly,
    'b-',
    linewidth=2,
    label=f'аномальный сигнал (PSD={PSD[anomaly_indices]:.3f}), индекс = {anomaly_indices}'
)
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('Время, нс')
ax2.set_ylabel('Амплитуда')
fig2.tight_layout()

# Показать оба окна одновременно
plt.show()

ch = (Q_long - Q_min) / (Q_max - Q_min) * N_CHANNELS
Energies = ch * koeff_k + koeff_b

fig = plt.figure(figsize=(11, 8))
ax1 = fig.add_subplot(111)

# --- Основной 2D hexbin ---
hb = ax1.hexbin(
    Energies, PSD,
    gridsize=1000,
    cmap='viridis',
    mincnt=1
)

counts = hb.get_array()
counts_norm = counts / counts.max()
hb.set_array(counts_norm)
hb.set_clim(0, 1)

# --- Создаём оси для проекций, жёстко связанные с ax1 ---
divider = make_axes_locatable(ax1)

# Справа: проекция на PSD
ax_psd = divider.append_axes("right", size=1.6, pad=0.15, sharey=ax1)

# Снизу: проекция на энергию
ax_energy = divider.append_axes("bottom", size=1.6, pad=1, sharex=ax1)

# Отдельная ось для colorbar справа от PSD-проекции
cax = divider.append_axes("right", size="4%", pad=0.35)

# --- Проекция на PSD ---
psd_bins = np.linspace(PSD.min(), PSD.max(), 300)
ax_psd.hist(
    PSD,
    bins=psd_bins,
    orientation='horizontal',
    color='tab:blue',
    alpha=0.8
)
ax_psd.set_xlabel('Число отсчётов', fontsize=14)
ax_psd.set_ylabel('PSD', fontsize=16)
ax_psd.grid(True, alpha=0.3)
ax_psd.tick_params(labelsize=12)

# --- Проекция на энергию ---
energy_bins = np.linspace(Energies.min(), Energies.max(), 300)
ax_energy.hist(
    Energies,
    bins=energy_bins,
    color='tab:orange',
    alpha=0.8
)
ax_energy.set_xlabel('Энергия, э.э. кэВ', fontsize=16)
ax_energy.set_ylabel('Число отсчётов', fontsize=14)
ax_energy.grid(True, alpha=0.3)
ax_energy.tick_params(labelsize=12)

# --- Оформление основного графика ---
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis="both", which="major", labelsize=15)
ax1.set_xlabel('Энергия, э.э. кэВ', fontsize=20)
ax1.set_ylabel('PSD', fontsize=20)

# --- Colorbar ---
cbar = fig.colorbar(hb, cax=cax)
cbar.set_label('Плотность точек (% от max)', fontsize=15)

fig.tight_layout()
plt.show()

