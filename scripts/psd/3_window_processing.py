from tkinter import filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import gaussian_kde

'''
выставляемые параметры - подбирай для конкретного набора данных
'''

peak_width = 100 # +- ширина пика psd в каналах (всего 1000)
                # нужно для поиска второго пика на гистограмме - правь если плохо их обнаруживает

baseline_points = 80 # число первых точек в сигнале для вычисления baseline

short_window_1 = 200 # ширина короткого окна (нс)
short_window_2 = 1500 # ширина короткого окна (нс)

num_signals = 10000 # число сигналов (строк) для чтения из файла. Поставить 0, если читаем все

amplitude_threshold = 0 # порог амплитуды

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


def moving_average(row, window, shag):
    windows = int((window - 1 ) / 2)
    for i in range (shag, len(row) - window):
        summa = 0
        for j in range(i - windows, i + windows):
            summa += row[j]
        x_average = float(summa / window)
        row[i] = x_average
    return row

file = filedialog.askopenfilename(title='Choose file to read', filetypes=[('CSV File', '*.csv')])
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


means = np.mean(signals_array[:, :baseline_points], axis=1)  # средние по первым 20 точкам для каждого сигнала
print('baseline для первых трех сигналов', means[:3])
#signals_array = 2 * means[:, np.newaxis] - signals_array  # симметризация относительно mean
signals_array = (signals_array - means[:, np.newaxis])

for i in range(0, len(signals_array)):
    for j in range(0, len(signals_array[i])):
        if signals_array[i][j] < 0:
            signals_array[i][j] = 0

for i in range(0, len(signals_array)):
    signals_array[i] = moving_average(signals_array[i], 10, 5)

amplitudes = np.max(signals_array, axis=1)


#mask = (amplitudes < amplitude_threshold) & (amplitudes > 750)
mask = (amplitudes > amplitude_threshold)
# Фильтруем сигналы и амплитуды
signals_array = signals_array[mask]
amplitudes = amplitudes[mask]     # соответствующие амплитуды
max_indices = np.argmax(signals_array, axis=1)

cumsum_from_end = np.cumsum(signals_array[:, ::-1], axis=1)[:, ::-1]
cumsum_fwd = np.cumsum(signals_array, axis=1)


short_window_1 = int(short_window_1 / 2)
short_window_2 = int(short_window_2 / 2)
# Концы интервалов (максимум 200 точек или конец массива)
end_indices_1 = np.minimum(max_indices + short_window_1, signals_array.shape[1])
end_indices_2 = np.minimum(max_indices + short_window_2, signals_array.shape[1])

row_idx = np.arange(signals_array.shape[0])

# Сумма [start:end] = cumsum[end-1] - cumsum[start-1] (или 0 если start=0)

"""Q_long = cumsum_from_end[np.arange(signals_array.shape[0]), max_indices]
Q_short_1 = (cumsum_fwd[row_idx, end_indices_1 - 1] -
           np.where(max_indices > 0, cumsum_fwd[row_idx, max_indices - 1], 0))
Q_short_2 = (cumsum_fwd[row_idx, end_indices_2 - 1] -
           np.where(max_indices > 0, cumsum_fwd[row_idx, max_indices - 1], 0))"""

Q_long = np.sum(signals_array[:, 96:2500], axis=1)
Q_short_1 = np.sum(signals_array[:, 96:96+short_window_1], axis=1)
Q_short_2 = np.sum(signals_array[:, 96:96+short_window_2], axis=1)

PSD_1 = Q_short_1 / Q_long
PSD_2 = Q_short_2 / Q_long
PSD = PSD_1 * PSD_2

print(PSD)

fig, ax1 = plt.subplots(1, 1, figsize=(12, 5))
ax1.hist(PSD, bins=1000)

ax1.set_title('PSD')
ax1.grid(True)
ax1.legend()
plt.show()

left_indices = np.abs(PSD - 0.317).argmin()
signal_left_peak = signals_array[left_indices]
fig, ax1 = plt.subplots(1, 1, figsize=(12, 5))

ax1.plot(signal_left_peak, 'b-', label=f'Левый пик (PSD={PSD[left_indices]:.3f})')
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