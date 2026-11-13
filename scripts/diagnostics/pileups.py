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

'''
выставляемые параметры - подбирай для конкретного набора данных
'''
polarity = False # полярность True - положительная, False - отрицательная
peak_width = 120 # +- ширина пика psd в каналах (всего 1000)
                # нужно для поиска второго пика на гистограмме - правь если плохо их обнаруживает

baseline_points = 20 # число первых точек в сигнале для вычисления baseline - сейчас не используетс, определяем автоматичекси

long_window = 700 # ширина длинного окна (нс)
short_window = 100 # ширина короткого окна (нс)

num_signals = 0 # число сигналов (строк) для чтения из файла. Поставить 0, если читаем все


amplitude_low_threshold = 400 # нижний порог амплитуды у.е. Поставить 0 если не используем
amplitude_high_threshold = 500 # верхний порог  у.е. Поставить 0 если не используем

alpha = 0.05 # доверительный интервал - для погрешности FOM

def reject_pileups(signals_array, height_factor=0.1, min_distance=70):
    """Режеция: ≥2 пика = наложение"""
    mask = np.ones(len(signals_array), dtype=bool)

    for i, signal in enumerate(signals_array):
        peaks, properties = find_peaks(signal, height=[height_factor * np.max(signal), np.max(signal)], prominence=50, width=30, distance=min_distance)
        if len(peaks) >= 2: # Только это!
            mask[i] = False


    print(f"Отрезано: {np.sum(~mask)}/{len(signals_array)} ({100 * np.mean(~mask):.1f}%)")

    return mask # True = одиночный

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

signals_array[signals_array < 0] = 0 # избавляемся от отрицательных амплитуд

amplitudes = np.max(signals_array, axis=1)


if amplitude_high_threshold !=0:
    mask = (amplitudes > amplitude_low_threshold) & (amplitudes < amplitude_high_threshold)
else:
    mask = (amplitudes > amplitude_low_threshold)

# Фильтруем сигналы и амплитуды
signals_array_prev = signals_array[mask]
amplitudes = amplitudes[mask]     # соответствующие амплитуды
pileups_mask = reject_pileups(signals_array_prev)
signals_array = signals_array_prev[pileups_mask]
print(f"Осталось чистых: {len(signals_array)}")
amplitudes = amplitudes[pileups_mask]


signal = signals_array[2488][:123]

peaks, properties = find_peaks(signal, height=[0.1 * np.max(signal), np.max(signal)], prominence=20, width=10, distance=40, plateau_size=2)
print(properties["prominences"], properties["widths"], properties["plateau_sizes"])

plt.plot(signal)
plt.plot(peaks, signal[peaks], "x")

plt.vlines(x=peaks, ymin=signal[peaks] - properties["prominences"],
           ymax = signal[peaks], color = "C1")
plt.hlines(y=properties["width_heights"], xmin=properties["left_ips"],
           xmax=properties["right_ips"], color = "C1")
plt.show()

