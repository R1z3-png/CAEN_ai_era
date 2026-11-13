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
from scipy import stats

file = filedialog.askopenfilename(title='Choose file to read', filetypes=[('CSV File', '*.csv')])
print('читаю файл', file)
data = pd.read_csv(file, header=None, sep=';', skiprows=1, nrows=1)

num_last_column = data.shape[1]
columns = list(range(7, num_last_column))


df = pd.read_csv(file, header=None, sep=';', usecols=columns, skiprows=1)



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


growth_start_idx = 20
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

def decay_times_stats(signals_array, factor=2.7, dt=2.0, alpha=0.05):
    """
    signals_array: array-like of shape (n_signals, n_samples)
                   или список одномерных массивов одинаковой длины
    factor: во сколько раз амплитуда должна быть меньше пика (2.7)
    dt: шаг по времени, на который домножаем разность индексов
    alpha: 1 - уровень доверия (0.05 -> 95% ДИ)
    """
    signals = np.asarray(signals_array)
    if signals.ndim == 1:
        signals = signals[None, :]  # один сигнал -> делаем "батч" из 1

    n_signals = signals.shape[0]
    decay_times = []

    for s in signals:
        # индекс и значение пика
        peak_idx = np.argmax(s)
        peak_val = s[peak_idx]

        # целевое значение амплитуды
        target = peak_val / factor

        # ищем первую точку после пика, где амплитуда <= target
        tail = s[peak_idx:]
        below = np.where(tail <= target)[0]
        if below.size == 0:
            # если не найдено, можно пропустить сигнал или
            # взять последний индекс; здесь просто пропускаем
            continue
        idx_decay = peak_idx + below[0]

        # время спада
        tau = (idx_decay - peak_idx) * dt
        decay_times.append(tau)

    decay_times = np.asarray(decay_times)
    n = len(decay_times)
    if n < 2:
        raise ValueError("Недостаточно сигналов с корректно определённым временем спада.")

    mean_tau = decay_times.mean()

    # выборочное СКО
    s_tau = decay_times.std(ddof=1)

    # квантиль Стьюдента для двустороннего ДИ
    t_quant = stats.t.ppf(1 - alpha/2, df=n - 1)

    # погрешность среднего: s * t / sqrt(n)
    err_mean = s_tau * t_quant / np.sqrt(n)

    return mean_tau, err_mean, decay_times

mean_tau, err_tau, all_taus = decay_times_stats(signals_array, factor=2.7, dt=2.0, alpha=0.05)
print("Среднее время спада:", mean_tau)
print("Погрешность (95% ДИ): ±", err_tau)