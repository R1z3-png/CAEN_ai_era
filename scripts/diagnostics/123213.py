import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

path = r"C:\CAEN_data\ToF experiments\DAQ\60Co_100sec\FILTERED"
file_a = path + "/DataF_CH0@DT5730SB_14307_60Co_100sec.CSV"   # например, BGO (канал 0)
file_b = path + "/DataF_CH1@DT5730SB_14307_60Co_100sec.CSV"   # например, plastic (канал 1)
column_index = 2          # 3-й столбец, если нумерация с нуля

# Читаем только нужный столбец
df_a = pd.read_csv(file_a, header=None, skiprows=1, usecols=[column_index], sep=';')
df_b = pd.read_csv(file_b, header=None, skiprows=1, usecols=[column_index], sep=';')

# Переводим в numpy
t_a = df_a.iloc[:, 0].to_numpy(dtype=float)
t_b = df_b.iloc[:, 0].to_numpy(dtype=float)

# Разность timestamp'ов
# Если file_a = BGO, file_b = plastic, то это t_BGO - t_plastic
dt = (t_a - t_b) / 1000
print(dt)
mask = dt > 40
dt_cut = dt[mask]
print(f"N_A = {len(t_a)}, N_B = {len(t_b)}, N_pairs = {len(dt)}")
print(f"mean = {np.mean(dt_cut):.3f}, std = {np.std(dt_cut):.3f}")

# Гистограмма
plt.figure(figsize=(8, 5))
plt.hist(dt, bins=50, range=(0, 100), color="tab:blue", alpha=0.8)
plt.axvline(0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Δt, ns")
plt.ylabel("Counts")
plt.title("TOF distribution")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

