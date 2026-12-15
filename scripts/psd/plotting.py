"""Shared, side-effect-free event visualizations."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def time_histogram(times, *, bins=512, value_range=None, window=None,
                   xlabel="TOF, ns", ylabel="Event count", title="TOF", ax=None):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1:
        raise ValueError("Expected one-dimensional times")
    finite = times[np.isfinite(times)]
    counts, edges = np.histogram(finite, bins=bins, range=value_range)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    ax.stairs(counts, edges, color="black")
    if window is not None:
        ax.axvspan(*window, color="tab:blue", alpha=.25, label=f"Window {window}")
        for bound in window:
            ax.axvline(bound, color="tab:blue", ls="--")
        ax.legend()
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(alpha=.3)
    return ax.figure, ax, counts, edges, len(finite) - int(counts.sum())


def tof_background_plots(counts, edges, neutron_window, gamma_window,
                         corrected, shifted_edges, fit_x, fit_y, gamma_center):
    """Show selected TOF windows and the background-subtracted, shifted spectrum."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(counts, edges, color="black", label="Исходный спектр")
    ax.axvspan(*neutron_window, color="tab:blue", alpha=0.25, label="Нейтронное окно")
    ax.axvspan(*gamma_window, color="tab:orange", alpha=0.3, label="Гамма-окно")
    ax.set(xlabel="ΔT, нс", ylabel="Число событий", title="Исходный спектр и выбранные окна")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    shifted_fig, shifted_ax = plt.subplots(figsize=(10, 5))
    shifted_ax.stairs(corrected, shifted_edges, color="black", label="После вычитания фона")
    shifted_ax.plot(fit_x - gamma_center, fit_y, color="tab:red", label="Гауссиана гамма-пика")
    shifted_ax.axvline(0, color="tab:orange", linestyle="--", label="Центр гамма-пика")
    shifted_ax.axhline(0, color="gray", linewidth=0.8)
    shifted_ax.set(xlabel="ΔT − центр гамма-пика, нс", ylabel="Число событий после вычитания фона",
                   title="Спектр после вычитания фона и сдвига")
    shifted_ax.grid(alpha=0.3)
    shifted_ax.legend()
    shifted_fig.tight_layout()
    return fig, shifted_fig


def tof_window_plot(counts, edges, neutron_window, gamma_window, *, background_window=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(counts, edges, color="black", label="Исходный спектр")
    ax.axvspan(*neutron_window, color="tab:blue", alpha=0.25, label="Нейтронное окно")
    ax.axvspan(*gamma_window, color="tab:orange", alpha=0.3, label="Гамма-окно")
    if background_window is not None:
        ax.axvspan(*background_window, color="tab:green", alpha=0.25, label="Окно фона")
    ax.set(xlabel="ΔT, нс", ylabel="Число событий", title="Исходный спектр и выбранные окна")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def tof_corrected_plot(counts, edges, *, shifted=False, fit_x=None, fit_y=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(counts, edges, color="black", label="После вычитания фона")
    ax.axhline(0, color="gray", linewidth=0.8)
    if fit_x is not None and fit_y is not None:
        ax.plot(fit_x, fit_y, color="tab:red", label="Гауссиана гамма-пика")
    if shifted:
        ax.axvline(0, color="tab:orange", linestyle="--", label="Центр гамма-пика")
    ax.set(xlabel="ΔT − центр гамма-пика, нс" if shifted else "ΔT, нс",
           ylabel="Число событий после вычитания фона",
           title="Спектр после вычитания фона и сдвига" if shifted else "Спектр после вычитания фона")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def neutron_energy_plot(energy_edges_mev, counts):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(counts, energy_edges_mev, color="tab:blue")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="Энергия нейтронов, МэВ", ylabel="Число событий после вычитания фона",
           title="Энергетический спектр нейтронов")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ax


def normalized_neutron_comparison(energy_edges_mev, density, reference_edges_mev, reference_density):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(density, energy_edges_mev, color="tab:blue", label="Измеренный спектр")
    ax.stairs(reference_density, reference_edges_mev, color="tab:orange", label="Эталон PuBe")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="Энергия нейтронов, МэВ", ylabel="Нормированная плотность, 1/МэВ",
           title="Сравнение нейтронного спектра с эталоном PuBe")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def classified_psd_hexbin(energy, psd, labels, *, gridsize=400, ranges=None):
    """Show occupied hexagons in a fixed colour for each predicted class."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    energy, psd, labels = np.asarray(energy, dtype=float), np.asarray(psd, dtype=float), np.asarray(labels)
    if energy.ndim != 1 or energy.shape != psd.shape or energy.shape != labels.shape:
        raise ValueError("Expected aligned one-dimensional energy, PSD and labels")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected predicted labels 0 (gamma) and 1 (neutron)")
    valid = np.isfinite(energy) & np.isfinite(psd)
    if not valid.any():
        raise ValueError("No finite energy and PSD values")
    if not isinstance(gridsize, int) or isinstance(gridsize, bool) or gridsize <= 0:
        raise ValueError("gridsize must be a positive integer")
    requested_ranges = (None, None) if ranges is None else ranges
    _, xe, ye = np.histogram2d(energy[valid], psd[valid], bins=(1, 1), range=requested_ranges)
    inside = (valid & (energy >= xe[0]) & (energy <= xe[-1]) & (psd >= ye[0]) & (psd <= ye[-1]))
    gamma_mask, neutron_mask = inside & (labels == 0), inside & (labels == 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    red, blue = "#d51e1e", "#1b43df"
    for selected, color in ((gamma_mask, red), (neutron_mask, blue)):
        if selected.any():
            ax.hexbin(energy[selected], psd[selected], gridsize=gridsize,
                      extent=(xe[0], xe[-1], ye[0], ye[-1]), mincnt=1,
                      cmap=ListedColormap([color]), linewidths=0)
    ax.set(xlabel="Энергия, кэВ", ylabel="PSD", title="PSD по энергии: предсказанные классы")
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    ax.legend(handles=[Patch(color=red, label="Гамма (0)"), Patch(color=blue, label="Нейтрон (1)")])
    fig.tight_layout()
    return fig, ax, int(gamma_mask.sum()), int(neutron_mask.sum()), int(valid.sum()) - int(inside.sum())


def psd_histogram(x, psd, *, selected=None, bins=(200, 200), ranges=None,
                  kind="histogram", log=True, xlabel="Q_long, a.u.", ax=None):
    x, psd = np.asarray(x, dtype=float), np.asarray(psd, dtype=float)
    if x.ndim != 1 or x.shape != psd.shape:
        raise ValueError("Expected aligned one-dimensional x and PSD")
    show_selection = selected is not None
    if selected is None:
        selected = np.zeros(len(x), dtype=bool)
    selected = np.asarray(selected)
    if selected.dtype != np.bool_ or selected.shape != x.shape:
        raise ValueError("Expected aligned boolean selection")
    if kind == "hexbin":
        if ax is None:
            _, ax = plt.subplots(figsize=(10, 6))
        mesh = ax.hexbin(x, psd, gridsize=600, cmap="magma", mincnt=1, bins="log")
        ax.figure.colorbar(mesh, ax=ax, pad=.02).set_label("Плотность событий (log)")
        return ax.figure, ax, mesh
    valid = np.isfinite(x) & np.isfinite(psd)
    counts, xe, ye = np.histogram2d(x[valid], psd[valid], bins=bins, range=ranges)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    vmax = max(2, counts.max())
    mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(counts.T, 0), cmap="magma",
                         norm=LogNorm(vmin=1, vmax=vmax) if log else None)
    ax.figure.colorbar(mesh, ax=ax, label="Events per bin (log)" if log else "Events per bin")
    # Bin the selected layer too: memory and rendering cost do not scale with event count.
    chosen, _, _ = np.histogram2d(x[valid & selected], psd[valid & selected], bins=(xe, ye))
    if show_selection:
        ix, iy = np.nonzero(chosen)
        selected_events(ax, (xe[ix]+xe[ix+1])/2, (ye[iy]+ye[iy+1])/2, np.ones(len(ix), dtype=bool), s=6,
                   facecolors="none", edgecolors="cyan", linewidths=.6,
                   label="Bins containing window events")
    ax.set(xlabel=xlabel, ylabel="PSD = Q_short / Q_long", title="PSD distribution",
           xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]))
    if show_selection:
        ax.legend()
    return ax.figure, ax, counts, chosen, int(valid.sum()) - int(counts.sum())



def psd_counts_histogram(psd, *, bins=400, value_range=(0.0, 1.0),
                         title="Распределение PSD", ax=None, color="tab:blue", label=None):
    """Raw event counts versus PSD; display range never filters the source data.

    Returns figure, axes, counts, edges, and finite events outside the view.
    Use the same bins and range before and after time selection for comparison.
    """
    psd = np.asarray(psd, dtype=float)
    if psd.ndim != 1:
        raise ValueError("Expected one-dimensional PSD")
    finite = psd[np.isfinite(psd)]
    counts, edges = np.histogram(finite, bins=bins, range=value_range)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))
    ax.stairs(counts, edges, color=color, label=label)
    ax.set(xlabel="PSD = Q_short / Q_long", ylabel="Число событий",
           title=title, xlim=(edges[0], edges[-1]))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.3)
    ax.figure.tight_layout()
    return ax.figure, ax, counts, edges, len(finite) - int(counts.sum())


def selected_events(ax, x, psd, selected, **style):
    x, psd, selected = np.asarray(x), np.asarray(psd), np.asarray(selected)
    if x.ndim != 1 or x.shape != psd.shape or selected.shape != x.shape or selected.dtype != np.bool_:
        raise ValueError("Expected aligned arrays and boolean mask")
    return ax.scatter(x[selected], psd[selected], **style)


def waveforms(signals, event_ids):
    fig, ax = plt.subplots(figsize=(10, 5))
    for signal, event_id in zip(signals, event_ids):
        ax.plot(np.arange(len(signal)), signal, label=f"Event {event_id}")
    ax.set(xlabel="Sample index", ylabel="Signal amplitude, a.u.", title="Waveforms")
    if len(event_ids):
        ax.legend()
    return fig, ax


def fit_preview(PSD, x_smooth, popt, fit_valley_val, gaussian, double_gaussian):
    a1, mu1, sigma1, a2, mu2, sigma2 = popt
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(PSD, bins=1000, alpha=0.35, color="gray", label="PSD")
    ax.plot(x_smooth, double_gaussian(x_smooth, *popt), "r-", lw=2, label="Двойная гауссиана")
    ax.plot(x_smooth, gaussian(x_smooth, a1, mu1, sigma1), "b--", label=f"Пик 1 μ={mu1:.4f}")
    ax.plot(x_smooth, gaussian(x_smooth, a2, mu2, sigma2), "g--", label=f"Пик 2 μ={mu2:.4f}")
    ax.axvline(fit_valley_val, color="black", ls="-", label=f"Граница={fit_valley_val:.4f}")
    ax.set(xlabel="PSD", ylabel="Число событий", title="Проверка аппроксимации PSD")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout();
    return fig, ax

def normalized_histogram(ax, bin_centers, hist_vals_norm, x_smooth, fit_curve, left_peak, right_peak, right):
    ax.plot(bin_centers, hist_vals_norm, 'o', color='gray', markersize=3,
            label='Исходные данные')
    if right:
        ax.fill_between(x_smooth, 0, fit_curve, where=(x_smooth > 3),
                        color='green', alpha=0.35, interpolate=True,
                        label='данные для обучения')
        ax.set_xlabel('Ksigma_n')
    else:
        ax.fill_between(x_smooth, 0, fit_curve, where=(x_smooth < -3),
                        color='blue', alpha=0.35, interpolate=True,
                        label='данные для обучения')
        ax.set_xlabel('Ksigma_y')
    ax.plot(x_smooth, left_peak, 'b--', linewidth=2, label='Левый пик, аппроксимация')
    ax.plot(x_smooth, right_peak, 'g--', linewidth=2, label='Правый пик, аппроксимация')
    ax.set_ylabel('Плотность'); ax.grid(True, alpha=0.3); ax.legend(loc='upper right')
    return ax

def normalized_panels():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].set_title('Левый пик: Ksigma от правого центра')
    axes[1].set_title('Правый пик: Ksigma от левого центра')
    fig.tight_layout();
    return fig, axes

def classic_density(Energies, PSD, psd_border, energy_axis_label):
    fig, ax, hex_collection = psd_histogram(Energies, PSD, kind="hexbin",
                                              xlabel=energy_axis_label)
    ax.axhline(psd_border, color="red", ls="--", lw=1.5, label="PSD boundary")
    ax.set(xlabel=energy_axis_label, ylabel="PSD", title="Плотность PSD с энергетической калибровкой")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    print("Используемая cmap:", hex_collection.get_cmap().name)

    return fig, ax, hex_collection

def classic_time_selection(delta_t_counts, delta_t_edges_ns, delta_t_left, delta_t_right, Energies, PSD, psd_time_interval_mask, psd_border, hex_collection, energy_axis_label):
    fig, (time_ax, psd_ax) = plt.subplots(1, 2, figsize=(16, 6))
    time_histogram([], bins=delta_t_edges_ns, ax=time_ax, xlabel="ΔT, нс")
    time_ax.stairs(delta_t_counts, delta_t_edges_ns, color="black")
    time_ax.axvspan(delta_t_left, delta_t_right, color="tab:blue", alpha=0.25,
                    label=f"Интервал [{delta_t_left:g}, {delta_t_right:g}] нс")
    time_ax.set(xlabel="ΔT, нс",
                ylabel="Число пар событий", title="Выбранный интервал ΔT")
    time_ax.grid(alpha=0.3)
    time_ax.legend()

    selected_events(psd_ax, Energies, PSD, ~psd_time_interval_mask,
                   s=3, color="lightgray", alpha=0.4, linewidths=0, label="Вне интервала ΔT")
    selected_events(psd_ax, Energies, PSD, psd_time_interval_mask,
                   s=5, color="tab:blue", alpha=1, linewidths=0, label="В интервале ΔT")
    psd_ax.axhline(psd_border, color="red", ls="--", lw=1.5, label="PSD boundary")
    # Та же область координат, что у диаграммы пункта 6, включая пустой отбор.
    psd_ax.set_xlim(hex_collection.axes.get_xlim())
    psd_ax.set_ylim(hex_collection.axes.get_ylim())
    psd_ax.set(xlabel=energy_axis_label, ylabel="PSD", title="PSD–энергия: выделение по ΔT")
    psd_ax.grid(alpha=0.3)
    psd_ax.legend()
    fig.tight_layout()

    return fig, time_ax, psd_ax
