import colorsys
import glob
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import spikeinterface.full as si
import spikeinterface.widgets as sw

REC = 15
BIN_S = 0.05  # PSTH bin width (s)
OUT = Path(f"GP_finch/sorting_results/rec_{REC}")
(OUT / "unit_plots").mkdir(parents=True, exist_ok=True)

# ==================================================
# 1. LOAD SAVED DATA
# ==================================================
an = si.load_sorting_analyzer(OUT / "sorting_analyzer")
fs = an.sampling_frequency
rec = an.recording

qm = pd.read_csv(OUT / "quality_metrics.csv", index_col=0)
qm["single_unit"] = qm["single_unit"].astype(bool)

df = pd.read_csv(OUT / f"spike_times_{REC}.csv")
tr = pd.read_csv(OUT / "trials.csv")

if "start_s" in tr.columns:
    trial_starts = tr["start_s"].to_numpy()
else:

    def file_time(f):
        return datetime.strptime(Path(f).stem.split("_", 1)[-1][-13:], "%y%m%d_%H%M%S")

    ds = sorted(glob.glob(f"GP_finch/data/recording_{REC}/*/*/*.rhd"), key=file_time)
    trial_starts = np.array(
        [(file_time(f) - file_time(ds[0])).total_seconds() for f in ds]
    )


# ==================================================
# 2. PLOT SUMMARIES
# ==================================================

# --------------------
# MY SUMMARY
# --------------------

uids = list(an.unit_ids)
unit_color = {
    u: colorsys.hls_to_rgb((i * 0.618034) % 1, 0.45, 0.8) for i, u in enumerate(uids)
}
is_su = qm.loc[uids, "single_unit"].to_numpy(dtype=bool)
shank = qm.loc[uids, "shank"].astype(int).to_numpy()

# ---- Figure 1: units relative to electrodes (SU = star, MU = circle) ----
an.compute("unit_locations", method="center_of_mass")
loc = an.get_extension("unit_locations").get_data()[:, :2]
x = loc[:, 0].copy()
for s in np.unique(shank):  # spread in x for readability only
    idx = np.flatnonzero(shank == s)
    idx = idx[np.argsort(loc[idx, 1])]
    x[idx] += (np.arange(len(idx)) % 5 - 2) * 12
cols = np.array([unit_color[u] for u in uids])

fig, ax = plt.subplots(figsize=(7, 8))
ch = rec.get_channel_locations()
ax.scatter(
    ch[:, 0],
    ch[:, 1],
    marker="s",
    s=60,
    c="lightgrey",
    edgecolors="grey",
    zorder=1,
    label="Electrode",
)
ax.scatter(
    x[~is_su],
    loc[~is_su, 1],
    s=90,
    c=cols[~is_su],
    alpha=0.8,
    edgecolors="k",
    zorder=2,
    label="MU",
)
ax.scatter(
    x[is_su],
    loc[is_su, 1],
    s=300,
    c=cols[is_su],
    marker="*",
    edgecolors="k",
    linewidths=1,
    zorder=3,
    label="SU",
)
for i, u in enumerate(uids):
    ax.annotate(
        str(u),
        (x[i], loc[i, 1]),
        textcoords="offset points",
        xytext=(7, 7),
        fontsize=7,
        color=cols[i],
    )
ax.set(
    xlabel="x (µm)",
    ylabel="y (µm)",
    title=f"Units on probe | {int(is_su.sum())} SU / {len(uids)} units",
)
ax.set_aspect("equal")
ax.legend(loc="upper right")
fig.savefig(OUT / "units_on_probe.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Raster layout: trials grouped by stimulus ----
order = tr.sort_values(["stim", "trial"]).reset_index(drop=True)
row_of_trial = np.empty(len(tr), dtype=int)
row_of_trial[order["trial"].to_numpy()] = np.arange(len(tr))
n_per_stim = order.groupby("stim", sort=False).size()
stims = list(n_per_stim.index)
bounds = np.r_[0, np.cumsum(n_per_stim.to_numpy())]
centers = (bounds[:-1] + bounds[1:]) / 2 - 0.5
stim_color = dict(zip(stims, plt.cm.tab10(np.arange(len(stims)) % 10)))
stim_len = order["stim_dur_s"].fillna(0).to_numpy()
max_dur = np.nanmax(tr["stim_dur_s"]) if tr["stim_dur_s"].notna().any() else 2.0
xlo, xhi = -0.5, max_dur + 0.5
bins = np.arange(xlo, xhi + BIN_S, BIN_S)

# ---- Figure per unit: raster+PSTH | amplitude | ISI | waveform ----
(OUT / "unit_plots").mkdir(exist_ok=True)
tmpl = an.get_extension("templates")
T_avg, T_std = tmpl.get_data(operator="average"), tmpl.get_data(operator="std")
t_ms = np.arange(T_avg.shape[1]) / fs * 1e3 - tmpl.params["ms_before"]

for i, u in enumerate(uids):
    c = unit_color[u]
    d = df[df["unit_id"] == u]
    t_rel, trial = d["t_rel_onset_s"].to_numpy(), d["trial"].to_numpy()

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
    ax_r = fig.add_subplot(gs[0:2, 0])
    ax_p = fig.add_subplot(gs[2, 0], sharex=ax_r)
    ax_a, ax_i, ax_w = (fig.add_subplot(gs[j, 1]) for j in range(3))

    # Raster sorted by stimulus (grey bar = stimulus duration, 0 = onset)
    ax_r.barh(
        np.arange(len(tr)),
        stim_len,
        left=0,
        height=1,
        color="grey",
        alpha=0.15,
        linewidth=0,
    )
    ax_r.plot(t_rel, row_of_trial[trial], "|", color=c, ms=4, mew=0.8)
    ax_r.hlines(bounds[1:-1] - 0.5, xlo, xhi, color="k", lw=0.6)
    ax_r.set(
        xlim=(xlo, xhi), ylim=(len(tr) - 0.5, -0.5), title="Raster (sorted by stimulus)"
    )
    ax_r.set_yticks(centers, stims, fontsize=6)
    plt.setp(ax_r.get_xticklabels(), visible=False)

    # PSTH per stimulus (Hz)
    for s in stims:
        cnt, _ = np.histogram(t_rel[d["stim"].to_numpy() == s], bins)
        ax_p.step(
            bins[:-1],
            cnt / (n_per_stim[s] * BIN_S),
            where="post",
            color=stim_color[s],
            lw=0.9,
            label=s,
        )
    ax_p.set(xlabel="Time rel. onset (s)", ylabel="Rate (Hz)")
    ax_p.legend(fontsize=6, ncol=2, loc="upper right")

    # Amplitude over time (+ median per trial)
    ax_a.plot(d["t_abs_s"] / 60, d["amplitude_uV"], ".", ms=2, color=c, alpha=0.4)
    if len(d):
        med = d.groupby("trial")["amplitude_uV"].median()
        ax_a.plot(trial_starts[med.index.to_numpy()] / 60, med.to_numpy(), "k-", lw=1)
    ax_a.set(
        xlabel="Time since first file (min)",
        ylabel="|Amplitude| (µV)",
        title="Amplitude / stability",
    )

    # ISI (within trials only)
    isi = (np.diff(d["t_abs_s"].to_numpy()) * 1e3)[np.diff(trial) == 0]
    if len(isi) > 1:
        ax_i.hist(isi, bins=np.logspace(-1, 4, 80), color=c)
        ax_i.set_xscale("log")
        ax_i.axvline(2, color="r", ls="--", lw=1)
        ax_i.set_title(f"ISI | <2 ms: {100 * np.mean(isi < 2):.2f} %")
    ax_i.set(xlabel="ISI (ms)", ylabel="Count")

    # Waveform: peak channel (±SD) + other channels in grey
    ptp = np.ptp(T_avg[i], axis=0)
    pk = int(np.argmax(ptp))
    for chn in np.flatnonzero(ptp > 0):
        ax_w.plot(t_ms, T_avg[i][:, chn], color="grey", lw=0.7, alpha=0.6)
    ax_w.plot(t_ms, T_avg[i][:, pk], color=c, lw=2)
    ax_w.fill_between(
        t_ms,
        T_avg[i][:, pk] - T_std[i][:, pk],
        T_avg[i][:, pk] + T_std[i][:, pk],
        color=c,
        alpha=0.25,
    )
    ax_w.set(
        xlabel="ms", ylabel="µV", title=f"Waveform | peak channel {rec.channel_ids[pk]}"
    )

    fig.suptitle(
        f"Unit {u} | {'★ SU' if is_su[i] else 'MU'} | shank {shank[i]} | n={len(d)} | "
        f"SNR {qm.loc[u, 'snr']:.1f} | {qm.loc[u, 'firing_rate']:.2f} Hz",
        color=c,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "unit_plots" / f"unit_{u}.png", dpi=110)
    plt.close(fig)


# --------------------
# SPIKE INTERFACE SUMMARY
# --------------------
an = si.load_sorting_analyzer(OUT / "sorting_analyzer")

# Extensions, die das Summary-Widget typischerweise braucht
an.compute("unit_locations", method="center_of_mass")
an.compute("correlograms", window_ms=50.0, bin_ms=1.0)
an.compute("isi_histograms")
# optional, falls dein Widget die Waveform-Density-Map zeigt (braucht Waveforms, die du schon hast)

(OUT / "unit_summary").mkdir(exist_ok=True)
for u in an.unit_ids:
    w = sw.plot_unit_summary(an, unit_id=u, backend="matplotlib")
    w.figure.savefig(
        OUT / "unit_summary" / f"unit_{u}.png", dpi=110, bbox_inches="tight"
    )
    plt.close(w.figure)


# ==================================================
# 2. SPECTROGRAM PLOT
# ==================================================
