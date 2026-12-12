import colorsys
import glob
from datetime import datetime
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython import embed

import spikeinterface.full as si
import spikeinterface.widgets as sw

"""
REC & OUT has to be the same as in spso_main.py !!!
SHOW_STIMS: stimuli that appear in the RASTER of unit_overview (order = row order).
"""

REC = 5
OUT = Path(f"GP_finch/sorting_results/rec_{REC}")
(OUT / "unit_plots").mkdir(parents=True, exist_ok=True)

# Stimuli to show in the unit_overview raster. None = all stimuli (except "unknown")
SHOW_STIMS = [
    "bk06pk06_BOS",
    "bk06pk06_rBOS",
    "bk06pk06_chunk_del",
    "bk06pk06_intro",
    "or12wh12_BOS",
    "or12wh12_rBOS",
    "or12wh12_chunk_del_corr",
    "or12wh12_intro",
]

# Stimulus colours (assigned in this order to the stimuli, sorted by name)
STIM_PALETTE = {
    "choc": "#472C1C",
    "gold": "#D99B26",
    "sand": "#E5C38E",
    "orange": "#A74010",
    "blue": "#667085",
    "rust": "#5E0A0A",
}


BIN_S = 0.05  # PSTH bin width (s)
ACG_WINDOW_MS = 50.0  # autocorrelogram: +- window (ms)
ACG_BIN_MS = 1.0  # autocorrelogram: bin width (ms)
RASTER_PRE_S = 1.0  # raster/PSTH: seconds shown BEFORE stimulus onset
RASTER_POST_S = 3.0  # raster/PSTH: seconds shown AFTER the longest stimulus ends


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
# 2. COLOURS (one fixed colour per stimulus, one per unit, for the whole script)
# ==================================================
def _mix(c, other, f):
    """Mix colour c with `other`; f = share of `other` (0..1)."""
    a, b = np.array(mcolors.to_rgb(c)), np.array(mcolors.to_rgb(other))
    return tuple(a * (1 - f) + b * f)


def _variant(c):
    """Extra colour if there are more stimuli than palette colours:
    dark colours get lightened, light colours get darkened."""
    r, g, b = mcolors.to_rgb(c)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return _mix(c, "white", 0.45) if lum < 0.3 else _mix(c, "black", 0.35)


_base = [mcolors.to_rgb(c) for c in STIM_PALETTE.values()]
_colors = _base + [_variant(c) for c in _base]

# Based on ALL trials (before any selection), so a stimulus keeps its colour
all_stims = sorted(s for s in tr["stim"].unique() if s != "unknown")
if len(all_stims) > len(_colors):
    print(
        f"WARNING: {len(all_stims)} stimuli but only {len(_colors)} colours -> colours repeat"
    )
stim_color = {s: _colors[i % len(_colors)] for i, s in enumerate(all_stims)}
stim_color["unknown"] = (0.6, 0.6, 0.6)

uids = list(an.unit_ids)
unit_color = {
    u: colorsys.hls_to_rgb((i * 0.618034) % 1, 0.45, 0.8) for i, u in enumerate(uids)
}
is_su = qm.loc[uids, "single_unit"].to_numpy(dtype=bool)
shank = qm.loc[uids, "shank"].astype(int).to_numpy()

# ==================================================
# 3. PLOT ELECTRODES & UNITS
# ==================================================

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

# ==================================================
# 4. PLOT SUMMARIES
# ==================================================

# --------------------
# FIRST SUMMARY
# --------------------

# ---- Raster layout: trials grouped by stimulus ----
order = tr.sort_values(["stim", "trial"]).reset_index(drop=True)
row_of_trial = np.empty(len(tr), dtype=int)
row_of_trial[order["trial"].to_numpy()] = np.arange(len(tr))
n_per_stim = order.groupby("stim", sort=False).size()
stims = list(n_per_stim.index)
bounds = np.r_[0, np.cumsum(n_per_stim.to_numpy())]
centers = (bounds[:-1] + bounds[1:]) / 2 - 0.5
stim_len = order["stim_dur_s"].fillna(0).to_numpy()
max_dur = np.nanmax(tr["stim_dur_s"]) if tr["stim_dur_s"].notna().any() else 2.0
xlo, xhi = -RASTER_PRE_S, max_dur + RASTER_POST_S
bins = np.arange(xlo, xhi + BIN_S, BIN_S)

# ---- Figure per unit: raster+PSTH | amplitude | ISI | waveform ----
(OUT / "unit_plots").mkdir(exist_ok=True)
tmpl = an.get_extension("templates")
T_avg, T_std = tmpl.get_data(operator="average"), tmpl.get_data(operator="std")
t_ms = np.arange(T_avg.shape[1]) / fs * 1e3 - tmpl.params["ms_before"]

# Dense templates (all 16 electrodes) for DISPLAY only. The saved analyzer is sparse
# (templates only near the peak channel, zeros elsewhere), so signal that a unit also
# has on a neighbouring shank would not show up. Same spike times, same unit IDs.
an_d = si.create_sorting_analyzer(an.sorting, rec, sparse=False, format="memory")
an_d.compute("random_spikes", seed=0)
an_d.compute("waveforms")
an_d.compute("templates")
T_all = an_d.get_extension("templates").get_data(
    operator="average"
)  # units x samples x channels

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
    for lbl, s in zip(ax_r.get_yticklabels(), stims):
        lbl.set_color(stim_color[s])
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
# GOOD SUMMARY -> UNIT OVERVIEW
# --------------------
def autocorr_hz(t_s, trial, window_ms=50.0, bin_ms=1.0):
    """Autocorrelogram in Hz. Only spike pairs inside the SAME trial are counted
    (trial boundaries are jumps in the data). Returns (bin edges in ms, rate in Hz)."""
    w = window_ms / 1e3
    edges = np.arange(-window_ms, window_ms + bin_ms, bin_ms)
    order_ = np.argsort(t_s, kind="stable")
    t, k = np.asarray(t_s)[order_], np.asarray(trial)[order_]
    diffs, lag = [], 1
    while lag < len(t):
        dt = t[lag:] - t[:-lag]
        near = dt <= w
        if not near.any():  # t is sorted: larger lags cannot be closer
            break
        diffs.append(dt[near & (k[lag:] == k[:-lag])])
        lag += 1
    dd = np.concatenate(diffs) * 1e3 if diffs else np.array([])
    cnt, _ = np.histogram(np.r_[dd, -dd], edges)  # symmetric
    return edges, cnt / (max(len(t), 1) * bin_ms * 1e-3)


def draw_probe_template(
    ax, T, ch_loc, t_ms, color, width=70.0, height=22.0, min_rel=0.1
):
    """Template of ONE unit (T: samples x channels), drawn at the position of
    every electrode. Same amplitude scale on all channels."""
    tx = t_ms / np.ptp(t_ms) * width  # µm; spike peak (t = 0) sits at the electrode x
    amp = max(np.abs(T).max(), 1e-9)
    ky = height / amp  # µm on the plot per µV
    # colour only channels with at least min_rel x the largest peak-to-peak (display only)
    has_signal = np.ptp(T, axis=0) > min_rel * np.ptp(T, axis=0).max()
    pk = int(np.argmax(np.ptp(T, axis=0)))
    ax.scatter(
        ch_loc[:, 0],
        ch_loc[:, 1],
        marker="s",
        s=25,
        c="lightgrey",
        edgecolors="grey",
        zorder=1,
    )
    for chn in range(T.shape[1]):
        ax.plot(
            ch_loc[chn, 0] + tx,
            ch_loc[chn, 1] + T[:, chn] * ky,
            color=color if has_signal[chn] else "lightgrey",
            lw=2.0 if chn == pk else 1.0,
            zorder=3 if has_signal[chn] else 2,
        )
        ptp_ch = np.ptp(T, axis=0)
    for chn in range(T.shape[1]):
        ax.text(
            ch_loc[chn, 0] + 50,
            ch_loc[chn, 1],
            f"{ptp_ch[chn]:.0f}",
            fontsize=6,
            va="center",
            color="k" if has_signal[chn] else "grey",
        )
    ax.set_aspect("equal")
    ax.set(
        xlabel="x (µm)",
        ylabel="y (µm)",
        title=f"Template on all electrodes (max {amp:.0f} µV; numbers = ptp µV)",
    )


def plot_unit_overview(
    u,
    d,
    T,
    T_sd,
    T_all,
    t_ms,
    ch_loc,
    tr,
    sel,
    color,
    is_su,
    rec_nr,
    trial_starts,
    stim_color,
    out_file,
):
    # ---- raster layout: only the selected stimuli, in the order of `sel` ----
    parts = [
        tr[(tr["stim"] == s) & tr["onset_s"].notna()].sort_values("trial") for s in sel
    ]
    ov = pd.concat(parts) if parts else tr.iloc[0:0]
    row_of = {int(t): r for r, t in enumerate(ov["trial"])}
    n_per = ov.groupby("stim", sort=False).size()
    ov_stims = list(n_per.index)
    bnd = np.r_[0, np.cumsum(n_per.to_numpy())]
    ctr = (bnd[:-1] + bnd[1:]) / 2 - 0.5
    dur_ok = ov["stim_dur_s"].notna().any() if len(ov) else False
    xl_lo = -RASTER_PRE_S
    xl_hi = (np.nanmax(ov["stim_dur_s"]) if dur_ok else 2.0) + RASTER_POST_S

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 12, height_ratios=[2.3, 1.1, 1.1])
    ax_r = fig.add_subplot(gs[0, :])
    ax_acg = fig.add_subplot(gs[1, 0:3])
    ax_w = fig.add_subplot(gs[1, 3:6])
    ax_t = fig.add_subplot(gs[1, 6:12])
    ax_a = fig.add_subplot(gs[2, 0:10])
    ax_d = fig.add_subplot(gs[2, 10:12], sharey=ax_a)

    # ---- raster (colour = stimulus) ----
    if len(ov):
        ax_r.barh(
            np.arange(len(ov)),
            ov["stim_dur_s"].fillna(0).to_numpy(),
            left=0,
            height=1,
            color=[stim_color[s] for s in ov["stim"]],
            alpha=0.15,
            linewidth=0,
        )
        d_sel = d[d["trial"].isin(row_of)]
        for s in ov_stims:
            sub = d_sel[d_sel["stim"] == s]
            ax_r.plot(
                sub["t_rel_onset_s"],
                sub["trial"].map(row_of),
                "|",
                color=stim_color[s],
                ms=4,
                mew=0.8,
            )
        ax_r.hlines(bnd[1:-1] - 0.5, xl_lo, xl_hi, color="k", lw=0.6)
        ax_r.set_yticks(ctr, ov_stims, fontsize=8)
        for lbl, s in zip(ax_r.get_yticklabels(), ov_stims):
            lbl.set_color(stim_color[s])
        ax_r.set(xlim=(xl_lo, xl_hi), ylim=(len(ov) - 0.5, -0.5))
    else:
        ax_r.text(
            0.5,
            0.5,
            "no trials for the selected stimuli",
            ha="center",
            transform=ax_r.transAxes,
        )
    ax_r.set(xlabel="Time rel. onset (s)", title="Raster (selected stimuli)")

    # ---- autocorrelogram ----
    if len(d) > 1:
        edges, rate = autocorr_hz(
            d["t_abs_s"].to_numpy(), d["trial"].to_numpy(), ACG_WINDOW_MS, ACG_BIN_MS
        )
        ax_acg.bar(edges[:-1], rate, width=ACG_BIN_MS, align="edge", color=color)
        ax_acg.axvspan(-1.5, 1.5, color="red", alpha=0.12, lw=0)  # refractory period
    ax_acg.set(
        xlabel="Lag (ms)",
        ylabel="Rate (Hz)",
        title="Autocorrelogram",
        xlim=(-ACG_WINDOW_MS, ACG_WINDOW_MS),
    )

    # ---- waveform: peak channel (+-SD), other channels grey ----
    ptp = np.ptp(T, axis=0)
    pk = int(np.argmax(ptp))
    for chn in np.flatnonzero(ptp > 0):
        ax_w.plot(t_ms, T[:, chn], color="grey", lw=0.7, alpha=0.6)
    ax_w.plot(t_ms, T[:, pk], color=color, lw=2)
    ax_w.fill_between(
        t_ms, T[:, pk] - T_sd[:, pk], T[:, pk] + T_sd[:, pk], color=color, alpha=0.25
    )
    ax_w.set(xlabel="ms", ylabel="µV", title=f"Waveform | peak channel {pk}")

    # ---- template on all electrodes ----
    draw_probe_template(ax_t, T_all, ch_loc, t_ms, color)

    # ---- amplitude over time + amplitude density next to it ----
    if len(d):
        ax_a.plot(
            d["t_abs_s"] / 60,
            d["amplitude_uV"],
            ".",
            ms=2,
            color=color,
            alpha=0.3,
            rasterized=True,
        )
        med = d.groupby("trial")["amplitude_uV"].median()
        ax_a.plot(trial_starts[med.index.to_numpy()] / 60, med.to_numpy(), "k-", lw=1)
        ax_d.hist(
            d["amplitude_uV"],
            bins=50,
            orientation="horizontal",
            density=True,
            color=color,
            alpha=0.7,
        )
    ax_a.set(
        xlabel="Time since first file (min)",
        ylabel="|Amplitude| (µV)",
        title="Amplitude over time",
    )
    ax_d.set(xlabel="Density", title="Amplitude density")
    plt.setp(ax_d.get_yticklabels(), visible=False)

    fig.suptitle(
        f"Recording {rec_nr} | Unit {u} | {'Single unit (SU)' if is_su else 'Multi-unit (MU)'}",
        color=color,
        fontweight="bold",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_file, dpi=110)
    plt.close(fig)


(OUT / "unit_overview").mkdir(exist_ok=True)
ch_loc = rec.get_channel_locations()
if SHOW_STIMS:
    sel = [s for s in SHOW_STIMS if s in set(tr["stim"])]
    for s in SHOW_STIMS:
        if s not in sel:
            print(f"WARNING: stimulus '{s}' not found in trials, skipped")
else:
    sel = all_stims

for i, u in enumerate(uids):
    plot_unit_overview(
        u,
        df[df["unit_id"] == u],
        T_avg[i],
        T_std[i],
        T_all[i],
        t_ms,
        ch_loc,
        tr,
        sel,
        unit_color[u],
        bool(is_su[i]),
        REC,
        trial_starts,
        stim_color,
        OUT / "unit_overview" / f"unit_{u}.png",
    )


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
# TESTS
# ==================================================

tmpl = T_all  # dicht: alle 16 Elektroden (der gespeicherte Analyzer ist sparse)
uids = list(an.unit_ids)
ms_before = an.get_extension("templates").params["ms_before"]
t_ms = np.arange(tmpl.shape[1]) / fs * 1e3 - ms_before

ptp_all = np.ptp(tmpl, axis=1)  # units x channels
present = ptp_all > 0.1 * ptp_all.max(
    axis=1, keepdims=True
)  # >= 10 % des stärksten Kanals
ch_loc = rec.get_channel_locations()
xs = np.unique(ch_loc[:, 0])  # Shanks von links nach rechts
ys = np.unique(ch_loc[:, 1])[::-1]  # Tiefe, tiefster Kontakt (groesstes y) oben

fig, axes = plt.subplots(
    len(ys),
    len(xs),
    figsize=(3.2 * len(xs), 2.2 * len(ys)),
    sharex=True,
    sharey=True,
    squeeze=False,
)
for ax in axes.ravel():
    ax.axis("off")  # unbelegte Felder bleiben leer

for ch in range(tmpl.shape[2]):
    r = int(np.flatnonzero(ys == ch_loc[ch, 1])[0])
    c = int(np.flatnonzero(xs == ch_loc[ch, 0])[0])
    ax = axes[r, c]
    ax.axis("on")
    for i, u in enumerate(uids):
        if present[i, ch]:
            ax.plot(t_ms, tmpl[i, :, ch], color=unit_color[u], lw=1.2, label=str(u))
    ax.set_title(f"x={int(ch_loc[ch, 0])}, y={int(ch_loc[ch, 1])} µm", fontsize=8)
    ax.legend(fontsize=6, ncol=2, loc="lower right")

fig.supxlabel("ms")
fig.supylabel("µV")
fig.tight_layout()
fig.savefig(OUT / "templates_per_electrode.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ==================================================
# 5. SPECTROGRAM PLOT
# ==================================================
