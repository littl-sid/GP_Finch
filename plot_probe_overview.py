"""
plot_probe_overview.py:
Plots probe layout and unit overview figures using settings from settings.py
and figure_config.py without arbitrary scaling adjustments.

- Probe plot (`<OUTPUT_DIR>/probe/rec<REC>_units_on_probe.png` / `.pdf`):
  Electrodes + MU (circles in `sett.petrol`) and SU (diamonds in `sett.gold`)
  with unit IDs inside.
- Unit overview plot (`<OUTPUT_DIR>/overview/rec<REC>_unit<UNIT>_overview.png` / `.pdf`):
  ACG, waveform, electrode template, amplitude over time, and amplitude density
  for selected `(rec_nr, unit_id)` pairs using `sett.gold` for SU and `sett.petrol` for MU.
"""

from __future__ import annotations

from datetime import datetime
import glob
from pathlib import Path

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spikeinterface.full as si

import figure_config as fc
import settings as sett

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
REC_LIST = list(getattr(sett, "REC_LIST", [1, 3, 5, 8, 15]))

# Specify (rec_nr, unit_id) pairs to render in <OUTPUT_DIR>/overview/.
# Leave empty `[]` to plot all units across `REC_LIST`.
TARGET_UNITS: list[tuple[int, int | str]] = [
    (8, 20),
]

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

ACG_WINDOW_MS = 50.0
ACG_BIN_MS = 1.0
DPI = 200


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def get_unit_type_color(is_su: bool):
    """Returns `sett.gold` for single units (SU) and `sett.petrol` for multi units (MU)."""
    return sett.gold if bool(is_su) else sett.petrol


def find_unit_id(available_units, wanted):
    for u in available_units:
        if str(u) == str(wanted):
            return u
    raise KeyError(f"Unit {wanted} not found. Available: {list(available_units)}")


def _spread_unit_positions(
    loc_xy: np.ndarray, shank: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Applies a slight ordered offset in x and y for nearby units so IDs stay legible."""
    x = loc_xy[:, 0].astype(float).copy()
    y = loc_xy[:, 1].astype(float).copy()

    for s in np.unique(shank):
        idx = np.flatnonzero(shank == s)
        if len(idx) == 0:
            continue
        order = idx[np.argsort(y[idx])]
        cluster_id = np.zeros(len(order), dtype=int)
        for k in range(1, len(order)):
            if abs(y[order[k]] - y[order[k - 1]]) < 14.0:
                cluster_id[k] = cluster_id[k - 1]
            else:
                cluster_id[k] = cluster_id[k - 1] + 1

        for cid in np.unique(cluster_id):
            grp = order[cluster_id == cid]
            n_g = len(grp)
            if n_g > 1:
                x[grp] += np.linspace(-18.0, 18.0, n_g)
                y[grp] += (np.arange(n_g) - 0.5 * (n_g - 1)) * 4.5

    return x, y


# ==================================================
# 3. PROBE PLOT (MU = CIRCLE, SU = DIAMOND, ID INSIDE)
# ==================================================
def plot_units_on_probe(
    rec_nr: int,
    uids: list,
    loc_xy: np.ndarray,
    shank: np.ndarray,
    is_su: np.ndarray,
    ch_loc: np.ndarray,
    base_out: Path,
):
    x, y = _spread_unit_positions(loc_xy, shank)
    cols = np.array([get_unit_type_color(flag) for flag in is_su])

    fig, ax = plt.subplots(figsize=(fc.FIG_WIDTH_IN * 0.52, 9.5))
    for spine in ax.spines.values():
        spine.set_visible(True)

    ax.scatter(
        ch_loc[:, 0],
        ch_loc[:, 1],
        marker="s",
        s=110,
        c="#E5E9F0",
        edgecolors="#5C677D",
        linewidths=1.1,
        zorder=1,
    )

    mu_mask = ~is_su
    if np.any(mu_mask):
        ax.scatter(
            x[mu_mask],
            y[mu_mask],
            marker="o",
            s=520,
            c=cols[mu_mask],
            alpha=0.95,
            edgecolors="#111111",
            linewidths=1.2,
            zorder=2,
        )

    if np.any(is_su):
        ax.scatter(
            x[is_su],
            y[is_su],
            marker="D",
            s=560,
            c=cols[is_su],
            alpha=0.96,
            edgecolors="#111111",
            linewidths=1.3,
            zorder=3,
        )

    for i, u in enumerate(uids):
        lbl_str = str(u)
        ax.text(
            x[i],
            y[i],
            lbl_str,
            ha="center",
            va="center",
            fontsize=fc.TEXT_FONTSIZE,
            fontweight=fc.TEXT_FONTWEIGHT,
            color=fc.contrast_text_color(cols[i]),
            zorder=4,
        )

    x_pad = 38.0
    y_pad = 24.0
    x_all = np.r_[ch_loc[:, 0], x]
    y_all = np.r_[ch_loc[:, 1], y]
    ax.set_xlim(float(np.min(x_all)) - x_pad, float(np.max(x_all)) + x_pad)
    ax.set_ylim(float(np.min(y_all)) - y_pad, float(np.max(y_all)) + y_pad)
    ax.set_aspect("equal")

    ax.set(
        xlabel="x [µm]",
        ylabel="y [µm]",
        # title=f"Rec {rec_nr} — Units on probe ({int(is_su.sum())} SU / {len(uids)} units)",
    )
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 6

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            label="Electrode",
            markerfacecolor="#D0D5DD",
            markeredgecolor="#5C677D",
            markeredgewidth=1.0,
            markersize=9,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label="MU",
            markerfacecolor=sett.petrol,
            markeredgecolor="#111111",
            markeredgewidth=1.1,
            markersize=12,
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            label="SU",
            markerfacecolor=sett.gold,
            markeredgecolor="#111111",
            markeredgewidth=1.1,
            markersize=12,
        ),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        fontsize=fc.LEGEND_FONTSIZE,
        handletextpad=0.6,
        labelspacing=0.6,
    )
    fc.style_legend(leg)

    fc.apply_figure_style(fig, [ax])
    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)


# ==================================================
# 4. UNIT OVERVIEW PLOT
# ==================================================
def autocorr_hz(t_s, trial, window_ms=50.0, bin_ms=1.0):
    w = window_ms / 1e3
    edges = np.arange(-window_ms, window_ms + bin_ms, bin_ms)
    order_ = np.argsort(t_s, kind="stable")
    t, k = np.asarray(t_s)[order_], np.asarray(trial)[order_]
    diffs, lag = [], 1
    while lag < len(t):
        dt = t[lag:] - t[:-lag]
        near = dt <= w
        if not near.any():
            break
        diffs.append(dt[near & (k[lag:] == k[:-lag])])
        lag += 1
    dd = np.concatenate(diffs) * 1e3 if diffs else np.array([])
    cnt, _ = np.histogram(np.r_[dd, -dd], edges)
    return edges, cnt / (max(len(t), 1) * bin_ms * 1e-3)


def draw_probe_template(
    ax, T, ch_loc, t_ms, color, width=70.0, height=22.0, min_rel=0.1
):
    tx = t_ms / np.ptp(t_ms) * width
    amp = max(np.abs(T).max(), 1e-9)
    ky = height / amp
    ptp_ch = np.ptp(T, axis=0)
    has_signal = ptp_ch > min_rel * ptp_ch.max()
    pk = int(np.argmax(ptp_ch))

    ax.scatter(
        ch_loc[:, 0],
        ch_loc[:, 1],
        marker="s",
        s=35,
        c="lightgrey",
        edgecolors="grey",
        zorder=1,
    )
    for chn in range(T.shape[1]):
        ax.plot(
            ch_loc[chn, 0] + tx,
            ch_loc[chn, 1] + T[:, chn] * ky,
            color=color if has_signal[chn] else "lightgrey",
            lw=2.2 if chn == pk else 1.1,
            zorder=3 if has_signal[chn] else 2,
        )
    for chn in range(T.shape[1]):
        ax.text(
            ch_loc[chn, 0] + 52,
            ch_loc[chn, 1],
            f"{ptp_ch[chn]:.0f}",
            fontsize=fc.TICK_FONTSIZE,
            fontweight=fc.TICK_FONTWEIGHT,
            va="center",
            color="k" if has_signal[chn] else "grey",
        )
    ax.set_xlim(float(np.min(ch_loc[:, 0])) - 25.0, float(np.max(ch_loc[:, 0])) + 95.0)
    ax.set_aspect("equal")
    ax.set(
        xlabel="x [µm]",
        ylabel="y [µm]",
        title="C | Waveforms on all Electrodes",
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
    is_su,
    rec_nr,
    trial_starts,
    stim_color,
    base_out: Path,
):
    color = get_unit_type_color(is_su)

    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 9.2))
    outer = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.05, 1.15],
        hspace=0.45,
        left=0.055,
        right=0.985,
        top=0.89,
        bottom=0.09,
    )
    top_gs = GridSpecFromSubplotSpec(
        1,
        12,
        subplot_spec=outer[0],
        wspace=0.55,
    )
    bot_gs = GridSpecFromSubplotSpec(
        1,
        12,
        subplot_spec=outer[1],
        wspace=0.18,
    )

    ax_acg = fig.add_subplot(top_gs[0, 0:2])
    ax_w = fig.add_subplot(top_gs[0, 3:5])
    ax_t = fig.add_subplot(top_gs[0, 6:12])
    ax_a = fig.add_subplot(bot_gs[0, 0:10])
    ax_d = fig.add_subplot(bot_gs[0, 10:12], sharey=ax_a)

    if len(d) > 1:
        edges, rate = autocorr_hz(
            d["t_abs_s"].to_numpy(),
            d["trial"].to_numpy(),
            ACG_WINDOW_MS,
            ACG_BIN_MS,
        )
        ax_acg.bar(edges[:-1], rate, width=ACG_BIN_MS, align="edge", color=color)
        ax_acg.axvspan(-2, 2, color="k", alpha=0.12, lw=0)
    ax_acg.set(
        xlabel="Lag [ms]",
        ylabel="Rate [Hz]",
        title="A | Autocorrelogram",
        xlim=(-ACG_WINDOW_MS, ACG_WINDOW_MS),
    )
    ax_acg.xaxis.labelpad = 6
    ax_acg.yaxis.labelpad = 6

    ptp = np.ptp(T, axis=0)
    pk = int(np.argmax(ptp))
    for chn in np.flatnonzero(ptp > 0):
        ax_w.plot(t_ms, T[:, chn], color="grey", lw=0.8, alpha=0.6)
    ax_w.plot(t_ms, T[:, pk], color=color, lw=2.2)
    ax_w.fill_between(
        t_ms,
        T[:, pk] - T_sd[:, pk],
        T[:, pk] + T_sd[:, pk],
        color=color,
        alpha=0.25,
    )
    ax_w.set(xlabel="Time [ms]", ylabel="Amplitude [µV]", title="B | Waveform")
    ax_w.xaxis.labelpad = 6
    ax_w.yaxis.labelpad = 6

    draw_probe_template(ax_t, T_all, ch_loc, t_ms, color)
    ax_t.xaxis.labelpad = 6
    ax_t.yaxis.labelpad = 6

    if len(d):
        ax_a.plot(
            d["t_abs_s"] / 60,
            d["amplitude_uV"],
            ".",
            ms=4.5,
            color="#000000",
            alpha=1.0,
            rasterized=True,
            zorder=2,
        )
        med = d.groupby("trial")["amplitude_uV"].median()
        ax_a.plot(
            trial_starts[med.index.to_numpy()] / 60,
            med.to_numpy(),
            "-",
            color=color,
            lw=4,
            zorder=3,
        )
        ax_d.hist(
            d["amplitude_uV"],
            bins=50,
            orientation="horizontal",
            density=True,
            color=color,
            alpha=0.75,
        )
    ax_a.set(
        xlabel="Time [min]",
        ylabel="|Amplitude| [µV]",
        title="D | Stability",
    )
    ax_a.xaxis.labelpad = 6
    ax_a.yaxis.labelpad = 6
    ax_d.set(xlabel="Density", title="E | Density")
    ax_d.xaxis.labelpad = 6
    plt.setp(ax_d.get_yticklabels(), visible=False)

    # fig.suptitle(
    #     f"Recording {rec_nr} | Unit {u} ({'SU' if is_su else 'MU'})",
    #     color=color,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    #     fontsize=fc.TITLE_FONTSIZE,
    #     y=0.97,
    # )
    fc.apply_figure_style(fig, [ax_acg, ax_w, ax_t, ax_a, ax_d])
    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)


# ==================================================
# 5. MAIN PIPELINE
# ==================================================
def _build_target_map(
    target_units: list[tuple[int, int | str]] | None, rec_list: list[int]
) -> dict[int, list[int | str] | None]:
    """
    Returns a mapping `{rec_nr: wanted_unit_ids_or_None}`.
    `None` means plot all units for that recording.
    """
    if not target_units:
        return {int(r): None for r in rec_list}

    grouped: dict[int, list[int | str]] = {}
    for rec_nr, uid in target_units:
        grouped.setdefault(int(rec_nr), []).append(uid)
    return {r: uids for r, uids in grouped.items()}


def run_plots(
    target_units: list[tuple[int, int | str]] | None = None,
    rec_list: list[int] | None = None,
):
    targets = TARGET_UNITS if target_units is None else target_units
    recs = REC_LIST if rec_list is None else rec_list
    target_map = _build_target_map(targets, recs)

    probe_dir = sett.OUTPUT_DIR / "probe"
    overview_dir = sett.OUTPUT_DIR / "overview"
    probe_dir.mkdir(parents=True, exist_ok=True)
    overview_dir.mkdir(parents=True, exist_ok=True)

    for rec_nr, wanted_units in target_map.items():
        rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
        if not (rec_dir / "sorting_analyzer").exists():
            print(f"Warning: sorting_analyzer not found for rec_{rec_nr} -> skipped.")
            continue

        an = si.load_sorting_analyzer(rec_dir / "sorting_analyzer")
        fs = an.sampling_frequency
        rec = an.recording

        qm = pd.read_csv(rec_dir / "quality_metrics.csv", index_col=0)
        qm["single_unit"] = qm["single_unit"].astype(bool)

        df = pd.read_csv(rec_dir / f"spike_times_{rec_nr}.csv")
        tr = pd.read_csv(rec_dir / "trials.csv")

        if "start_s" in tr.columns:
            trial_starts = tr["start_s"].to_numpy()
        else:

            def file_time(f):
                return datetime.strptime(
                    Path(f).stem.split("_", 1)[-1][-13:], "%y%m%d_%H%M%S"
                )

            ds = sorted(
                glob.glob(f"GP_finch/data/recording_{rec_nr}/*/*/*.rhd"), key=file_time
            )
            trial_starts = np.array(
                [(file_time(f) - file_time(ds[0])).total_seconds() for f in ds]
            )

        all_stims = sorted(s for s in tr["stim"].unique() if s != "unknown")
        if hasattr(sett, "make_stim_colors"):
            stim_color = sett.make_stim_colors(all_stims)
        elif hasattr(sett, "build_stim_colors"):
            stim_color = sett.build_stim_colors(tr)
        else:
            stim_color = {s: sett.petrol for s in all_stims}
        stim_color["unknown"] = (0.6, 0.6, 0.6)

        uids = list(an.unit_ids)
        is_su = qm.loc[uids, "single_unit"].to_numpy(dtype=bool)
        shank = qm.loc[uids, "shank"].astype(int).to_numpy()

        an.compute("unit_locations", method="center_of_mass")
        loc_xy = an.get_extension("unit_locations").get_data()[:, :2]
        ch_loc = rec.get_channel_locations()

        plot_units_on_probe(
            rec_nr=rec_nr,
            uids=uids,
            loc_xy=loc_xy,
            shank=shank,
            is_su=is_su,
            ch_loc=ch_loc,
            base_out=probe_dir / f"rec{rec_nr}_units_on_probe",
        )

        if wanted_units is None:
            selected_indices = list(range(len(uids)))
        else:
            selected_indices = []
            for wu in wanted_units:
                matched_u = find_unit_id(uids, wu)
                selected_indices.append(uids.index(matched_u))

        if not selected_indices:
            continue

        tmpl = an.get_extension("templates")
        T_avg, T_std = tmpl.get_data(operator="average"), tmpl.get_data(operator="std")
        t_ms = np.arange(T_avg.shape[1]) / fs * 1e3 - tmpl.params["ms_before"]

        an_d = si.create_sorting_analyzer(
            an.sorting, rec, sparse=False, format="memory"
        )
        an_d.compute("random_spikes", seed=0)
        an_d.compute("waveforms")
        an_d.compute("templates")
        T_all = an_d.get_extension("templates").get_data(operator="average")

        if SHOW_STIMS:
            sel = [s for s in SHOW_STIMS if s in set(tr["stim"])]
        else:
            sel = all_stims

        for idx in selected_indices:
            u = uids[idx]
            su_flag = bool(is_su[idx])
            plot_unit_overview(
                u=u,
                d=df[df["unit_id"].astype(str) == str(u)],
                T=T_avg[idx],
                T_sd=T_std[idx],
                T_all=T_all[idx],
                t_ms=t_ms,
                ch_loc=ch_loc,
                tr=tr,
                sel=sel,
                is_su=su_flag,
                rec_nr=rec_nr,
                trial_starts=trial_starts,
                stim_color=stim_color,
                base_out=overview_dir / f"rec{rec_nr}_unit{u}_overview",
            )


if __name__ == "__main__":
    run_plots()
