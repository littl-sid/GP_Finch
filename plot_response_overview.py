"""
plot_response_overview.py:
Generates response overview figures per recording and unit:
  - Single-stimulus overview (spectrogram / raster / PSTH, legend right of PSTH)
  - Pairwise BOS vs. stimulus comparison panels (syllables / raster / PSTH for BOS + X)
  - Combined multi-stimulus comparison panel (syllables / raster / PSTH for BOS + all selected X)

Uses settings.py, stim_audio.py, and figure_config.py without arbitrary
scaling or font overrides. Saves PNG and PDF files to:
  <OUTPUT_DIR>/response_overview/
"""

from __future__ import annotations

import re

from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
REC = 8
UNIT: int | list[int] | None = 5  # int, list of ints, or None for all units in REC

# REC,UNIT: 3,11 5,7 8,5

PLOT_STIMS: list[str] = ["BOS", "rBOS", "deletion", "intro rep"]
FIG1_STIMS: list[str] = list(PLOT_STIMS)
PAIR_COMPARE_STIMS: list[str] = [s for s in PLOT_STIMS if s != "BOS"]
ALL_COMPARE_STIMS: list[str] = list(PLOT_STIMS)

# PSTH binning [s] and Gaussian smoothing sigma [s] (0.0 disables smoothing)
# PSTH_BIN_S: float = float(getattr(sett, "BIN_S", 0.05))
# GAUSSIAN_BLUR_S: float = float(getattr(sett, "SMOOTH_SEM_BIN_S", 0.05))

PSTH_BIN_S = 0.05
GAUSSIAN_BLUR_S = 0.05


SHARED_LEFT = 0.12
SHARED_RIGHT = 0.965
SHARED_WSPACE = 0.02
SHARED_CBAR_RATIO = 0.02
YLABEL_FIG_X = 0.015
PANEL_LEGEND_WIDTH_RATIO = 0.075
PANEL_FIG_WIDTH_IN = 26.0

PRE_FIG1_S = 2.0
POST_FIG1_S = 2.0
PRE_PANEL_S = 2.0
POST_PANEL_S = 2.0

XLABEL = "Time rel. Onset [s]"
PAST_GRAY_COLOR = "#D0D5DD"
TRIAL_MARK_COLOR = "w"

DPI = 200
SHOW_PLOT = False


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).strip()).strip("_") or "stim"


def _active_stims(tr: pd.DataFrame, wanted: list[str]) -> list[str]:
    avail = set(sett.eval_keys(tr))
    return [s for s in wanted if s in avail]


def _resolve_units(
    unit_cfg: int | list[int] | None, available_units: list[int]
) -> list[int]:
    if unit_cfg is None:
        return list(available_units)
    wanted = (
        [int(unit_cfg)]
        if isinstance(unit_cfg, (int, np.integer))
        else [int(u) for u in unit_cfg]
    )
    missing = [u for u in wanted if u not in available_units]
    if missing:
        raise ValueError(
            f"Requested unit(s) {missing} not found in available units {available_units}."
        )
    return wanted


def _select_syllables_for_stim(
    syl_all: pd.DataFrame | None, stim_key: str
) -> pd.DataFrame:
    """Selects syllable rows for `stim_key`, including `'intro'` fallback for `'intro rep'`."""
    if syl_all is None or len(syl_all) == 0:
        return pd.DataFrame()

    candidates = [stim_key]
    if stim_key == "intro rep":
        candidates.append("intro")
    elif stim_key == "intro":
        candidates.append("intro rep")

    for cand in candidates:
        sub = syl_all[syl_all["stim"] == cand]
        if len(sub) > 0:
            if "used" in sub.columns:
                used_sub = sub[sub["used"].astype(bool)]
                if len(used_sub) > 0:
                    return used_sub
            return sub
    return pd.DataFrame()


def _intro_rep_split_times(
    syl_all: pd.DataFrame | None,
    stim_key: str,
    shift_s: float,
    stim_dur: float,
) -> tuple[float | None, float | None]:
    """
    Returns two aligned timestamps placed between the end of a `z` bout and the
    start of the next `i` bout (`z -> i` transitions), separating the 3 repeated
    `intro rep` cycles.
    """
    if stim_key != "intro rep":
        return None, None

    s = _select_syllables_for_stim(syl_all, stim_key)
    if len(s) >= 3 and "label" in s.columns:
        s_sorted = s.sort_values("t_on_s").reset_index(drop=True)
        labels = [str(lbl).strip().lower() for lbl in s_sorted["label"]]
        t_ons = s_sorted["t_on_s"].to_numpy(dtype=float) - shift_s
        t_offs = s_sorted["t_off_s"].to_numpy(dtype=float) - shift_s

        z_to_i_splits: list[float] = []
        for idx in range(len(labels) - 1):
            if labels[idx] == "z" and labels[idx + 1] == "i":
                split_t = 0.5 * (t_offs[idx] + t_ons[idx + 1])
                if np.isfinite(split_t):
                    z_to_i_splits.append(float(split_t))

        if len(z_to_i_splits) >= 2:
            return z_to_i_splits[0], z_to_i_splits[1]
        if len(z_to_i_splits) == 1:
            return z_to_i_splits[0], None

    if stim_dur is not None and np.isfinite(stim_dur) and stim_dur > 0:
        return float(stim_dur / 3.0), float(2.0 * stim_dur / 3.0)
    return None, None


def _set_aligned_ylabel(fig, ax, text: str, x_fig: float = YLABEL_FIG_X):
    """Places a Y-axis label at a shared horizontal position in figure coordinates."""
    ax.set_ylabel("")
    pos = ax.get_position()
    y_mid = 0.5 * (pos.y0 + pos.y1)
    fig.text(
        x_fig,
        y_mid,
        text,
        ha="center",
        va="center",
        rotation=90,
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
    )


def _style_colorbar(cbar):
    """Applies typography from figure_config to a colorbar."""
    if cbar is None:
        return
    cbar.ax.tick_params(labelsize=fc.TICK_FONTSIZE, colors="k")
    for t_lbl in cbar.ax.get_yticklabels():
        t_lbl.set_fontsize(fc.TICK_FONTSIZE)
        t_lbl.set_fontweight(fc.TICK_FONTWEIGHT)
        t_lbl.set_color("k")
    cbar.set_label(
        cbar.ax.get_ylabel() or "Power [dB]",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
    )


def song_bounds(
    syl_all: pd.DataFrame | None,
    key: str,
    fallback_start: float = 0.0,
    fallback_end: float | None = None,
) -> tuple[float, float | None]:
    """Returns (song_start, song_end) from first and last syllable of stimulus, or fallback."""
    sub = _select_syllables_for_stim(syl_all, key)
    if len(sub) > 0:
        s0 = float(sub["t_on_s"].min())
        s1 = float(sub["t_off_s"].max())
        if np.isfinite(s0) and np.isfinite(s1) and s1 > s0:
            return s0, s1
    return fallback_start, fallback_end


def aligned_stim_window(
    syl_all: pd.DataFrame | None,
    key: str,
    sub: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """
    Returns (raw_s0, raw_s1, align_shift, stim_dur_aligned), aligning
    stimulus onset to 0.0 and offset to stim_dur_aligned.
    """
    dur = sett.median_dur(sub, sett.FALLBACK_STIM_DUR_S)
    s0, s1 = song_bounds(syl_all, key, fallback_start=0.0, fallback_end=dur)
    if s0 is None or not np.isfinite(s0):
        s0 = 0.0
    if s1 is None or not np.isfinite(s1) or s1 <= s0:
        s1 = s0 + max(float(dur), 0.1)
    return float(s0), float(s1), float(s0), float(s1 - s0)


_TRIAL_SRC_PRINTED: set[str] = set()


def _wav_duration_s(raw: str) -> float | None:
    """Returns the duration of the stimulus WAV file in seconds (None if not found)."""
    try:
        wav, _ = sa.find_stim_files(raw)
        if wav is None or not wav.exists():
            return None
        sr, y = wavfile.read(wav)
        return float(len(y) / sr)
    except Exception as e:
        print(f"  WAV duration lookup for {raw} failed: {e!r}")
        return None


def trial_bounds(
    sub: pd.DataFrame,
    key: str,
    syl_all: pd.DataFrame | None,
    stim_dur: float,
) -> tuple[float | None, float | None]:
    """
    Returns trial onset/offset including pre/post pauses relative to aligned
    song onset (0.0) and offset (stim_dur).
    """
    raw = sa.raw_stim_name(sub.assign(stim=sub["stim"]), key) if len(sub) else None
    if raw is None:
        raw = str(sub["stim"].value_counts().index[0]) if len(sub) else None
    if raw is None:
        return None, None

    pre, post = sett.get_stim_trim_s(raw, default_pre=np.nan, default_post=np.nan)
    if np.isfinite(pre) and np.isfinite(post):
        if raw not in _TRIAL_SRC_PRINTED:
            print(
                f"  trial bounds {key}: pre={pre:.3f}s post={post:.3f}s (stim_pauses.csv)"
            )
            _TRIAL_SRC_PRINTED.add(raw)
        return -float(pre), float(stim_dur) + float(post)

    if syl_all is not None and len(syl_all) > 0 and "wav_on_s" in syl_all.columns:
        g = _select_syllables_for_stim(syl_all, key)
        wav_dur = _wav_duration_s(raw)
        if len(g) > 0 and wav_dur is not None:
            w0 = float(g["wav_on_s"].min())
            if raw not in _TRIAL_SRC_PRINTED:
                print(
                    f"  trial bounds {key}: from WAV ({wav_dur:.2f}s, first syllable at {w0:.3f}s)"
                )
                _TRIAL_SRC_PRINTED.add(raw)
            return -w0, wav_dur - w0

    if raw not in _TRIAL_SRC_PRINTED:
        print(
            f"  trial bounds {key}: no pauses in STIM_PAD_CSV and no WAV -> no markers"
        )
        _TRIAL_SRC_PRINTED.add(raw)
    return None, None


def compute_trial_rates(
    spikes_by_trial,
    trial_ids,
    bin_edges,
    bin_s,
    smooth_s=0.0,
    shift_s: float = 0.0,
    valid_max_t: float | None = None,
):
    """Mean [Hz] and SEM [Hz] across trials for each bin."""
    n_trials, n_bins = len(trial_ids), len(bin_edges) - 1
    if n_trials == 0:
        empty = np.full(n_bins, np.nan)
        return empty, empty

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    valid_mask = (
        np.ones(n_bins, dtype=bool)
        if valid_max_t is None
        else (bin_centers <= valid_max_t + 1e-12)
    )

    rates = np.zeros((n_trials, n_bins), dtype=float)
    for i, tid in enumerate(trial_ids):
        t = spikes_by_trial.get(int(tid), np.empty(0, dtype=float)) - shift_s
        cnt, _ = np.histogram(t, bins=bin_edges)
        r = cnt / bin_s
        rates[i] = (
            gaussian_filter1d(r, smooth_s / bin_s, mode="nearest")
            if (smooth_s is not None and smooth_s > 0)
            else r
        )

    mean_v = rates.mean(0)
    sem_v = (
        rates.std(0, ddof=1) / np.sqrt(n_trials) if n_trials > 1 else np.zeros(n_bins)
    )
    mean_v = np.where(valid_mask, mean_v, np.nan)
    sem_v = np.where(valid_mask, sem_v, np.nan)
    return mean_v, sem_v


def draw_aligned_bounds(ax, stim_dur: float, color="k", alpha=0.85, on_spec=False):
    """Draws dashed vertical lines at aligned onset (0.0) and stimulus end (stim_dur)."""
    c = "w" if on_spec else color
    ax.axvline(0.0, color=c, ls="--", lw=3.0, alpha=alpha, zorder=5)
    if stim_dur is not None and np.isfinite(stim_dur) and stim_dur > 0:
        ax.axvline(stim_dur, color=c, ls="--", lw=3.0, alpha=alpha, zorder=5)


def draw_local_vlines(
    ax,
    x_val: float | None,
    y_low: float,
    y_high: float,
    color="k",
    ls="--",
    lw=3.0,
):
    """Draws a vertical line strictly within [y_low, y_high] in data coordinates."""
    if x_val is None or not np.isfinite(x_val) or y_high <= y_low:
        return
    ax.plot(
        [x_val, x_val],
        [y_low, y_high],
        color=color,
        ls=ls,
        lw=lw,
        solid_capstyle="butt",
        zorder=5,
    )


def draw_colored_y_labels(ax, y_coords, labels, colors, x_offset: float = -0.008):
    """Draws colored stimulus labels to the left of an axis independent of tick marks."""
    ax.set_yticks([])
    ax.tick_params(axis="y", which="both", length=0)
    trans = ax.get_yaxis_transform()
    for y_val, txt, col in zip(y_coords, labels, colors):
        ax.text(
            x_offset,
            y_val,
            txt,
            transform=trans,
            ha="right",
            va="center",
            color=col,
            fontweight=fc.TICK_FONTWEIGHT,
            fontsize=fc.TICK_FONTSIZE,
            clip_on=False,
        )


def plot_spec(
    ax,
    cax,
    entry,
    xlo,
    xhi,
    stim_dur,
    syl,
    shift_s: float = 0.0,
    trial_on: float | None = None,
    trial_off: float | None = None,
):
    """Plots ADC spectrogram aligned to stimulus onset = 0 with syllable labels above."""
    ax.set_facecolor(plt.get_cmap(sett.SPEC_CMAP)(0.0))
    cbar = None
    if entry is None:
        ax.text(
            0.5,
            0.5,
            "No stimulus ADC signal found",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="w",
        )
        if cax is not None:
            cax.axis("off")
    else:
        S = entry["spec_S"]
        t_aligned = np.asarray(entry["spec_t"], dtype=float) - shift_s
        mesh = ax.pcolormesh(
            t_aligned,
            entry["spec_f"],
            S,
            shading="auto",
            cmap=sett.SPEC_CMAP,
            vmin=np.percentile(S, 10),
            vmax=np.percentile(S, 99.5),
        )
        if cax is not None:
            cbar = ax.figure.colorbar(mesh, cax=cax)
            cbar.set_label("Power [dB]")

    draw_aligned_bounds(ax, stim_dur, alpha=0.92, on_spec=True)
    for x_tr in (trial_on, trial_off):
        if x_tr is not None and np.isfinite(x_tr):
            ax.axvline(x_tr, color=TRIAL_MARK_COLOR, ls=":", lw=3.0, zorder=5)
    ax.set_ylim(sett.SPEC_F_MIN_HZ / 1000, sett.SPEC_F_MAX_HZ / 1000)
    ax.set_ylabel("Freq [kHz]")

    if syl is not None and len(syl) > 0:
        syl_shifted = syl.copy()
        syl_shifted["t_on_s"] = syl_shifted["t_on_s"] - shift_s
        syl_shifted["t_off_s"] = syl_shifted["t_off_s"] - shift_s
        sa.draw_syllable_labels(ax, syl_shifted, xlo, xhi)

    return cbar


def hide_inner_xlabels(axes):
    for a in axes:
        a.tick_params(labelbottom=False)


# ==================================================
# FIGURE 1: SINGLE-STIMULUS RESPONSE OVERVIEW
# ==================================================
def plot_fig1_single(
    rec_nr, u, is_su, ucol, stim_col, stim_key, sub, spikes, cache, syl_all, base_out
):
    lab = sett.display_name(stim_key)
    col = stim_col.get(stim_key, ucol)
    _, _, shift_s, stim_dur = aligned_stim_window(syl_all, stim_key, sub)

    xlo = -PRE_FIG1_S
    xhi = stim_dur + POST_FIG1_S
    bin_s = max(float(PSTH_BIN_S), 1e-4)
    edges = np.arange(xlo, xhi + bin_s, bin_s)
    centers = 0.5 * (edges[:-1] + edges[1:])

    trial_ids = sub["trial"].to_numpy()
    m, s = compute_trial_rates(
        spikes,
        trial_ids,
        edges,
        bin_s,
        GAUSSIAN_BLUR_S,
        shift_s=shift_s,
        valid_max_t=xhi,
    )
    max_psth_y = (
        max(1.0, float(np.nanmax(m + s)) * 1.18)
        if len(trial_ids) and np.any(np.isfinite(m + s))
        else 1.0
    )

    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 10.2))
    gs = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[1, SHARED_CBAR_RATIO],
        height_ratios=[1.45, 2.20, 1.95],
        hspace=0.18,
        wspace=SHARED_WSPACE,
        left=SHARED_LEFT,
        right=SHARED_RIGHT,
        top=0.88,
        bottom=0.115,
    )

    a_s = fig.add_subplot(gs[0, 0])
    a_r = fig.add_subplot(gs[1, 0], sharex=a_s)
    a_p = fig.add_subplot(gs[2, 0], sharex=a_s)
    cax = fig.add_subplot(gs[0, 1])
    leg_ax = fig.add_subplot(gs[2, 1])
    leg_ax.axis("off")

    syl_stim = _select_syllables_for_stim(syl_all, stim_key)
    cbar = plot_spec(
        a_s,
        cax,
        cache.get(stim_key),
        xlo,
        xhi,
        stim_dur,
        syl_stim if len(syl_stim) else None,
        shift_s=shift_s,
        trial_on=trial_bounds(sub, stim_key, syl_all, stim_dur)[0],
        trial_off=trial_bounds(sub, stim_key, syl_all, stim_dur)[1],
    )

    for r_i, tid in enumerate(trial_ids):
        if stim_dur > 0:
            a_r.barh(
                r_i,
                stim_dur,
                left=0.0,
                height=0.85,
                color=col,
                alpha=0.11,
                lw=0,
                zorder=1,
            )
        t = spikes.get(int(tid), np.empty(0, dtype=float)) - shift_s
        t = t[(t >= xlo) & (t <= xhi)]
        a_r.plot(
            t,
            np.full_like(t, r_i),
            "|",
            color=fc.SPIKE_COLOR,
            ms=5.2,
            mew=1.05,
            zorder=3,
        )
    draw_aligned_bounds(a_r, stim_dur, color="k", alpha=0.9, on_spec=False)
    for x_rep in _intro_rep_split_times(syl_all, stim_key, shift_s, stim_dur):
        if x_rep is not None and np.isfinite(x_rep):
            a_r.axvline(x_rep, color=col, ls="-", lw=2.5, zorder=4)

    a_r.set_ylim(max(len(trial_ids), 1) - 0.5, -0.5)
    draw_colored_y_labels(
        a_r,
        [0.5 * (len(trial_ids) - 1)] if len(trial_ids) else [],
        [lab] if len(trial_ids) else [],
        [col],
        x_offset=-0.008,
    )
    a_r.set_ylabel(f"Raster (n={len(trial_ids)})")

    a_p.axhline(0.0, color="k", ls="-", lw=0.8, alpha=0.55)
    a_p.plot(centers, m, color=col, lw=2.0, label="Mean", zorder=3)
    a_p.fill_between(
        centers,
        np.maximum(0, m - s),
        m + s,
        color=col,
        alpha=0.15,
        label="± SEM",
        zorder=2,
    )
    draw_aligned_bounds(a_p, stim_dur, color="k", alpha=0.9, on_spec=False)
    for x_rep in _intro_rep_split_times(syl_all, stim_key, shift_s, stim_dur):
        if x_rep is not None and np.isfinite(x_rep):
            a_p.axvline(x_rep, color=col, ls="-", lw=2.5, zorder=4)

    a_p.set_ylim(-0.06 * max_psth_y, max_psth_y)
    a_p.set_ylabel("Rate [Hz]")

    handles, labels = a_p.get_legend_handles_labels()
    leg_p = leg_ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(-0.15, 0.5),
        frameon=False,
        fontsize=fc.TICK_FONTSIZE,
    )
    fc.style_legend(leg_p)

    a_s.set_xlim(xlo, xhi)
    hide_inner_xlabels([a_s, a_r])
    fc.apply_figure_style(fig, [a_s, a_r, a_p])
    _style_colorbar(cbar)

    supx = fig.supxlabel(
        XLABEL,
        y=0.022,
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
    )
    fig._supxlabel = supx

    _set_aligned_ylabel(fig, a_s, "Freq [kHz]")
    _set_aligned_ylabel(fig, a_r, f"Raster (n={len(trial_ids)})")
    _set_aligned_ylabel(fig, a_p, "Rate [Hz]")

    fc.save_figure_both(fig, base_out, dpi=DPI)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


# ==================================================
# FIGURE 2: SYLLABLE + RASTER + PSTH COMPARISON PANELS
# ==================================================
def plot_syllable_raster_psth_panel(
    rec_nr: int,
    u: int,
    is_su: bool,
    ucol: str,
    stim_col: dict[str, str],
    tr: pd.DataFrame,
    spikes: dict[int, np.ndarray],
    syl_all: pd.DataFrame | None,
    panel_stims: list[str],
    title_suffix: str,
    base_out,
):
    """
    Plots stacked syllable rows, raster rows, and PSTH rows for the ordered list
    of stimuli (`panel_stims`), with a shared Mean / ± SEM legend right of PSTH.
    """
    blocks = []
    max_end = 0.0
    for k in panel_stims:
        sub = sett.match_trials_for_stim(tr, k)
        if len(sub) == 0:
            continue
        _, _, shift_s, stim_dur = aligned_stim_window(syl_all, k, sub)
        stim_end_win = stim_dur + POST_PANEL_S
        max_end = max(max_end, stim_end_win)
        blocks.append((k, sub, stim_dur, stim_end_win, shift_s))

    if not blocks:
        return

    xlo = -PRE_PANEL_S
    xhi = max_end
    bin_s = max(float(PSTH_BIN_S), 1e-4)
    edges = np.arange(xlo, xhi + bin_s, bin_s)
    centers = 0.5 * (edges[:-1] + edges[1:])

    n_stims = len(blocks)
    fig_height = max(9.2, 4.6 + 1.65 * n_stims)
    fig = plt.figure(figsize=(PANEL_FIG_WIDTH_IN, fig_height))
    gs = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[1.0, PANEL_LEGEND_WIDTH_RATIO],
        height_ratios=[1.05 * n_stims, 1.35 * n_stims, 1.25 * n_stims],
        hspace=0.15,
        wspace=SHARED_WSPACE,
        left=SHARED_LEFT,
        right=SHARED_RIGHT,
        top=0.92,
        bottom=0.11,
    )

    a_syl = fig.add_subplot(gs[0, 0])
    a_r = fig.add_subplot(gs[1, 0], sharex=a_syl)
    a_p = fig.add_subplot(gs[2, 0], sharex=a_syl)
    leg_ax = fig.add_subplot(gs[2, 1])
    leg_ax.axis("off")

    # 1. Stacked syllable rows (exact timing, no black horizontal divider lines)
    syl_step = 1.0
    syl_y_coords, syl_labels, syl_cols = [], [], []
    a_syl.set_xlim(xlo, xhi)
    a_syl.set_ylim(0.0, n_stims * syl_step)
    a_syl.set_yticks([])
    a_syl.tick_params(axis="y", which="both", length=0)
    a_syl.spines[["top", "right", "left"]].set_visible(False)

    for i, (k, _, stim_dur, stim_end_win, shift_s) in enumerate(blocks):
        slot_idx = (n_stims - 1) - i
        y_base = slot_idx * syl_step
        y_mid = y_base + 0.5 * syl_step
        col = stim_col.get(k, ucol)

        if xhi > stim_end_win:
            a_syl.axvspan(
                stim_end_win,
                xhi,
                ymin=slot_idx / n_stims,
                ymax=(slot_idx + 1) / n_stims,
                color=PAST_GRAY_COLOR,
                alpha=0.45,
                lw=0,
                zorder=0,
            )

        draw_local_vlines(
            a_syl, 0.0, y_base + 0.05, y_base + 0.95, color=col, ls="--", lw=3.0
        )
        draw_local_vlines(
            a_syl,
            stim_dur,
            y_base + 0.05,
            y_base + 0.95,
            color=col,
            ls="--",
            lw=3.0,
        )
        for x_rep in _intro_rep_split_times(syl_all, k, shift_s, stim_dur):
            draw_local_vlines(
                a_syl, x_rep, y_base + 0.05, y_base + 0.95, color=col, ls="-", lw=2.5
            )

        s = _select_syllables_for_stim(syl_all, k)
        if len(s) > 0:
            s = s.sort_values("t_on_s")
            for _, row in s.iterrows():
                t0 = float(row["t_on_s"]) - shift_s
                t1 = float(row["t_off_s"]) - shift_s
                if t1 < xlo or t0 > xhi:
                    continue
                seg0 = max(t0, xlo)
                seg1 = min(t1, xhi)
                if seg1 > seg0:
                    a_syl.barh(
                        y_mid,
                        seg1 - seg0,
                        left=seg0,
                        height=0.54 * syl_step,
                        color=col,
                        alpha=0.22,
                        edgecolor="w",
                        linewidth=1.3,
                        zorder=2,
                    )
                lbl = str(row.get("label", "")).strip()
                if lbl:
                    a_syl.text(
                        0.5 * (seg0 + seg1),
                        y_mid,
                        lbl,
                        ha="center",
                        va="center",
                        fontsize=fc.TICK_FONTSIZE,
                        fontweight=fc.TICK_FONTWEIGHT,
                        color=col,
                        zorder=4,
                    )

        syl_y_coords.append(y_mid)
        syl_labels.append(sett.display_name(k))
        syl_cols.append(col)

    draw_colored_y_labels(a_syl, syl_y_coords, syl_labels, syl_cols, x_offset=-0.012)

    # 2. Stacked raster rows
    row, yt, yl, yc, seps = 0, [], [], [], []
    for k, sub, stim_dur, stim_end_win, shift_s in blocks:
        col = stim_col.get(k, ucol)
        n_tr = len(sub)
        y_top = row - 0.45
        y_bot = row + n_tr - 0.55

        if xhi > stim_end_win:
            a_r.barh(
                row + 0.5 * (n_tr - 1),
                xhi - stim_end_win,
                left=stim_end_win,
                height=n_tr,
                color=PAST_GRAY_COLOR,
                alpha=0.45,
                lw=0,
                zorder=0,
            )

        for j, tid in enumerate(sub["trial"]):
            if stim_dur > 0:
                a_r.barh(
                    row + j,
                    stim_dur,
                    left=0.0,
                    height=0.85,
                    color=col,
                    alpha=0.11,
                    lw=0,
                    zorder=1,
                )
            t = spikes.get(int(tid), np.empty(0, dtype=float)) - shift_s
            t = t[(t >= xlo) & (t <= stim_end_win)]
            a_r.plot(
                t,
                np.full_like(t, row + j),
                "|",
                color=fc.SPIKE_COLOR,
                ms=4.5,
                mew=0.95,
                zorder=3,
            )

        draw_local_vlines(a_r, 0.0, y_top, y_bot, color=col, ls="--", lw=3.0)
        draw_local_vlines(a_r, stim_dur, y_top, y_bot, color=col, ls="--", lw=3.0)
        for x_rep in _intro_rep_split_times(syl_all, k, shift_s, stim_dur):
            draw_local_vlines(a_r, x_rep, y_top, y_bot, color=col, ls="-", lw=2.5)

        yt.append(row + 0.5 * (n_tr - 1))
        yl.append(sett.display_name(k))
        yc.append(col)
        row += n_tr
        seps.append(row - 0.5)

    for sp in seps[:-1]:
        a_r.axhline(sp, color="k", lw=0.8, alpha=0.55)
    a_r.set_ylim(max(row, 1) - 0.5, -0.5)
    draw_colored_y_labels(a_r, yt, yl, yc, x_offset=-0.012)

    # 3. Stacked PSTH rows
    act, max_curve = [], 1.0
    for k, sub, stim_dur, stim_end_win, shift_s in blocks:
        m, s = compute_trial_rates(
            spikes,
            sub["trial"].to_numpy(),
            edges,
            bin_s,
            GAUSSIAN_BLUR_S,
            shift_s=shift_s,
            valid_max_t=stim_end_win,
        )
        if np.any(np.isfinite(m + s)):
            max_curve = max(max_curve, float(np.nanmax(m + s)) * 1.18)
        act.append((k, stim_dur, stim_end_win, shift_s, m, s))

    step = max_curve * 1.22
    rate_top_tick = max(1, int(np.floor(max_curve / 1.18)))

    y_ticks_num, y_labels_num = [], []
    stim_y_coords, stim_names, stim_cols = [], [], []
    for i, (k, stim_dur, stim_end_win, shift_s, m, s) in enumerate(act):
        slot_idx = (n_stims - 1) - i
        base = slot_idx * step + 0.08 * step
        col = stim_col.get(k, ucol)

        if i > 0:
            a_p.axhline((slot_idx + 1) * step, color="k", lw=0.8, alpha=0.55)

        if xhi > stim_end_win:
            a_p.axvspan(
                stim_end_win,
                xhi,
                ymin=slot_idx / n_stims,
                ymax=(slot_idx + 1) / n_stims,
                color=PAST_GRAY_COLOR,
                alpha=0.45,
                lw=0,
                zorder=0,
            )

        a_p.axhline(base, color="k", ls="-", lw=0.8, alpha=0.55)
        a_p.plot(centers, base + m, color=col, lw=1.9, zorder=3)
        a_p.fill_between(
            centers,
            base + np.maximum(0, m - s),
            base + m + s,
            color=col,
            alpha=0.15,
            zorder=2,
        )

        y_lo = base - 0.02 * max_curve
        y_hi = base + max_curve * 1.02
        draw_local_vlines(a_p, 0.0, y_lo, y_hi, color=col, ls="--", lw=3.0)
        draw_local_vlines(a_p, stim_dur, y_lo, y_hi, color=col, ls="--", lw=3.0)
        for x_rep in _intro_rep_split_times(syl_all, k, shift_s, stim_dur):
            draw_local_vlines(a_p, x_rep, y_lo, y_hi, color=col, ls="-", lw=2.5)

        y_ticks_num.extend([base, base + rate_top_tick])
        y_labels_num.extend(["0", f"{rate_top_tick}"])
        stim_y_coords.append(base + 0.5 * rate_top_tick)
        stim_names.append(sett.display_name(k))
        stim_cols.append(col)

    a_p.set_ylim(0.0, n_stims * step)
    if y_ticks_num:
        a_p.set_yticks(y_ticks_num, y_labels_num)
    a_p.tick_params(axis="y", which="both", length=3)

    trans_p = a_p.get_yaxis_transform()
    for y_val, s_name, s_col in zip(stim_y_coords, stim_names, stim_cols):
        a_p.text(
            -0.032,
            y_val,
            s_name,
            transform=trans_p,
            ha="right",
            va="center",
            color=s_col,
            fontweight=fc.TICK_FONTWEIGHT,
            fontsize=fc.TICK_FONTSIZE,
            clip_on=False,
        )

    legend_handles = [
        Line2D([0], [0], color="k", lw=2.0, label="Mean"),
        Patch(facecolor="k", alpha=0.15, edgecolor="none", label="± SEM"),
    ]
    leg_p = leg_ax.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.05, 0.5),
        frameon=False,
        fontsize=fc.TICK_FONTSIZE,
    )
    fc.style_legend(leg_p)

    a_syl.set_xlim(xlo, xhi)
    hide_inner_xlabels([a_syl, a_r])
    fc.apply_figure_style(fig, [a_syl, a_r, a_p])

    supx = fig.supxlabel(
        XLABEL,
        y=0.022,
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
    )
    fig._supxlabel = supx

    _set_aligned_ylabel(fig, a_syl, "Syllables")
    _set_aligned_ylabel(fig, a_r, "Raster")
    _set_aligned_ylabel(fig, a_p, "FR [Hz]")

    fc.save_figure_both(fig, base_out, dpi=DPI)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def plot_fig2_panels(rec_nr, u, is_su, ucol, stim_col, tr, spikes, syl_all, out_dir):
    """Creates pairwise BOS vs. stimulus panels and one combined panel for all active stimuli."""
    active_pairs = _active_stims(tr, PAIR_COMPARE_STIMS)
    has_bos = len(sett.match_trials_for_stim(tr, "BOS")) > 0

    if has_bos:
        for stim_x in active_pairs:
            if len(sett.match_trials_for_stim(tr, stim_x)) == 0:
                continue
            x_label = sett.display_name(stim_x)
            plot_syllable_raster_psth_panel(
                rec_nr=rec_nr,
                u=u,
                is_su=is_su,
                ucol=ucol,
                stim_col=stim_col,
                tr=tr,
                spikes=spikes,
                syl_all=syl_all,
                panel_stims=["BOS", stim_x],
                title_suffix=f"BOS vs. {x_label}",
                base_out=out_dir
                / f"rec{rec_nr}_unit{u}_BOS_vs_{_safe_slug(stim_x)}_panel",
            )

    all_stims = _active_stims(tr, ALL_COMPARE_STIMS)
    if all_stims:
        plot_syllable_raster_psth_panel(
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            stim_col=stim_col,
            tr=tr,
            spikes=spikes,
            syl_all=syl_all,
            panel_stims=all_stims,
            title_suffix="All Selected Stimuli",
            base_out=out_dir / f"rec{rec_nr}_unit{u}_all_stims_panel",
        )


# ==================================================
# 3. MAIN PIPELINE
# ==================================================
def run_response_overview(
    rec_nr: int = REC,
    unit: int | list[int] | None = UNIT,
    recompute: bool | None = None,
) -> None:
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    out_dir = sett.OUTPUT_DIR / "response_overview"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_p = rec_dir / "trials.csv"
    sp_p = rec_dir / f"spike_times_{rec_nr}.csv"
    if not tr_p.exists() or not sp_p.exists():
        print(
            f"Recording {rec_nr}: trials.csv or spike_times_{rec_nr}.csv missing -> skipped."
        )
        return

    if recompute is None:
        recompute = sa.decide_recompute([rec_dir / "stim_cache.npz"])

    tr = pd.read_csv(tr_p)
    df = pd.read_csv(sp_p)
    qm, unit_ids, unit_color = sett.load_units(rec_dir)
    selected_units = _resolve_units(unit, list(unit_ids))
    stim_color = sett.build_stim_colors(tr)

    fig1_keys = _active_stims(tr, FIG1_STIMS)
    xlo, xhi = sett.rec_window(tr)
    cache = sa.get_stim_cache(rec_dir, tr, fig1_keys, xlo, xhi, recompute)
    syl_all = sa.load_syllables(rec_dir)
    stim_subs = {k: sett.match_trials_for_stim(tr, k) for k in fig1_keys}

    for u in selected_units:
        d_u = df[df["unit_id"] == u]
        spikes = {
            int(t): g["t_rel_onset_s"].to_numpy(float) for t, g in d_u.groupby("trial")
        }
        is_su = bool(qm.loc[u, "single_unit"])
        ucol = unit_color[u]

        for stim_key in fig1_keys:
            sub = stim_subs[stim_key]
            if len(sub) == 0:
                continue
            base_out = (
                out_dir
                / f"rec{rec_nr}_unit{u}_{_safe_slug(stim_key)}_response_overview"
            )
            plot_fig1_single(
                rec_nr,
                u,
                is_su,
                ucol,
                stim_color,
                stim_key,
                sub,
                spikes,
                cache,
                syl_all,
                base_out=base_out,
            )

        plot_fig2_panels(
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            stim_col=stim_color,
            tr=tr,
            spikes=spikes,
            syl_all=syl_all,
            out_dir=out_dir,
        )

    print(f"Recording {rec_nr}: plotted {len(selected_units)} unit(s) -> {out_dir}")


if __name__ == "__main__":
    run_response_overview()
