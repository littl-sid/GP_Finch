"""
branching_deletion_plot.py:
Plots the stimulus deletion course for a given recording and unit aligned to
the cut/branching point (t = 0 = offset of the cut syllable).

By default, generates BOTH plots (each as PNG and PDF):
  1. Without spectrograms (`recX_unitY_deletion_BOS.png` / `.pdf`)
  2. With syllable spectrograms (`recX_unitY_deletion_BOS_spec.png` / `.pdf`)

- Before t = 0: preceding syllables + PSTH (Mean ± SEM) of the deletion stimulus in its color.
- After t = 0: follow-up chunks from BOS in BOS color with dotted (":") or
  dashed ("--") lines stacked on top of each other, slim syllable boxes with a
  top bar only and chunk annotation to the right, plus a 300 ms highlight bar.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import spectrogram

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
REC_NR = 8
UNIT_ID = 5

DELETION_STIM = "deletion"  # Alias key in settings.py
BOS_STIM = "BOS"  # Alias key in settings.py for follow-up chunks

PLOT_MODES = ("letters", "spec")  # Generate both: ("letters", "spec")

N_PRE_SYLS = 3  # Number of syllables before the cut shown at the top

if REC_NR == 1:
    CUT_AFTER_SYL = "d"
    POST_CHUNKS = ["fbad", "iiuw"]
elif REC_NR == 3:
    CUT_AFTER_SYL = "d"
    POST_CHUNKS = ["fbad", "iiuw"]
elif REC_NR == 5:
    CUT_AFTER_SYL = "a"
    POST_CHUNKS = ["tuxz", "chdf"]
elif REC_NR == 8:
    CUT_AFTER_SYL = "a"
    POST_CHUNKS = ["tuxz", "chdf"]
else:
    CUT_AFTER_SYL = "a"
    POST_CHUNKS = ["tuxz", "chdf"]


DELETION_LINE_COLOR = "#4A4A4A"
POST_300MS_COLOR = "#3A3A3A"
POST_300MS_DUR_S = 0.30

PRE_WIN_S = 0.50
POST_WIN_S = 0.50
WIN_PAD_S = 0.04
BIN_S = getattr(sett, "SYL_BIN_S", getattr(sett, "BIN_S", 0.007))
SMOOTH_S = getattr(sett, "SYL_SMOOTH_S", getattr(sett, "SMOOTH_S", 0.007))

CHUNK_LINESTYLES = [":", "--", "-.", "-"]
CHUNK_ALPHAS = [0.08, 0.08, 0.06, 0.06]
DEL_FILL_ALPHA = 0.14

SPEC_CMAP = getattr(sett, "SPEC_CMAP", "magma")
SPEC_F_MIN_KHZ = getattr(sett, "SPEC_F_MIN_HZ", 500) / 1000.0
SPEC_F_MAX_KHZ = getattr(sett, "SPEC_F_MAX_HZ", 8500) / 1000.0

DPI = 200


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def find_unit_id(available_units, wanted):
    for u in available_units:
        if str(u) == str(wanted):
            return u
    raise KeyError(f"Unit {wanted} not found. Available: {list(available_units)}")


def find_cut_syllable(syl_del: pd.DataFrame, cut_label: str) -> pd.Series:
    sub = syl_del[syl_del["used"]].sort_values("t_on_s").reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError("No valid syllables found in deletion stimulus.")

    matches = sub[sub["label"] == str(cut_label)]
    if len(matches) > 0:
        return matches.iloc[-1]

    return sub.iloc[-1]


def _find_chunk_slice(df: pd.DataFrame, ch_str: str) -> pd.DataFrame | None:
    labels = df["label"].astype(str).tolist()
    seq = "".join(labels)
    pos = seq.find(ch_str)
    if pos == -1:
        return None

    cum_len = 0
    start_row = None
    end_row = None
    for idx, lbl in enumerate(labels):
        next_len = cum_len + len(lbl)
        if start_row is None and next_len > pos:
            start_row = idx
        if start_row is not None and cum_len < pos + len(ch_str):
            end_row = idx + 1
        cum_len = next_len

    if start_row is None or end_row is None:
        return None
    return df.iloc[start_row:end_row]


def extract_chunks_from_t0(
    syl_bos: pd.DataFrame,
    chunks: list[str],
    bos_color,
) -> list[dict]:
    bos_used = syl_bos[syl_bos["used"]].sort_values("t_on_s").reset_index(drop=True)
    if len(bos_used) == 0:
        return []

    full_seq = "".join(bos_used["label"].astype(str).tolist())
    results = []
    for idx, ch_str in enumerate(chunks):
        ch_str = str(ch_str).strip()
        if not ch_str:
            continue

        sub_ch = _find_chunk_slice(bos_used, ch_str)
        if sub_ch is None or len(sub_ch) == 0:
            print(
                f"Warning: chunk '{ch_str}' not found in BOS sequence '{full_seq}' -> skipped."
            )
            continue

        base_t0 = float(sub_ch["t_on_s"].min())
        dur_ch = float(sub_ch["t_off_s"].max() - base_t0)

        syl_spans = []
        for _, srow in sub_ch.iterrows():
            s0 = float(srow["t_on_s"]) - base_t0
            s1 = float(srow["t_off_s"]) - base_t0
            syl_spans.append(
                (
                    str(srow["label"]),
                    s0,
                    s1,
                    float(srow["t_on_s"]),
                    float(srow["t_off_s"]),
                )
            )

        results.append(
            dict(
                chunk=ch_str,
                t0_rel=0.0,
                t1_rel=max(dur_ch, 0.02),
                syl_spans=syl_spans,
                anchor_bos=base_t0,
                ls=CHUNK_LINESTYLES[idx % len(CHUNK_LINESTYLES)],
                fill_alpha=CHUNK_ALPHAS[idx % len(CHUNK_ALPHAS)],
                color=bos_color,
            )
        )
    return results


def load_stim_spec(rec_dir: Path, tr: pd.DataFrame, stim_key: str):
    """Returns (t_s, f_khz, S_db) for a stimulus or None."""
    wp = rec_dir / "syl_data" / "wavspec.npz"
    if getattr(sett, "SYL_SPEC_SOURCE", "wav") == "wav" and wp.exists():
        with np.load(wp) as z:
            if f"{stim_key}__t" in z.files:
                return (
                    np.asarray(z[f"{stim_key}__t"], dtype=float),
                    np.asarray(z[f"{stim_key}__f"], dtype=float),
                    np.asarray(z[f"{stim_key}__S"], dtype=float),
                )

    cp = rec_dir / "stim_cache.npz"
    if cp.exists():
        with np.load(cp) as z:
            if f"{stim_key}__spec_t" in z.files:
                return (
                    np.asarray(z[f"{stim_key}__spec_t"], dtype=float),
                    np.asarray(z[f"{stim_key}__spec_f"], dtype=float),
                    np.asarray(z[f"{stim_key}__spec_S"], dtype=float),
                )

    for col in ("wav_path", "stim_wav", "wav_file"):
        if col in tr.columns:
            sub = tr[tr.get("stim", tr.get("alias", "")) == stim_key]
            vals = (
                sub[col].dropna().astype(str).tolist()
                if len(sub)
                else tr[col].dropna().astype(str).tolist()
            )
            for w in vals:
                p = Path(w)
                if not p.is_absolute():
                    p = rec_dir / p
                if p.exists():
                    sr, y = wavfile.read(p)
                    y = y.astype(float)
                    if y.ndim > 1:
                        y = y.mean(axis=1)
                    f, t, Sxx = spectrogram(y, fs=sr, nperseg=512, noverlap=448)
                    S_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
                    return t, f / 1000.0, S_db

    return None


def _plot_syl_spec_box(
    ax,
    spec,
    src_t0: float,
    src_t1: float,
    plot_t0: float,
    plot_t1: float,
    vmin: float | None,
    vmax: float | None,
    y_bot: float,
    y_top: float,
    edge_color,
    ls: str = "-",
    lw: float = 2.4,
    label_txt: str | None = None,
    label_fs: float = fc.LABEL_FONTSIZE,
):
    """Draws a single syllable spectrogram inside a framed box."""
    if plot_t1 <= plot_t0 or y_top <= y_bot:
        return

    ax.add_patch(
        plt.Rectangle(
            (plot_t0, y_bot),
            plot_t1 - plot_t0,
            y_top - y_bot,
            facecolor="k",
            edgecolor="none",
            zorder=1,
        )
    )

    if spec is not None and src_t1 > src_t0:
        t, f, S = spec
        f_mask = (f >= SPEC_F_MIN_KHZ) & (f <= SPEC_F_MAX_KHZ)
        t_mask = (t >= src_t0) & (t <= src_t1)
        if np.any(f_mask) and np.sum(t_mask) > 1:
            f_sub = f[f_mask]
            f_norm = y_bot + (f_sub - SPEC_F_MIN_KHZ) / max(
                SPEC_F_MAX_KHZ - SPEC_F_MIN_KHZ, 1e-9
            ) * (y_top - y_bot)

            t_sub = t[t_mask]
            t_norm = plot_t0 + (t_sub - src_t0) / max(src_t1 - src_t0, 1e-9) * (
                plot_t1 - plot_t0
            )
            S_sub = S[np.ix_(f_mask, t_mask)]

            ax.pcolormesh(
                t_norm,
                f_norm,
                S_sub,
                shading="auto",
                cmap=SPEC_CMAP,
                vmin=vmin,
                vmax=vmax,
                zorder=2,
            )

    rect = plt.Rectangle(
        (plot_t0, y_bot),
        plot_t1 - plot_t0,
        y_top - y_bot,
        fill=False,
        edgecolor=edge_color,
        linestyle=ls,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(rect)

    if label_txt:
        ax.text(
            0.5 * (plot_t0 + plot_t1),
            0.5 * (y_bot + y_top),
            label_txt,
            ha="center",
            va="center",
            fontsize=label_fs,
            fontweight="bold",
            color="w",
            path_effects=[pe.Stroke(linewidth=2.6, foreground="k"), pe.Normal()],
            zorder=5,
        )


def compute_psth_aligned(
    spikes_by_trial: dict[int, np.ndarray],
    trial_ids: np.ndarray,
    align_t_s: float,
    xlo: float,
    xhi: float,
    bin_s: float = BIN_S,
    smooth_s: float = SMOOTH_S,
):
    edges = np.arange(xlo, xhi + bin_s * 0.5, bin_s)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_trials = len(trial_ids)
    if n_trials == 0 or len(centers) == 0:
        empty = np.full(len(centers), np.nan)
        return centers, empty, empty

    rates = np.zeros((n_trials, len(centers)), dtype=float)
    for i, tid in enumerate(trial_ids):
        t = spikes_by_trial.get(int(tid), np.empty(0, dtype=float)) - float(align_t_s)
        t = t[(t >= xlo) & (t <= xhi)]
        cnt, _ = np.histogram(t, bins=edges)
        r = cnt / bin_s
        if smooth_s > 0:
            r = gaussian_filter1d(r, sigma=smooth_s / bin_s, mode="nearest")
        rates[i] = r

    mean_hz = np.nanmean(rates, axis=0)
    sem_hz = (
        np.nanstd(rates, axis=0, ddof=1) / np.sqrt(n_trials)
        if n_trials > 1
        else np.zeros_like(mean_hz)
    )
    return centers, mean_hz, sem_hz


def _styled_line(ax, x, y, color, ls, lw, zorder):
    halo = pe.Stroke(linewidth=lw + 2.2, foreground="white", alpha=0.80)
    return ax.plot(
        x,
        y,
        color=color,
        ls=ls,
        lw=lw,
        zorder=zorder,
        path_effects=[halo, pe.Normal()],
    )


def _draw_post_300ms_bar(ax_psth, xhi: float, ymax: float):
    """Draws a dark gray highlight bar labeled '300 ms' for the first 300 ms after t = 0."""
    bar_start = 0.0
    bar_end = min(POST_300MS_DUR_S, xhi)
    if bar_end <= bar_start:
        return

    bar_h = 0.065 * ymax
    bar_bot = ymax - bar_h - 0.01 * ymax
    bar_mid = bar_bot + 0.5 * bar_h

    ax_psth.add_patch(
        plt.Rectangle(
            (bar_start, bar_bot),
            bar_end - bar_start,
            bar_h,
            facecolor=POST_300MS_COLOR,
            edgecolor=POST_300MS_COLOR,
            alpha=0.88,
            linewidth=1.5,
            zorder=8,
        )
    )
    ax_psth.text(
        0.5 * (bar_start + bar_end),
        bar_mid,
        "300 ms",
        ha="center",
        va="center",
        fontsize=fc.TICK_FONTSIZE,
        fontweight="bold",
        color="w",
        zorder=9,
    )


def _draw_slim_letter_box(
    ax,
    x0: float,
    x1: float,
    y_bot: float,
    y_h: float,
    color,
    ls: str,
    label_txt: str,
    top_bar_lw: float = 2.8,
    fill_alpha: float = 0.22,
):
    """Slim syllable box with top bar only."""
    if x1 <= x0:
        return
    ax.axvspan(
        x0,
        x1,
        ymin=y_bot,
        ymax=y_bot + y_h,
        color=color,
        alpha=fill_alpha,
        lw=0,
    )
    ax.plot(
        [x0, x1],
        [y_bot + y_h, y_bot + y_h],
        color=color,
        ls=ls,
        lw=top_bar_lw,
    )
    ax.text(
        0.5 * (x0 + x1),
        y_bot + 0.5 * y_h,
        label_txt,
        ha="center",
        va="center",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight="bold",
        color="k",
    )


def draw_syllable_strip_letters(
    ax,
    syl_del: pd.DataFrame,
    cut_row: pd.Series,
    post_chunks: list[dict],
    xlo: float,
    xhi: float,
    del_col,
):
    """Draws slim syllable boxes before and after the cut above the PSTH."""
    ax.set_facecolor("w")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.axvline(0.0, color=DELETION_LINE_COLOR, ls="--", lw=2.2, zorder=5)

    cut_off = float(cut_row["t_off_s"])
    del_used = syl_del[syl_del["used"]].sort_values("t_on_s")
    pre_syls = del_used[del_used["t_off_s"] <= cut_off + 1e-6].tail(N_PRE_SYLS)

    for _, row in pre_syls.iterrows():
        t0 = float(row["t_on_s"]) - cut_off
        t1 = float(row["t_off_s"]) - cut_off
        if t1 < xlo or t0 > xhi:
            continue
        a0, a1 = max(t0, xlo), min(t1, xhi)
        _draw_slim_letter_box(
            ax=ax,
            x0=a0,
            x1=a1,
            y_bot=0.28,
            y_h=0.44,
            color=del_col,
            ls="-",
            label_txt=str(row["label"]),
            top_bar_lw=2.8,
            fill_alpha=0.25,
        )

    if post_chunks:
        n_c = len(post_chunks)
        row_step = 0.88 / n_c
        box_h = min(0.34, row_step * 0.62)
        for idx, ch in enumerate(post_chunks):
            y_bot = 0.08 + idx * row_step + 0.5 * (row_step - box_h)
            spans = [
                (lbl, max(s0, 0.0), min(s1, xhi))
                for lbl, s0, s1, _, _ in ch.get("syl_spans", [])
                if min(s1, xhi) > max(s0, 0.0)
            ]
            max_end = 0.0
            if spans:
                for lbl, s0, s1 in spans:
                    if s1 <= s0:
                        continue
                    max_end = max(max_end, s1)
                    _draw_slim_letter_box(
                        ax=ax,
                        x0=s0,
                        x1=s1,
                        y_bot=y_bot,
                        y_h=box_h,
                        color=ch["color"],
                        ls=ch["ls"],
                        label_txt=lbl,
                        top_bar_lw=2.6,
                        fill_alpha=0.20,
                    )
            else:
                a0 = max(ch["t0_rel"], 0.0)
                a1 = min(ch["t1_rel"], xhi)
                if a1 > a0:
                    max_end = a1
                    _draw_slim_letter_box(
                        ax=ax,
                        x0=a0,
                        x1=a1,
                        y_bot=y_bot,
                        y_h=box_h,
                        color=ch["color"],
                        ls=ch["ls"],
                        label_txt=ch["chunk"],
                        top_bar_lw=2.6,
                        fill_alpha=0.20,
                    )

            if max_end > 0.0:
                ax.text(
                    max_end + 0.010,
                    y_bot + 0.5 * box_h,
                    f"{ch['chunk']} [{ch['ls']}]",
                    ha="left",
                    va="center",
                    fontsize=fc.LABEL_FONTSIZE,
                    fontweight="bold",
                    color=ch["color"],
                    clip_on=True,
                )

    ax.set_ylabel(
        "Syllables",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
        rotation=0,
        ha="right",
        va="center",
        labelpad=12,
    )


def draw_syllable_strip_spec(
    ax,
    syl_del: pd.DataFrame,
    cut_row: pd.Series,
    post_chunks: list[dict],
    spec_del,
    spec_bos,
    xlo: float,
    xhi: float,
    del_col,
):
    """Draws slim spectrogram syllable boxes above the PSTH on a white background."""
    ax.set_facecolor("w")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.axvline(0.0, color=DELETION_LINE_COLOR, ls="--", lw=2.2, zorder=6)

    all_S = [sp[2] for sp in (spec_del, spec_bos) if sp is not None and sp[2].size > 0]
    if all_S:
        cat_S = np.concatenate([s.ravel() for s in all_S])
        vmin, vmax = np.percentile(cat_S, 15), np.percentile(cat_S, 99.5)
    else:
        vmin = vmax = None

    cut_off = float(cut_row["t_off_s"])
    del_used = syl_del[syl_del["used"]].sort_values("t_on_s")
    pre_syls = del_used[del_used["t_off_s"] <= cut_off + 1e-6].tail(N_PRE_SYLS)

    for _, row in pre_syls.iterrows():
        t0 = float(row["t_on_s"]) - cut_off
        t1 = float(row["t_off_s"]) - cut_off
        if t1 < xlo or t0 > xhi:
            continue
        a0, a1 = max(t0, xlo), min(t1, xhi)
        _plot_syl_spec_box(
            ax=ax,
            spec=spec_del,
            src_t0=float(row["t_on_s"]),
            src_t1=float(row["t_off_s"]),
            plot_t0=a0,
            plot_t1=a1,
            vmin=vmin,
            vmax=vmax,
            y_bot=0.28,
            y_top=0.72,
            edge_color=del_col,
            ls="-",
            lw=2.4,
            label_txt=str(row["label"]),
            label_fs=fc.LABEL_FONTSIZE,
        )

    if post_chunks:
        n_c = len(post_chunks)
        row_step = 0.88 / n_c
        box_h = min(0.36, row_step * 0.68)
        for idx, ch in enumerate(post_chunks):
            y_bot = 0.08 + idx * row_step + 0.5 * (row_step - box_h)
            y_top = y_bot + box_h

            spans = ch.get("syl_spans", [])
            max_end = 0.0
            if spans:
                for lbl, s0, s1, src0, src1 in spans:
                    if s1 < 0.0 or s0 > xhi:
                        continue
                    a0, a1 = max(s0, 0.0), min(s1, xhi)
                    if a1 <= a0:
                        continue
                    max_end = max(max_end, a1)
                    _plot_syl_spec_box(
                        ax=ax,
                        spec=spec_bos,
                        src_t0=src0,
                        src_t1=src1,
                        plot_t0=a0,
                        plot_t1=a1,
                        vmin=vmin,
                        vmax=vmax,
                        y_bot=y_bot,
                        y_top=y_top,
                        edge_color=ch["color"],
                        ls=ch["ls"],
                        lw=2.2,
                        label_txt=lbl,
                        label_fs=fc.LABEL_FONTSIZE,
                    )
            else:
                a0 = max(ch["t0_rel"], 0.0)
                a1 = min(ch["t1_rel"], xhi)
                if a1 > a0:
                    max_end = a1
                    _plot_syl_spec_box(
                        ax=ax,
                        spec=spec_bos,
                        src_t0=ch["anchor_bos"],
                        src_t1=ch["anchor_bos"] + (ch["t1_rel"] - ch["t0_rel"]),
                        plot_t0=a0,
                        plot_t1=a1,
                        vmin=vmin,
                        vmax=vmax,
                        y_bot=y_bot,
                        y_top=y_top,
                        edge_color=ch["color"],
                        ls=ch["ls"],
                        lw=2.2,
                        label_txt=ch["chunk"],
                        label_fs=fc.LABEL_FONTSIZE,
                    )

            if max_end > 0.0:
                ax.text(
                    max_end + 0.008,
                    0.5 * (y_bot + y_top),
                    f"{ch['chunk']} [{ch['ls']}]",
                    ha="left",
                    va="center",
                    fontsize=fc.LABEL_FONTSIZE,
                    fontweight="bold",
                    color=ch["color"],
                    clip_on=True,
                    zorder=6,
                )

    ax.set_ylabel(
        "Syllables",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
        rotation=0,
        ha="right",
        va="center",
        labelpad=12,
    )


def _render_single_mode(
    mode: str,
    rec_nr: int,
    u,
    is_su: bool,
    ucol,
    del_stim: str,
    bos_stim: str,
    del_col,
    syl_del: pd.DataFrame,
    cut_row: pd.Series,
    chunk_specs: list[dict],
    spec_del,
    spec_bos,
    xlo: float,
    xhi: float,
    t_del: np.ndarray,
    m_del: np.ndarray,
    s_del: np.ndarray,
    chunk_curves: list[dict],
    n_del_trials: int,
    n_bos_trials: int,
    base_out: Path,
):
    is_spec = mode == "spec"
    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 8.4 if is_spec else 8.0))
    fig.patch.set_facecolor("w")
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[0.42 if is_spec else 0.30, 1.0],
        hspace=0.14,
        left=0.10,
        right=0.96,
        top=0.87,
        bottom=0.11,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax_psth = fig.add_subplot(gs[1, 0], sharex=ax_top)

    if is_spec:
        draw_syllable_strip_spec(
            ax=ax_top,
            syl_del=syl_del,
            cut_row=cut_row,
            post_chunks=chunk_specs,
            spec_del=spec_del,
            spec_bos=spec_bos,
            xlo=xlo,
            xhi=xhi,
            del_col=del_col,
        )
    else:
        draw_syllable_strip_letters(
            ax=ax_top,
            syl_del=syl_del,
            cut_row=cut_row,
            post_chunks=chunk_specs,
            xlo=xlo,
            xhi=xhi,
            del_col=del_col,
        )

    ax_psth.axhline(0.0, color="k", lw=1.0, alpha=0.5)
    ax_psth.axvline(0.0, color=DELETION_LINE_COLOR, ls="--", lw=2.2, zorder=4)

    _styled_line(ax_psth, t_del, m_del, color=del_col, ls="-", lw=3.4, zorder=5)
    ax_psth.fill_between(
        t_del,
        np.maximum(0.0, m_del - s_del),
        m_del + s_del,
        color=del_col,
        alpha=DEL_FILL_ALPHA,
        lw=0,
        zorder=2,
    )

    for idx_c, cc in enumerate(chunk_curves):
        _styled_line(
            ax_psth,
            cc["t"],
            cc["mean"],
            color=cc["color"],
            ls=cc["ls"],
            lw=3.6,
            zorder=6 + idx_c,
        )
        ax_psth.fill_between(
            cc["t"],
            np.maximum(0.0, cc["mean"] - cc["sem"]),
            cc["mean"] + cc["sem"],
            color=cc["color"],
            alpha=cc["fill_alpha"],
            lw=0,
            zorder=3,
        )

    ymax_candidates = [1.0, float(np.nanmax(m_del + s_del)) * 1.24]
    for cc in chunk_curves:
        if len(cc["mean"]) and np.any(np.isfinite(cc["mean"] + cc["sem"])):
            ymax_candidates.append(float(np.nanmax(cc["mean"] + cc["sem"])) * 1.24)
    ymax = max(ymax_candidates)

    if len(chunk_curves) > 0:
        _draw_post_300ms_bar(ax_psth, xhi=xhi, ymax=ymax)

    ax_psth.set_xlim(xlo, xhi)
    ax_psth.set_ylim(-0.04 * ymax, ymax)
    ax_psth.set_xlabel("Time rel. Offset [s]")
    ax_psth.set_ylabel("FR [Hz]")
    ax_psth.spines[["top", "right"]].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=del_col,
            ls="-",
            lw=3.4,
            label=f"{sett.display_name(del_stim)} (n={n_del_trials})",
        )
    ]
    for cc in chunk_curves:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=cc["color"],
                ls=cc["ls"],
                lw=3.6,
                label=f"{sett.display_name(bos_stim)} '{cc['chunk']}' (n={n_bos_trials})",
            )
        )

    leg = ax_psth.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#DDDDDD",
        fontsize=fc.LEGEND_FONTSIZE,
    )
    fc.style_legend(leg)

    # fig.suptitle(
    #     f"Rec {rec_nr} | Unit {u} ({'SU' if is_su else 'MU'}) — "
    #     f"Deletion after '{cut_row['label']}'",
    #     color=ucol,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    #     fontsize=fc.TITLE_FONTSIZE,
    #     y=0.96,
    # )

    fc.apply_figure_style(fig, [ax_psth])
    fig.patch.set_facecolor("w")
    ax_top.set_facecolor("w")
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)

    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)


# ==================================================
# 3. MAIN PLOT FUNCTION
# ==================================================
def plot_branching_deletion(
    rec_nr: int = REC_NR,
    unit_id=UNIT_ID,
    del_stim: str = DELETION_STIM,
    bos_stim: str = BOS_STIM,
    cut_after_syl: str = CUT_AFTER_SYL,
    post_chunks: list[str] = POST_CHUNKS,
    modes: tuple[str, ...] = PLOT_MODES,
    out_file: Path | None = None,
):
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    tr_path = rec_dir / "trials.csv"
    sp_path = rec_dir / f"spike_times_{rec_nr}.csv"
    if not tr_path.exists() or not sp_path.exists():
        raise FileNotFoundError(f"Trials or spike file missing for rec_{rec_nr}.")

    tr = pd.read_csv(tr_path)
    df_spk = pd.read_csv(sp_path)
    qm, unit_ids, unit_color = sett.load_units(rec_dir)
    u = find_unit_id(unit_ids, unit_id)
    is_su = bool(qm.loc[u, "single_unit"])
    ucol = unit_color[u]

    stim_colors = sett.build_stim_colors(tr)
    del_col = stim_colors.get(del_stim, "#D9534F")
    bos_col = stim_colors.get(bos_stim, sett.bl)

    d_u = df_spk[df_spk["unit_id"].astype(str) == str(u)]
    spikes_by_trial = {
        int(tid): grp["t_rel_onset_s"].to_numpy(dtype=float)
        for tid, grp in d_u.groupby("trial")
    }

    syl_all = sa.load_syllables(rec_dir)
    if len(syl_all) > 0 and "ref_idx" not in syl_all.columns:
        syl_all = sa.add_ref_index(syl_all)

    syl_del = syl_all[syl_all["stim"] == del_stim] if len(syl_all) else pd.DataFrame()
    syl_bos = syl_all[syl_all["stim"] == bos_stim] if len(syl_all) else pd.DataFrame()

    cut_row = find_cut_syllable(syl_del, cut_after_syl)
    cut_off_s = float(cut_row["t_off_s"])

    tr_del = sett.match_trials_for_stim(tr, del_stim)
    tr_bos = sett.match_trials_for_stim(tr, bos_stim)

    chunk_specs = extract_chunks_from_t0(syl_bos, post_chunks, bos_color=bos_col)

    max_chunk_end = max([ch["t1_rel"] for ch in chunk_specs], default=0.0)
    xhi = max(float(POST_WIN_S), max_chunk_end + float(WIN_PAD_S) + 0.08)

    del_used = syl_del[syl_del["used"]].sort_values("t_on_s")
    pre_syls = del_used[del_used["t_off_s"] <= cut_off_s + 1e-6].tail(N_PRE_SYLS)
    min_pre_start = (
        float(pre_syls["t_on_s"].min()) - cut_off_s if len(pre_syls) > 0 else 0.0
    )
    xlo = min(-float(PRE_WIN_S), min_pre_start - float(WIN_PAD_S))

    t_del, m_del, s_del = compute_psth_aligned(
        spikes_by_trial,
        tr_del["trial"].to_numpy(),
        align_t_s=cut_off_s,
        xlo=xlo,
        xhi=xhi,
    )

    chunk_curves = []
    for ch in chunk_specs:
        tc, mc, sc = compute_psth_aligned(
            spikes_by_trial,
            tr_bos["trial"].to_numpy(),
            align_t_s=ch["anchor_bos"],
            xlo=0.0,
            xhi=xhi,
        )
        mask = (tc >= 0.0) & (tc <= xhi)
        if np.any(mask):
            chunk_curves.append(
                dict(
                    chunk=ch["chunk"],
                    t=tc[mask],
                    mean=mc[mask],
                    sem=sc[mask],
                    ls=ch["ls"],
                    fill_alpha=ch["fill_alpha"],
                    color=ch["color"],
                )
            )

    spec_del = load_stim_spec(rec_dir, tr, del_stim) if "spec" in modes else None
    spec_bos = load_stim_spec(rec_dir, tr, bos_stim) if "spec" in modes else None

    out_dir = sett.OUTPUT_DIR / "deletion"

    stim_part = (
        f"deletion_{bos_stim}" if bos_stim and len(chunk_curves) > 0 else "deletion"
    )

    for mode in modes:
        if out_file is not None and len(modes) == 1:
            base_out = Path(out_file).with_suffix("")
        else:
            spec_part = "_spec" if mode == "spec" else ""
            base_out = out_dir / f"rec{rec_nr}_unit{u}_{stim_part}{spec_part}"

        _render_single_mode(
            mode=mode,
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            del_stim=del_stim,
            bos_stim=bos_stim,
            del_col=del_col,
            syl_del=syl_del,
            cut_row=cut_row,
            chunk_specs=chunk_specs,
            spec_del=spec_del,
            spec_bos=spec_bos,
            xlo=xlo,
            xhi=xhi,
            t_del=t_del,
            m_del=m_del,
            s_del=s_del,
            chunk_curves=chunk_curves,
            n_del_trials=len(tr_del),
            n_bos_trials=len(tr_bos),
            base_out=base_out,
        )


if __name__ == "__main__":
    plot_branching_deletion()
