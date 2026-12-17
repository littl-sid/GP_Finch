"""
intro_plot.py:
Analyzes the 'intro' stimulus for a given recording and unit and generates
(according to PLOT_MODES) both letter and spectrogram versions (each saved
as PNG and PDF under <OUTPUT_DIR>/rec_<REC>/intro_plot/):

1) Intro cut-off vs. BOS: Aligns t = 0 to the intro song offset. Before t = 0,
   shows intro syllables and the intro PSTH; from t = 0 onward, shows the
   intro PSTH together with BOS syllables following the intro notes and the
   BOS PSTH (including a 300 ms highlight bar after offset).
2) Intro pass panels: Displays a single syllable strip at the top and 3 narrow
   PSTH panels below without a legend, using solid lines, a shared y-axis
   label close to the axes, and pass indices 1, 2, 3 to the right of the panels.

Uses settings.py, stim_audio.py, and figure_config.py.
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
REC_NR = 5
UNIT_ID = 7

INTRO_STIM = "intro"  # Alias key in settings.py
BOS_STIM = "BOS"  # Alias key in settings.py for post-offset comparison

PLOT_MODES = ("letters", "spec")  # Generate both: ("letters", "spec")

# Sequence of a single intro pass and intro notes at the start of BOS
if REC_NR == 1:
    INTRO_PASS_SEQ = "ccccccccccc"
    BOS_INTRO_SEQ = "ccccccccccc"
elif REC_NR == 3:
    INTRO_PASS_SEQ = "ccccccccccc"
    BOS_INTRO_SEQ = "ccccccccccc"
elif REC_NR == 5:
    INTRO_PASS_SEQ = "iizzzzzzz"
    BOS_INTRO_SEQ = "iizzzzzzz"
elif REC_NR == 8:
    INTRO_PASS_SEQ = "iizzzzzzz"
    BOS_INTRO_SEQ = "iizzzzzzz"
else:
    INTRO_PASS_SEQ = "iizzzzzzz"
    BOS_INTRO_SEQ = "iizzzzzzz"


# Plot 1 (comparison): number of syllables before intro offset and after intro notes in BOS
N_SYLS_BEFORE = 4
N_SYLS_AFTER = 3
SYL_PAD_S = 0.04  # Small padding around selected syllables

# Small buffer after each pass offset in Plot 2 (0.0 = exact offset)
PASS_END_PAD_S = 0.0

# PSTH parameters
BIN_S = getattr(sett, "SYL_BIN_S", getattr(sett, "BIN_S", 0.015))
SMOOTH_S = getattr(sett, "SYL_SMOOTH_S", getattr(sett, "SMOOTH_S", 0.015))

BIN_S = 0.01
SMOOTH_S = 0.01

# Line styles & alphas for pass 1, pass 2, pass 3, ... (all lines solid)
PASS_LINESTYLES = ["-", "-", "-", "-"]
PASS_ALPHAS = [0.14, 0.12, 0.10, 0.08]

# Colors & lines
CUT_LINE_COLOR = "#4A4A4A"  # Dark gray for intro offset (t = 0)
BOS_COMPARE_LS = "--"  # BOS curve in comparison plot
POST_300MS_COLOR = "#3A3A3A"
POST_300MS_DUR_S = 0.30

# Spectrogram parameters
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


def resolve_spike_file(rec_dir: Path, rec_nr: int | str) -> Path:
    if hasattr(sett, "find_spike_file"):
        found = sett.find_spike_file(rec_dir, rec_nr)
        if found is not None and Path(found).exists():
            return Path(found)
    fallback = rec_dir / f"spike_times_{rec_nr}.csv"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"Spike file for rec_{rec_nr} not found (searched {rec_dir} and sorting_results)."
    )


def filter_syllables_for_stim(syl_all: pd.DataFrame, stim_key: str) -> pd.DataFrame:
    """Filters syllable table rows matching `stim_key` or its aliases in settings.py."""
    if syl_all is None or len(syl_all) == 0 or "stim" not in syl_all.columns:
        return pd.DataFrame()
    candidates = set(sett.resolve_stim_candidates(stim_key))
    candidates.add(stim_key)
    if stim_key == "intro":
        candidates.update(sett.resolve_stim_candidates("intro rep"))
        candidates.add("intro rep")
    return syl_all[syl_all["stim"].isin(list(candidates))].copy()


def get_intro_offset_and_syls(
    syl_intro: pd.DataFrame, tr_intro: pd.DataFrame
) -> tuple[float, pd.DataFrame]:
    """
    Returns the offset timestamp `t_offset_s` of the intro song (end of the last
    intro syllable, or median trial duration as fallback) and sorted intro syllables.
    """
    if len(syl_intro) > 0:
        s = syl_intro.sort_values("t_on_s").reset_index(drop=True)
        used = s[s["used"]] if "used" in s.columns else s
        src = used if len(used) > 0 else s
        return float(src["t_off_s"].max()), src.reset_index(drop=True)
    return float(sett.median_dur(tr_intro, sett.FALLBACK_STIM_DUR_S)), pd.DataFrame()


def select_pre_intro_syls(
    intro_syls: pd.DataFrame,
    t_offset_intro: float,
    n_before: int,
) -> pd.DataFrame:
    """Selects the last `n_before` intro syllables up to `t_offset_intro`."""
    if len(intro_syls) == 0 or n_before <= 0:
        return pd.DataFrame()
    s = intro_syls.sort_values("t_on_s").reset_index(drop=True)
    pre = s[s["t_off_s"].astype(float) <= float(t_offset_intro) + 1e-6]
    if len(pre) == 0:
        pre = s
    return pre.iloc[-int(n_before) :].copy().reset_index(drop=True)


def select_post_bos_syls(
    syl_bos: pd.DataFrame,
    t_offset_intro: float,
    n_after: int,
    bos_intro_seq: str = "",
) -> tuple[float, pd.DataFrame, str]:
    """
    Finds the intro notes in BOS (e.g. 'iizzzzzzz') and returns the `n_after`
    syllables following them (e.g. 'k', 'l', 'l').
    """
    if len(syl_bos) == 0 or n_after <= 0:
        return float(t_offset_intro), pd.DataFrame(), "no BOS syllables"

    s = syl_bos.sort_values("t_on_s").reset_index(drop=True)
    used = s[s["used"]] if "used" in s.columns else s
    pool = (used if len(used) > 0 else s).reset_index(drop=True)
    labels = pool["label"].astype(str).tolist()
    full_seq = "".join(labels)
    prefix = str(bos_intro_seq).strip()

    end_row, how = None, ""

    if prefix:
        pos = full_seq.find(prefix)
        if pos != -1:
            char_to_row = [r for r, lbl in enumerate(labels) for _ in lbl]
            end_row = char_to_row[pos + len(prefix) - 1]
            how = f"Matched sequence '{prefix}'"

    if end_row is None and prefix:
        intro_letters = set(prefix)
        k = 0
        while k < len(labels) and all(c in intro_letters for c in labels[k]):
            k += 1
        if k > 0:
            end_row = k - 1
            how = (
                f"Sequence '{prefix}' not matched verbatim -> used leading block "
                f"'{''.join(labels[:k])}' of intro characters"
            )

    if end_row is not None and prefix:
        last_lbl = labels[end_row]
        while (
            end_row + 1 < len(labels) and labels[end_row + 1] == last_lbl == prefix[-1]
        ):
            end_row += 1

    if end_row is None:
        post = pool[pool["t_on_s"].astype(float) >= float(t_offset_intro) - 1e-6]
        t_align_bos = float(t_offset_intro)
        how = "No intro notes detected in BOS -> fallback to syllables after t_offset_intro"
    else:
        post = pool.iloc[end_row + 1 :]
        t_align_bos = float(pool.loc[end_row, "t_off_s"])

    post = post.iloc[: int(n_after)].copy().reset_index(drop=True)
    if len(post) == 0:
        return t_align_bos, pd.DataFrame(), how + " (no syllables after anchor)"

    post["src_on_s"] = post["t_on_s"].astype(float)
    post["src_off_s"] = post["t_off_s"].astype(float)
    post["t_on_s"] = post["src_on_s"] - t_align_bos
    post["t_off_s"] = post["src_off_s"] - t_align_bos
    info = (
        f"{how}; BOS labels: '{full_seq}'; anchor (end of last intro note) = "
        f"{t_align_bos:.3f} s; syllables after: '{''.join(post['label'])}'"
    )
    return t_align_bos, post, info


def find_all_pass_occurrences(intro_syls: pd.DataFrame, pass_seq: str) -> list[dict]:
    """
    Finds all non-overlapping occurrences of `pass_seq` (e.g. 'ccccccccccc')
    in `intro_syls['label']`.
    """
    if len(intro_syls) == 0 or not str(pass_seq).strip():
        return []

    target = str(pass_seq).strip()
    labels = intro_syls["label"].astype(str).tolist()
    full_seq = "".join(labels)

    char_to_row = []
    for row_idx, lbl in enumerate(labels):
        char_to_row.extend([row_idx] * len(lbl))

    occurrences = []
    search_start = 0
    while search_start <= len(full_seq) - len(target):
        pos = full_seq.find(target, search_start)
        if pos == -1:
            break
        r_start = char_to_row[pos]
        r_end = char_to_row[pos + len(target) - 1]
        sub = intro_syls.iloc[r_start : r_end + 1]
        t0 = float(sub["t_on_s"].min())
        t1 = float(sub["t_off_s"].max())

        syl_spans = [
            (
                str(row["label"]),
                float(row["t_on_s"]) - t0,
                float(row["t_off_s"]) - t0,
                float(row["t_on_s"]),
                float(row["t_off_s"]),
            )
            for _, row in sub.iterrows()
        ]
        occurrences.append(
            dict(
                pass_idx=len(occurrences) + 1,
                t0_s=t0,
                t1_s=t1,
                dur_s=max(t1 - t0, 1e-3),
                syl_spans=syl_spans,
            )
        )
        search_start = pos + len(target)

    if not occurrences:
        print(
            f"Warning: sequence '{target}' not found in intro syllables '{full_seq}'."
        )
    return occurrences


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


def compute_clim(specs: list):
    all_S = [sp[2] for sp in specs if sp is not None and sp[2].size > 0]
    if not all_S:
        return None, None
    cat_S = np.concatenate([s.ravel() for s in all_S])
    return float(np.percentile(cat_S, 15)), float(np.percentile(cat_S, 99.5))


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
    """Draws a single syllable spectrogram with top edge highlight."""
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

    ax.plot(
        [plot_t0, plot_t1],
        [y_top, y_top],
        color=edge_color,
        linestyle=ls,
        linewidth=lw,
        zorder=4,
    )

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
    """Computes (bin_centers, mean_hz, sem_hz) aligned to `align_t_s` (= 0.0)."""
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


def _draw_spans_on_axis_letters(ax, spans, xlo, xhi, syl_col):
    ax.set_facecolor("w")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)

    for item in spans:
        lbl, t0, t1 = item[0], item[1], item[2]
        if t1 < xlo or t0 > xhi:
            continue
        a0, a1 = max(t0, xlo), min(t1, xhi)
        if a1 <= a0:
            continue
        ax.axvspan(a0, a1, ymin=0.20, ymax=0.80, color=syl_col, alpha=0.28, lw=0)
        ax.plot([a0, a1], [0.80, 0.80], color=syl_col, lw=2.8)
        ax.text(
            0.5 * (a0 + a1),
            0.50,
            str(lbl),
            ha="center",
            va="center",
            fontsize=fc.TICK_FONTSIZE,
            fontweight="bold",
            color="k",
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


def _draw_spans_on_axis_spec(
    ax, spans, xlo, xhi, syl_col, spec, vmin: float | None, vmax: float | None
):
    ax.set_facecolor("w")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)

    for item in spans:
        lbl, t0, t1 = item[0], item[1], item[2]
        src0 = item[3] if len(item) > 3 else t0
        src1 = item[4] if len(item) > 4 else t1
        if t1 < xlo or t0 > xhi:
            continue
        a0, a1 = max(t0, xlo), min(t1, xhi)
        if a1 <= a0:
            continue

        total_span = max(t1 - t0, 1e-9)
        s_a0 = src0 + (a0 - t0) / total_span * (src1 - src0)
        s_a1 = src0 + (a1 - t0) / total_span * (src1 - src0)

        _plot_syl_spec_box(
            ax=ax,
            spec=spec,
            src_t0=s_a0,
            src_t1=s_a1,
            plot_t0=a0,
            plot_t1=a1,
            vmin=vmin,
            vmax=vmax,
            y_bot=0.20,
            y_top=0.80,
            edge_color=syl_col,
            ls="-",
            lw=2.4,
            label_txt=str(lbl),
            label_fs=fc.LABEL_FONTSIZE,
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


# ==================================================
# 3. PLOT 1: INTRO OFFSET (t = 0) WITH INTRO + POST BOS
# ==================================================
def plot_intro_vs_bos(
    rec_nr: int,
    u,
    is_su: bool,
    ucol,
    intro_col,
    bos_col,
    spikes_by_trial: dict[int, np.ndarray],
    tr_intro: pd.DataFrame,
    tr_bos: pd.DataFrame,
    intro_syls: pd.DataFrame,
    syl_bos: pd.DataFrame,
    t_offset_intro: float,
    bos_intro_seq: str,
    spec_intro,
    spec_bos,
    vmin: float | None,
    vmax: float | None,
    mode: str,
    base_out: Path,
):
    is_spec = mode == "spec"
    pre_df = select_pre_intro_syls(intro_syls, t_offset_intro, N_SYLS_BEFORE)
    t_align_bos, post_df, post_info = select_post_bos_syls(
        syl_bos,
        t_offset_intro=t_offset_intro,
        n_after=N_SYLS_AFTER,
        bos_intro_seq=bos_intro_seq,
    )
    print(f"  [BOS after intro notes] {post_info}")
    if is_spec and spec_bos is None:
        print("  Warning: no BOS spectrogram found -> black boxes.")

    pre_spans = []
    if len(pre_df) > 0:
        for _, row in pre_df.iterrows():
            s0 = float(row["t_on_s"]) - float(t_offset_intro)
            s1 = float(row["t_off_s"]) - float(t_offset_intro)
            pre_spans.append(
                (
                    str(row["label"]),
                    s0,
                    min(s1, 0.0),
                    float(row["t_on_s"]),
                    float(row["t_off_s"]),
                )
            )

    post_spans = []
    if len(post_df) > 0:
        for _, row in post_df.iterrows():
            s0 = float(row["t_on_s"])
            s1 = float(row["t_off_s"])
            if s1 > s0:
                post_spans.append(
                    (
                        str(row["label"]),
                        s0,
                        s1,
                        float(row["src_on_s"]),
                        float(row["src_off_s"]),
                    )
                )
            if spec_bos is not None and is_spec:
                t_sp = spec_bos[0]
                if (
                    float(row["src_on_s"]) > t_sp.max()
                    or float(row["src_off_s"]) < t_sp.min()
                ):
                    print(
                        f"  Warning: BOS syllable '{row['label']}' "
                        f"({row['src_on_s']:.2f}-{row['src_off_s']:.2f} s) is outside "
                        f"BOS spectrogram ({t_sp.min():.2f}-{t_sp.max():.2f} s)."
                    )

    if pre_spans:
        xlo = min(s[1] for s in pre_spans) - float(SYL_PAD_S)
    else:
        xlo = -0.40

    if post_spans:
        xhi = max(s[2] for s in post_spans) + float(SYL_PAD_S)
    else:
        xhi = 0.40

    if xhi <= xlo:
        xlo, xhi = -0.40, 0.40

    t_in, m_in, s_in = compute_psth_aligned(
        spikes_by_trial,
        tr_intro["trial"].to_numpy(),
        align_t_s=t_offset_intro,
        xlo=xlo,
        xhi=xhi,
    )

    t_bos_raw, m_bos_raw, s_bos_raw = compute_psth_aligned(
        spikes_by_trial,
        tr_bos["trial"].to_numpy(),
        align_t_s=t_align_bos,
        xlo=xlo,
        xhi=xhi,
    )
    mask_bos = (t_bos_raw >= 0.0) & (t_bos_raw <= xhi)

    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 8.0))
    fig.patch.set_facecolor("w")
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[0.28, 1.0],
        hspace=0.14,
        left=0.10,
        right=0.96,
        top=0.87,
        bottom=0.11,
    )
    ax_syl = fig.add_subplot(gs[0, 0])
    ax_psth = fig.add_subplot(gs[1, 0], sharex=ax_syl)

    if is_spec:
        _draw_spans_on_axis_spec(
            ax_syl, pre_spans, xlo, 0.0, intro_col, spec_intro, vmin, vmax
        )
        _draw_spans_on_axis_spec(
            ax_syl, post_spans, 0.0, xhi, bos_col, spec_bos, vmin, vmax
        )
    else:
        _draw_spans_on_axis_letters(ax_syl, pre_spans, xlo, 0.0, intro_col)
        _draw_spans_on_axis_letters(ax_syl, post_spans, 0.0, xhi, bos_col)

    ax_syl.set_xlim(xlo, xhi)
    ax_syl.axvline(0.0, color=CUT_LINE_COLOR, ls="--", lw=2.2, zorder=6)

    ax_psth.axhline(0.0, color="k", lw=1.0, alpha=0.5)
    ax_psth.axvline(0.0, color=CUT_LINE_COLOR, ls="--", lw=2.2, zorder=4)

    ymax_candidates = [1.0]

    if len(t_in) > 0 and np.any(np.isfinite(m_in + s_in)):
        _styled_line(ax_psth, t_in, m_in, color=intro_col, ls="-", lw=3.4, zorder=5)
        ax_psth.fill_between(
            t_in,
            np.maximum(0.0, m_in - s_in),
            m_in + s_in,
            color=intro_col,
            alpha=0.16,
            lw=0,
            zorder=2,
        )
        ymax_candidates.append(float(np.nanmax(m_in + s_in)) * 1.24)

    has_bos = bool(np.any(mask_bos))
    if has_bos:
        tb = t_bos_raw[mask_bos]
        mb = m_bos_raw[mask_bos]
        sb = s_bos_raw[mask_bos]
        _styled_line(
            ax_psth, tb, mb, color=bos_col, ls=BOS_COMPARE_LS, lw=3.6, zorder=6
        )
        ax_psth.fill_between(
            tb,
            np.maximum(0.0, mb - sb),
            mb + sb,
            color=bos_col,
            alpha=0.12,
            lw=0,
            zorder=3,
        )
        ymax_candidates.append(float(np.nanmax(mb + sb)) * 1.24)

    ymax = max(ymax_candidates)
    if has_bos:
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
            color=intro_col,
            ls="-",
            lw=3.4,
            label=f"{sett.display_name(INTRO_STIM)} (n={len(tr_intro)})",
        ),
        Line2D(
            [0],
            [0],
            color=bos_col,
            ls=BOS_COMPARE_LS,
            lw=3.6,
            label=f"{sett.display_name(BOS_STIM)} (n={len(tr_bos)})",
        ),
    ]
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
    #     f"Rec {rec_nr} | Unit {u} ({'SU' if is_su else 'MU'}) — Intro Offset vs. BOS",
    #     color=ucol,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    #     fontsize=fc.TITLE_FONTSIZE,
    #     y=0.96,
    # )

    fc.apply_figure_style(fig, [ax_psth])
    fig.patch.set_facecolor("w")
    ax_syl.set_facecolor("w")
    ax_syl.tick_params(axis="x", bottom=False, labelbottom=False)

    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)


# ==================================================
# 4. PLOT 2: SINGLE SYLLABLE STRIP + 3 NARROW PASS PANELS
# ==================================================
def plot_intro_passes_panels(
    rec_nr: int,
    u,
    is_su: bool,
    ucol,
    intro_col,
    spikes_by_trial: dict[int, np.ndarray],
    tr_intro: pd.DataFrame,
    intro_syls: pd.DataFrame,
    pass_seq: str,
    spec_intro,
    vmin: float | None,
    vmax: float | None,
    mode: str,
    base_out: Path,
):
    is_spec = mode == "spec"
    occurrences = find_all_pass_occurrences(intro_syls, pass_seq)
    if not occurrences:
        print("Skipping pass plot: no matching occurrences found.")
        return

    selected_occs = occurrences[:3]
    n_passes = len(selected_occs)

    max_dur = max(occ["dur_s"] for occ in selected_occs) + float(PASS_END_PAD_S)
    xlo = 0.0
    xhi = max(max_dur, BIN_S * 2)

    trial_ids = tr_intro["trial"].to_numpy()
    pass_curves = []
    ymax_candidates = [1.0]

    for idx, occ in enumerate(selected_occs):
        pass_end = occ["dur_s"] + float(PASS_END_PAD_S)
        t_c, m_c, s_c = compute_psth_aligned(
            spikes_by_trial=spikes_by_trial,
            trial_ids=trial_ids,
            align_t_s=occ["t0_s"],
            xlo=0.0,
            xhi=pass_end,
        )
        mask = (t_c >= 0.0) & (t_c <= pass_end)
        tm = t_c[mask]
        mm = m_c[mask]
        sm = s_c[mask]
        if len(mm) and np.any(np.isfinite(mm + sm)):
            ymax_candidates.append(float(np.nanmax(mm + sm)) * 1.18)

        pass_curves.append(
            dict(
                pass_idx=occ["pass_idx"],
                dur_s=occ["dur_s"],
                syl_spans=occ["syl_spans"],
                t=tm,
                mean=mm,
                sem=sm,
                ls="-",
                alpha=PASS_ALPHAS[idx % len(PASS_ALPHAS)],
            )
        )

    ymax = max(ymax_candidates)
    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 8.0))
    fig.patch.set_facecolor("w")

    row_heights = [0.28] + [0.46] * n_passes
    gs = GridSpec(
        1 + n_passes,
        1,
        figure=fig,
        height_ratios=row_heights,
        hspace=0.16,
        left=0.12,
        right=0.92,
        top=0.87,
        bottom=0.11,
    )

    ax_syl = fig.add_subplot(gs[0, 0])
    if is_spec:
        _draw_spans_on_axis_spec(
            ax_syl,
            selected_occs[0]["syl_spans"],
            xlo,
            xhi,
            intro_col,
            spec_intro,
            vmin,
            vmax,
        )
    else:
        _draw_spans_on_axis_letters(
            ax_syl, selected_occs[0]["syl_spans"], xlo, xhi, intro_col
        )

    psth_axes = []
    for idx, pc in enumerate(pass_curves):
        ax_psth = fig.add_subplot(gs[1 + idx, 0], sharex=ax_syl)
        ax_psth.axhline(0.0, color="k", lw=1.0, alpha=0.5)
        _styled_line(
            ax_psth,
            pc["t"],
            pc["mean"],
            color=intro_col,
            ls="-",
            lw=3.4,
            zorder=5,
        )
        ax_psth.fill_between(
            pc["t"],
            np.maximum(0.0, pc["mean"] - pc["sem"]),
            pc["mean"] + pc["sem"],
            color=intro_col,
            alpha=pc["alpha"],
            lw=0,
            zorder=2,
        )

        ax_psth.set_xlim(xlo, xhi)
        ax_psth.set_ylim(-0.04 * ymax, ymax)
        ax_psth.spines[["top", "right"]].set_visible(False)

        if idx < n_passes - 1:
            ax_psth.tick_params(axis="x", bottom=False, labelbottom=False)
        else:
            ax_psth.set_xlabel("Time from rep. Onset to Offset [s]")

        psth_axes.append(ax_psth)

    # fig.suptitle(
    #     f"Rec {rec_nr} | Unit {u} ({'SU' if is_su else 'MU'}) — "
    #     f"Intro Repeats '{pass_seq}' (n={len(tr_intro)})",
    #     color=ucol,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    #     fontsize=fc.TITLE_FONTSIZE,
    #     y=0.96,
    # )

    fc.apply_figure_style(fig, psth_axes)
    fig.patch.set_facecolor("w")
    ax_syl.set_facecolor("w")
    ax_syl.tick_params(axis="x", bottom=False, labelbottom=False)
    for idx in range(n_passes - 1):
        psth_axes[idx].tick_params(axis="x", bottom=False, labelbottom=False)

    if len(psth_axes) >= 1:
        x0 = psth_axes[0].get_position().x0
        x1 = psth_axes[0].get_position().x1
        y_top = psth_axes[0].get_position().y1 - 0.01
        y_bot = psth_axes[-1].get_position().y0 + 0.01
        y_mid = 0.5 * (y_top + y_bot)

        fig.text(
            x0 - 0.052,
            y_mid,
            "FR [Hz]",
            ha="center",
            va="center",
            rotation=90,
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color="k",
        )

        for ax_psth, pc in zip(psth_axes, pass_curves):
            ym = 0.5 * (ax_psth.get_position().y0 + ax_psth.get_position().y1)
            fig.text(
                x1 + 0.020,
                ym,
                f"{pc['pass_idx']}",
                ha="left",
                va="center",
                fontsize=fc.LABEL_FONTSIZE,
                fontweight="bold",
                color=intro_col,
            )

    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)


# ==================================================
# 5. MAIN ENTRY POINT
# ==================================================
def run_intro_plots(
    rec_nr: int = REC_NR,
    unit_id=UNIT_ID,
    pass_seq: str = INTRO_PASS_SEQ,
    bos_intro_seq: str = BOS_INTRO_SEQ,
    modes: tuple[str, ...] = PLOT_MODES,
):
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    tr_path = rec_dir / "trials.csv"
    if not tr_path.exists():
        raise FileNotFoundError(f"Trials file for rec_{rec_nr} missing: {tr_path}")
    sp_path = resolve_spike_file(rec_dir, rec_nr)

    tr = pd.read_csv(tr_path)
    df_spk = pd.read_csv(sp_path)
    qm, unit_ids, unit_color = sett.load_units(rec_dir)
    u = find_unit_id(unit_ids, unit_id)
    is_su = bool(qm.loc[u, "single_unit"])
    ucol = unit_color[u]

    stim_colors = sett.build_stim_colors(tr)
    intro_col = stim_colors.get(INTRO_STIM, stim_colors.get("intro rep", sett.turq))
    bos_col = stim_colors.get(BOS_STIM, sett.bl)

    d_u = df_spk[df_spk["unit_id"].astype(str) == str(u)]
    spikes_by_trial = {
        int(tid): grp["t_rel_onset_s"].to_numpy(dtype=float)
        for tid, grp in d_u.groupby("trial")
    }

    syl_all = sa.load_syllables(rec_dir)
    if len(syl_all) > 0 and "ref_idx" not in syl_all.columns:
        syl_all = sa.add_ref_index(syl_all)

    syl_intro = filter_syllables_for_stim(syl_all, INTRO_STIM)
    syl_bos = filter_syllables_for_stim(syl_all, BOS_STIM)

    tr_intro = sett.match_trials_for_stim(tr, INTRO_STIM)
    if len(tr_intro) == 0:
        tr_intro = sett.match_trials_for_stim(tr, "intro rep")
    tr_bos = sett.match_trials_for_stim(tr, BOS_STIM)

    t_offset_intro, intro_syls = get_intro_offset_and_syls(syl_intro, tr_intro)

    spec_intro = load_stim_spec(rec_dir, tr, INTRO_STIM) if "spec" in modes else None
    spec_bos = load_stim_spec(rec_dir, tr, BOS_STIM) if "spec" in modes else None
    vmin, vmax = compute_clim([spec_intro, spec_bos])

    out_dir = sett.OUTPUT_DIR / "intro"

    has_bos_compare = len(tr_bos) > 0 and len(syl_bos) > 0
    vs_stim_part = f"intro_{BOS_STIM}" if has_bos_compare and BOS_STIM else "intro"

    for mode in modes:
        spec_part = "_spec" if mode == "spec" else ""

        plot_intro_vs_bos(
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            intro_col=intro_col,
            bos_col=bos_col,
            spikes_by_trial=spikes_by_trial,
            tr_intro=tr_intro,
            tr_bos=tr_bos,
            intro_syls=intro_syls,
            syl_bos=syl_bos,
            t_offset_intro=t_offset_intro,
            bos_intro_seq=bos_intro_seq,
            spec_intro=spec_intro,
            spec_bos=spec_bos,
            vmin=vmin,
            vmax=vmax,
            mode=mode,
            base_out=out_dir / f"rec{rec_nr}_unit{u}_{vs_stim_part}{spec_part}",
        )

        plot_intro_passes_panels(
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            intro_col=intro_col,
            spikes_by_trial=spikes_by_trial,
            tr_intro=tr_intro,
            intro_syls=intro_syls,
            pass_seq=pass_seq,
            spec_intro=spec_intro,
            vmin=vmin,
            vmax=vmax,
            mode=mode,
            base_out=out_dir / f"rec{rec_nr}_unit{u}_intro_reps_{spec_part}",
        )


if __name__ == "__main__":
    run_intro_plots()
