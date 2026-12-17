"""
song_overview_plot.py:
Plots a labeled song spectrogram, syllable transition circle graph,
and transition probability matrix using settings from settings.py and
figure_config.py without arbitrary scaling adjustments.

Saves figures to `<OUTPUT_DIR>/song/<bird>_song_overview.png` and `.pdf`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb, to_rgb
import matplotlib.gridspec as gridspec
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.io import wavfile
from scipy.signal import spectrogram
import seaborn as sn

import figure_config as fc
import settings as sett

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
WHICH_BIRD = 2  # 1 or 2

if WHICH_BIRD == 1:
    FOLDER = Path("GP_finch/label_data/bk06pk06_corrected/BS_pre_acute/260427/")
    BIRD = "bk06pk06"
    WAV_FILE = Path(
        "GP_finch/label_data/bk06pk06_corrected/BS_pre_acute/260426/bk06pk06_260426_091355.2.wav"
    )
    SPEC_NOTMAT_FILE = Path(
        "GP_finch/label_data/bk06pk06_corrected/BS_pre_acute/260426/bk06pk06_260426_091355.2.wav.not.mat"
    )
    CUSTOM_SYL_ORDER = [
        "i",
        "z",
        "k",
        "l",
        "e",
        "a",
        "c",
        "d",
        "h",
        "f",
        "t",
        "u",
        "x",
    ]
elif WHICH_BIRD == 2:
    FOLDER = Path("GP_finch/label_data/or12wh12/GPscreening/261016_seg")
    BIRD = "wh12or12"
    WAV_FILE = Path(
        "GP_finch/label_data/or12wh12/GPscreening/261016_seg/or12wh12_261016_074127.71.wav"
    )
    SPEC_NOTMAT_FILE = Path(
        "GP_finch/label_data/or12wh12/GPscreening/261016_seg/or12wh12_261016_074127.71.wav.not.mat"
    )
    CUSTOM_SYL_ORDER = ["c", "g", "e", "h", "j", "f", "b", "a", "d", "i", "u", "w"]
else:
    raise ValueError(f"Unsupported WHICH_BIRD value: {WHICH_BIRD}")

SPEC_CMAP = getattr(sett, "SPEC_CMAP", "magma")
SPEC_F_MIN_HZ = float(getattr(sett, "SPEC_F_MIN_HZ", 500.0))
SPEC_F_MAX_HZ = float(getattr(sett, "SPEC_F_MAX_HZ", 8500.0))
SPEC_NPERSEG = int(getattr(sett, "SPEC_NPERSEG", 512))
SPEC_NOVERLAP = int(getattr(sett, "SPEC_NOVERLAP", 448))
SPEC_T_START = 2.2
SPEC_T_END = None

MIN_ARROW_LABEL_P = 0.0
SHOW_ARROW_NUMBERS = False
ARROW_THICK = True
ORDER_MODE = False  # False -> alphabetical, True -> song position order

DPI = 200
SHOW_PLOT = False


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def _fmt_short_prob(val: float) -> str:
    """Formats positive probabilities without leading zero and '1.00' as '1.0'."""
    if not np.isfinite(val) or val <= 0.0:
        return ""
    s = f"{val:.2f}"
    if s == "1.00":
        return "1.0"
    if s == "-1.00":
        return "-1.0"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _style_colorbar(cbar):
    """Applies tick, label, and outline styling from figure_config to a colorbar."""
    if cbar is None:
        return
    cbar.outline.set_visible(True)
    cbar.outline.set_edgecolor("k")
    cbar.outline.set_linewidth(1.1)
    cbar.ax.tick_params(
        axis="both",
        which="major",
        labelsize=fc.TICK_FONTSIZE,
        colors="k",
        width=1.1,
    )
    for lbl in cbar.ax.get_yticklabels() + cbar.ax.get_xticklabels():
        lbl.set_fontsize(fc.TICK_FONTSIZE)
        lbl.set_fontweight(fc.TICK_FONTWEIGHT)
        lbl.set_color("k")
    cbar.set_label(
        cbar.ax.get_ylabel() or "Power [dB]",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
        color="k",
    )


def _scale_saturation(
    hex_or_rgb, sat_scale: float | None = None, sat_exact: float | None = None
) -> str:
    """Adjusts the HSV saturation of a color."""
    r, g, b = to_rgb(hex_or_rgb)
    h, s, v = mcolors.rgb_to_hsv([[[r, g, b]]])[0, 0]
    if sat_exact is not None:
        new_s = float(np.clip(sat_exact, 0.0, 1.0))
    elif sat_scale is not None:
        new_s = float(np.clip(s * sat_scale, 0.0, 1.0))
    else:
        new_s = float(s)
    new_rgb = hsv_to_rgb([[[h, new_s, v]]])[0, 0]
    return mcolors.to_hex(new_rgb)


def truncate_cmap(cmap, min_val: float = 0.4, max_val: float = 1.0, n: int = 256):
    """Slices a colormap to [min_val, max_val] within [0, 1]."""
    vals = np.linspace(min_val, max_val, n)
    return LinearSegmentedColormap.from_list(
        f"{cmap.name}_trunc_{min_val:.2f}_{max_val:.2f}",
        cmap(vals),
        N=n,
    )


def load_notmat(path):
    m = sio.loadmat(path, squeeze_me=True)
    labels = str(m["labels"])
    onsets = np.atleast_1d(m["onsets"]).astype(float)  # ms
    offsets = np.atleast_1d(m["offsets"]).astype(float)  # ms
    return labels, onsets, offsets


def resolve_spec_notmat(wav_path: Path, explicit_notmat: Path | None, data: dict):
    """Returns (labels, onsets_ms, offsets_ms) for the selected WAV file."""
    if explicit_notmat is not None and Path(explicit_notmat).exists():
        return load_notmat(Path(explicit_notmat))

    candidates = [
        wav_path.with_suffix(".not.mat"),
        wav_path.with_name(wav_path.stem + ".not.mat"),
    ]
    for cand in candidates:
        if cand.exists():
            return load_notmat(cand)

    for name, vals in data.items():
        if Path(name).stem.replace(".not", "") == wav_path.stem:
            return vals

    return "", np.array([]), np.array([])


def plot_labeled_spectrogram(
    ax,
    wav_path,
    labels,
    onsets_ms,
    offsets_ms,
    t_start=2.0,
    t_end=None,
    f_min=500.0,
    f_max=8500.0,
    nperseg=512,
    noverlap=448,
    spec_cmap="magma",
):
    """Plots a spectrogram in kHz starting at `t_start` with colorbar and syllable labels above."""
    if wav_path is None or not Path(wav_path).exists():
        ax.text(
            0.5,
            0.5,
            f"WAV file not found:\n{wav_path}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_ylabel("Freq [kHz]")
        ax.set_xlabel("Time [s]")
        return None

    sr, y = wavfile.read(wav_path)
    y = y.astype(float)
    if y.ndim > 1:
        y = y.mean(axis=1)

    freqs, times, Sxx = spectrogram(
        y, fs=sr, nperseg=nperseg, noverlap=noverlap, scaling="density"
    )
    Sxx_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))

    f_mask = (freqs >= f_min) & (freqs <= f_max)
    freqs_khz = freqs[f_mask] / 1000.0
    Sxx_sub = Sxx_db[f_mask]

    t_min_val = 0.0 if t_start is None else float(t_start)
    t_max_val = float(times[-1]) if t_end is None else float(t_end)
    t_mask = (times >= t_min_val) & (times <= t_max_val)

    sub_for_clim = Sxx_sub[:, t_mask] if np.any(t_mask) else Sxx_sub
    vmin = np.percentile(sub_for_clim, 10)
    vmax = np.percentile(sub_for_clim, 99.5)

    mesh = ax.pcolormesh(
        times,
        freqs_khz,
        Sxx_sub,
        shading="auto",
        cmap=spec_cmap,
        vmin=vmin,
        vmax=vmax,
    )
    cbar = plt.colorbar(mesh, ax=ax, pad=0.012, aspect=20)
    cbar.set_label("Power [dB]")

    ax.set_xlim(t_min_val, t_max_val)
    ax.set_ylim(f_min / 1000.0, f_max / 1000.0)
    ax.set_ylabel("Freq [kHz]")
    ax.set_xlabel("Time [s]")

    label_trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for lbl, on_ms, off_ms in zip(labels, onsets_ms, offsets_ms):
        t0, t1 = on_ms / 1000.0, off_ms / 1000.0
        if t1 < t_min_val or t0 > t_max_val:
            continue
        center_t = 0.5 * (max(t0, t_min_val) + min(t1, t_max_val))
        ax.text(
            center_t,
            1.015,
            lbl,
            transform=label_trans,
            ha="center",
            va="bottom",
            fontsize=fc.TICK_FONTSIZE,
            fontweight=fc.TICK_FONTWEIGHT,
            color="k",
            clip_on=False,
        )

    return cbar


def _bezier_arc_point(p0, p1, rad, t=0.55):
    """Computes a point along a Matplotlib arc3 curve."""
    x1, y1 = p0
    x2, y2 = p1
    dx, dy = x2 - x1, y2 - y1
    cx = 0.5 * (x1 + x2) - rad * dy
    cy = 0.5 * (y1 + y2) + rad * dx
    omt = 1.0 - t
    bx = omt * omt * x1 + 2.0 * omt * t * cx + t * t * x2
    by = omt * omt * y1 + 2.0 * omt * t * cy + t * t * y2
    return bx, by


def draw_transition_circle(
    ax,
    trans,
    total_out,
    order,
    cmap,
    arrow_thick=True,
    min_label_p=0.0,
    show_numbers=True,
):
    """Draws the circular syllable transition graph with prominent nodes and start star."""
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(order), endpoint=False)
    radius = 1.12
    pos = {c: (radius * np.cos(a), radius * np.sin(a)) for c, a in zip(order, ang)}

    placed_labels = []

    for (a, b), c in trans.items():
        if a not in pos or b not in pos or total_out[a] == 0:
            continue
        p = c / total_out[a]
        if p < 0.01:
            continue

        lw = (0.8 + 5.4 * p) if arrow_thick else 2.2
        col = cmap(p)

        if a == b:
            x, y = pos[a]
            ax.add_patch(
                mp.Circle(
                    (1.14 * x, 1.14 * y),
                    0.055,
                    fill=False,
                    lw=lw,
                    color=col,
                    alpha=0.92,
                    zorder=2,
                )
            )
            if show_numbers and p >= min_label_p:
                lx, ly = 1.28 * x, 1.28 * y
                for px, py in placed_labels:
                    dist = np.hypot(lx - px, ly - py)
                    if dist < 0.16:
                        push = (0.16 - dist) / (dist + 1e-9)
                        lx += (lx - px) * push * 0.65
                        ly += (ly - py) * push * 0.65
                placed_labels.append((lx, ly))
                ax.text(
                    lx,
                    ly,
                    _fmt_short_prob(p),
                    ha="center",
                    va="center",
                    fontsize=fc.TICK_FONTSIZE,
                    fontweight=fc.TICK_FONTWEIGHT,
                    color="k",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        fc="white",
                        ec=col,
                        lw=0.9,
                        alpha=0.96,
                    ),
                    zorder=6,
                )
        else:
            x1, y1 = pos[a]
            x2, y2 = pos[b]
            rad = 0.15
            ax.add_patch(
                mp.FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>,head_length=0.55,head_width=0.28",
                    mutation_scale=12,
                    lw=lw,
                    color=col,
                    alpha=0.92,
                    shrinkA=22,
                    shrinkB=22,
                    joinstyle="miter",
                    capstyle="butt",
                    zorder=2,
                )
            )

            if show_numbers and p >= min_label_p:
                bx, by = _bezier_arc_point((x1, y1), (x2, y2), rad=rad, t=0.55)
                norm_r = np.hypot(bx, by) + 1e-9
                lx = bx + 0.05 * (bx / norm_r)
                ly = by + 0.05 * (by / norm_r)

                for _ in range(4):
                    for px, py in placed_labels:
                        dist = np.hypot(lx - px, ly - py)
                        if dist < 0.17:
                            dx_p, dy_p = lx - px, ly - py
                            if dist < 1e-6:
                                dx_p, dy_p = -by, bx
                                dist = np.hypot(dx_p, dy_p) + 1e-9
                            push = (0.17 - dist) / dist
                            lx += dx_p * push * 0.65
                            ly += dy_p * push * 0.65

                placed_labels.append((lx, ly))
                ax.text(
                    lx,
                    ly,
                    _fmt_short_prob(p),
                    ha="center",
                    va="center",
                    fontsize=fc.TICK_FONTSIZE,
                    fontweight=fc.TICK_FONTWEIGHT,
                    color="k",
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        fc="white",
                        ec=col,
                        lw=0.9,
                        alpha=0.96,
                    ),
                    zorder=6,
                )

    for idx_c, c in enumerate(order):
        x, y = pos[c]
        if idx_c == 0:
            ax.scatter(
                x,
                y,
                s=2500,
                marker="*",
                color="#FFFFFF",
                edgecolor="k",
                lw=1.4,
                zorder=4,
            )
        else:
            ax.scatter(
                x,
                y,
                s=1500,
                marker="o",
                color="#FFFFFF",
                edgecolor="k",
                lw=1.4,
                zorder=4,
            )
        ax.text(
            x,
            y,
            c,
            ha="center",
            va="center",
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color="k",
            zorder=5,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cbar = plt.colorbar(sm, ax=ax, pad=0.02, shrink=0.78, label="P(Transition)")
    ax.set_xlim(-1.46, 1.46)
    ax.set_ylim(-1.46, 1.46)
    ax.set_aspect("equal")
    ax.axis("off")
    return cbar


def draw_clean_matrix(ax, mat_df, cmap):
    """Draws the transition probability matrix heatmap showing only positive values."""
    vals = mat_df.to_numpy(dtype=float)
    norm = mcolors.Normalize(vmin=0, vmax=1)
    annot_labels = np.array(
        [
            [_fmt_short_prob(vals[r, c]) for c in range(vals.shape[1])]
            for r in range(vals.shape[0])
        ],
        dtype=object,
    )

    hm = sn.heatmap(
        mat_df,
        ax=ax,
        annot=annot_labels,
        fmt="",
        cmap=cmap,
        norm=norm,
        linewidths=0.6,
        linecolor="#cccccc",
        cbar_kws={"label": "P(Transition)", "pad": 0.02, "shrink": 0.85},
        xticklabels=True,
        yticklabels=True,
        annot_kws={"fontsize": fc.TICK_FONTSIZE, "fontweight": "normal"},
    )

    for text in ax.texts:
        txt = text.get_text()
        if not txt:
            continue
        x_pos, y_pos = text.get_position()
        col_idx = int(round(x_pos - 0.5))
        row_idx = int(round(y_pos - 0.5))
        if 0 <= row_idx < vals.shape[0] and 0 <= col_idx < vals.shape[1]:
            v = vals[row_idx, col_idx]
            if v <= 0.0:
                text.set_text("")
                continue
            r, g, b, _ = cmap(norm(v))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            text.set_color("k" if lum > 0.55 else "w")
            text.set_fontsize(fc.TICK_FONTSIZE)
            text.set_fontweight("normal")

    ax.set_xlabel("Target Syllable")
    ax.set_ylabel("Starting Syllable")
    ax.tick_params(axis="y", rotation=0)
    return hm.collections[0].colorbar if hm.collections else None


# ==================================================
# 3. MAIN PLOT FUNCTION
# ==================================================
def run_song_overview(
    folder: Path = FOLDER,
    bird: str = BIRD,
    wav_file: Path = WAV_FILE,
    spec_notmat_file: Path | None = SPEC_NOTMAT_FILE,
    custom_syl_order: list[str] | None = CUSTOM_SYL_ORDER,
    order_mode: bool = ORDER_MODE,
    show_plot: bool = SHOW_PLOT,
):
    files = sorted(Path(folder).glob("*.not.mat"))

    data = {}
    for f in files:
        labels, onsets, offsets = load_notmat(f)
        if not (len(labels) == len(onsets) == len(offsets)) or len(labels) == 0:
            print(f"Warning: {f.name} has mismatched or empty labels -> skipped.")
            continue
        data[f.name] = (labels, onsets, offsets)

    syls = [labels for labels, _, _ in data.values()]

    trans = Counter()
    for s in syls:
        trans.update(zip(s[:-1], s[1:]))

    total_out = Counter()
    for (a, b), c in trans.items():
        total_out[a] += c

    syls_sorted = sorted({x for ab in trans for x in ab})
    counts = pd.DataFrame(0, index=syls_sorted, columns=syls_sorted)
    for (a, b), c in trans.items():
        counts.loc[a, b] = c

    probs = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    if custom_syl_order is not None:
        unknown = set(custom_syl_order) - set(syls_sorted)
        if unknown:
            raise ValueError(f"Unknown syllables in custom_syl_order: {unknown}")
        syl_order = list(custom_syl_order)
        remaining = [s for s in syls_sorted if s not in syl_order]
        syl_order += remaining
    elif order_mode:
        pos_sum, pos_n = Counter(), Counter()
        for s in syls_sorted:
            for i, c in enumerate(s):
                pos_sum[c] += i / max(len(s) - 1, 1)
                pos_n[c] += 1
        syl_order = sorted(syls_sorted, key=lambda c: pos_sum[c] / pos_n[c])
    else:
        syl_order = sorted(syls_sorted)

    turq = _scale_saturation("#60AAA5", sat_scale=0.65)
    petrol_sat = _scale_saturation(getattr(sett, "petrol", "#42797C"), sat_scale=1.05)
    blau = _scale_saturation("#6482A3", sat_scale=1.18)
    violett = _scale_saturation("#8B71A0", sat_scale=1.32)
    pink = _scale_saturation("#D04F91", sat_exact=1.0)
    _ = LinearSegmentedColormap.from_list(
        "finch_matrix", [turq, petrol_sat, blau, violett, pink], N=256
    )

    matrix_cmap = plt.get_cmap("RdPu")
    base_map = plt.get_cmap("BuPu")
    trans_cmap = truncate_cmap(base_map, min_val=0.4, max_val=1.0)

    out_dir = sett.OUTPUT_DIR / "song"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_out = out_dir / f"{bird}_song_overview"

    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN * 0.85, 11.4))
    gs = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.0, 1.25],
        width_ratios=[1.0, 1.25],
        hspace=0.30,
        wspace=0.28,
    )
    fig.subplots_adjust(left=0.07, right=0.96, top=0.90, bottom=0.07)

    ax_spec = fig.add_subplot(gs[0, :])
    spec_lbl, spec_on, spec_off = resolve_spec_notmat(
        Path(wav_file), spec_notmat_file, data
    )
    spec_cbar = plot_labeled_spectrogram(
        ax=ax_spec,
        wav_path=wav_file,
        labels=spec_lbl,
        onsets_ms=spec_on,
        offsets_ms=spec_off,
        t_start=SPEC_T_START,
        t_end=SPEC_T_END,
        f_min=SPEC_F_MIN_HZ,
        f_max=SPEC_F_MAX_HZ,
        nperseg=SPEC_NPERSEG,
        noverlap=SPEC_NOVERLAP,
        spec_cmap=SPEC_CMAP,
    )

    ax_trans = fig.add_subplot(gs[1, 0])
    trans_cbar = draw_transition_circle(
        ax=ax_trans,
        trans=trans,
        total_out=total_out,
        order=syl_order,
        cmap=trans_cmap,
        arrow_thick=ARROW_THICK,
        min_label_p=MIN_ARROW_LABEL_P,
        show_numbers=SHOW_ARROW_NUMBERS,
    )

    ax_mat = fig.add_subplot(gs[1, 1])
    mat_cbar = draw_clean_matrix(
        ax=ax_mat,
        mat_df=probs.reindex(index=syl_order, columns=syl_order),
        cmap=matrix_cmap,
    )

    fc.apply_figure_style(fig, [ax_spec, ax_trans, ax_mat])
    for cb in (spec_cbar, trans_cbar, mat_cbar):
        _style_colorbar(cb)

    fig.canvas.draw()
    b_left = ax_trans.get_position().x0
    b_right = ax_mat.get_position().x1
    s_pos = ax_spec.get_position()

    if spec_cbar is not None:
        cbar_pos = spec_cbar.ax.get_position()
        cbar_gap = max(cbar_pos.x0 - s_pos.x1, 0.008)
        cbar_w = cbar_pos.width
        spec_w = (b_right - b_left) - cbar_w - cbar_gap
        ax_spec.set_position([b_left, s_pos.y0, spec_w, s_pos.height])
        spec_cbar.ax.set_position(
            [b_left + spec_w + cbar_gap, s_pos.y0, cbar_w, s_pos.height]
        )
    else:
        ax_spec.set_position([b_left, s_pos.y0, b_right - b_left, s_pos.height])

    fc.save_figure_both(fig, base_out, dpi=DPI)
    if show_plot:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    run_song_overview()
