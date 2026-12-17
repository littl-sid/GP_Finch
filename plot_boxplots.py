"""
plot_boxplots.py:
Generates two types of firing-rate boxplots per recording and unit:
  1. BOS & rBOS comparison ("pre" [-2s, 0s) and "during" [0s, stim_dur))
  2. BOS vs. individual stimulus from PAIR_COMPARE_STIMS ("during", "post" [0, 1s),
     and "after" [1s, 2s) relative to song offset)

Groups stimuli side-by-side at each time-window position on the x-axis, tests
targeted hypothesis pairs (unpaired Mann-Whitney U between stimuli in the
same window; paired Wilcoxon across windows within the same stimulus), applies
Holm step-down correction per hypothesis family, displays significance stars
(or "n.s." for non-significant pairs) above brackets, and exports trial rates
and statistical tables as CSV files into:
  <OUTPUT_DIR>/boxplots/
"""

from __future__ import annotations

from itertools import combinations
import re

from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
REC = 8
UNIT: int | list[int] | None = 5  # int, list of ints, or None for all units in REC

# REC,UNIT: 3,11 5,7 8,5

# Stimuli tested against BOS in Plot Type 2 (each gets its own BOS vs. <stim> plot)
PAIR_COMPARE_STIMS: list[str] = ["intro rep", "deletion"]

# Holm correction family scope:
#   "targeted_axes" -> two families: between-stim in same window (MWU) &
#                      within-stim across windows (paired Wilcoxon)
#   "within_window" -> Holm per time window (only same-window pairs tested)
#   "within_stim"   -> Holm per stimulus across windows (only same-stim pairs tested)
#   "all_in_plot"   -> all pairwise comparisons in plot in one Holm family
HOLM_FAMILY: str = "targeted_axes"

# Time windows [s]
PRE_S = 2.0  # [ -PRE_S, 0.0 ) before song onset for BOS & rBOS
POST_1_S = 1.0  # [ stim_dur, stim_dur + POST_1_S ) -> "Post" (0-1s after offset)
AFTER_2_S = (
    2.0  # [ stim_dur + POST_1_S, stim_dur + AFTER_2_S ) -> "After" (1-2s after offset)
)

SHARED_LEFT = 0.095
SHARED_RIGHT = 0.965
YLABEL_FIG_X = 0.042

BOX_ALPHA = 0.55
LEGEND_ALPHA = 0.65

# Significance bracket spacing
BRACKET_STEP_SCALE = 0.115  # vertical spacing between stacked brackets (was 0.075)
BRACKET_TICK_SCALE = 0.024  # bracket vertical tick height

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


def _resolve_stim_color(stim_col: dict, sk: str, fallback: str) -> str:
    """Resolves stimulus color from stim_col, stimulus aliases/candidates, or STIM_PALETTE."""
    if stim_col and sk in stim_col:
        return stim_col[sk]

    resolve_fn = getattr(sett, "resolve_stim_candidates", None)
    palette = getattr(sett, "STIM_PALETTE", {}) or {}
    if callable(resolve_fn):
        for cand in resolve_fn(sk):
            if stim_col and cand in stim_col:
                return stim_col[cand]
            if cand in palette:
                return palette[cand]

    disp = sett.display_name(sk) if hasattr(sett, "display_name") else sk
    if stim_col and disp in stim_col:
        return stim_col[disp]
    return fallback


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


def _select_syllables_for_stim(
    syl_all: pd.DataFrame | None, stim_key: str
) -> pd.DataFrame:
    """Selects syllable rows for `stim_key`, including `'intro rep'` fallback for `'intro'`."""
    if syl_all is None or len(syl_all) == 0:
        return pd.DataFrame()

    candidates = [stim_key]
    if stim_key == "intro":
        candidates.append("intro rep")
    elif stim_key == "intro rep":
        candidates.append("intro")

    for cand in candidates:
        sub = syl_all[syl_all["stim"] == cand]
        if len(sub) > 0:
            if "used" in sub.columns:
                used_sub = sub[sub["used"].astype(bool)]
                if len(used_sub) > 0:
                    return used_sub
            return sub
    return pd.DataFrame()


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


def trial_window_rates(
    spikes_by_trial, trial_ids, a: float, b: float, shift_s: float = 0.0
) -> np.ndarray:
    """Trial-wise mean firing rate [Hz] within window [a, b) in aligned coordinates."""
    if len(trial_ids) == 0 or not (np.isfinite(a) and np.isfinite(b) and b > a):
        return np.empty(0, dtype=float)
    dur = b - a
    out = np.empty(len(trial_ids), dtype=float)
    for i, tid in enumerate(trial_ids):
        t = spikes_by_trial.get(int(tid), np.empty(0, dtype=float)) - shift_s
        out[i] = np.sum((t >= a) & (t < b)) / dur
    return out


# ==================================================
# STATISTICS HELPERS
# ==================================================
def _paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test for paired trial rates (within stimulus)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < sett.MIN_TRIALS:
        return np.nan
    diff = x - y
    if np.all(diff == 0):
        return 1.0
    try:
        return float(
            stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue
        )
    except ValueError:
        return np.nan


def _unpaired_mwu(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Mann-Whitney U test for independent trial rates (between stimuli)."""
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) < sett.MIN_TRIALS or len(y) < sett.MIN_TRIALS:
        return np.nan
    if np.ptp(np.r_[x, y]) == 0:
        return 1.0
    try:
        return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def _draw_sig_bracket(
    ax, x1: float, x2: float, y: float, h: float, label: str, color="k", lw: float = 2.2
):
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        lw=lw,
        c=color,
        clip_on=False,
        solid_capstyle="butt",
        solid_joinstyle="miter",
    )
    ax.text(
        0.5 * (x1 + x2),
        y + h * 1.15,
        label,
        ha="center",
        va="bottom",
        fontsize=fc.TICK_FONTSIZE,
        fontweight=fc.TICK_FONTWEIGHT,
        color=color,
    )


def _pair_scope_and_family(
    stim_a: str, win_a: str, stim_b: str, win_b: str, holm_family: str
) -> tuple[bool, str | None]:
    """
    Returns (is_included, holm_family_id).
    Focuses on:
      - between-stimulus comparisons within the same window (win_a == win_b, stim_a != stim_b)
      - within-stimulus comparisons across windows (stim_a == stim_b, win_a != win_b)
    Cross-stimulus + cross-window pairs (stim_a != stim_b and win_a != win_b) are excluded
    unless `holm_family == "all_in_plot"`.
    """
    mode = str(holm_family).strip().lower()
    same_stim = stim_a == stim_b
    same_win = win_a == win_b

    if mode == "all_in_plot":
        return True, "all_in_plot"

    if same_stim and not same_win:
        if mode == "within_window":
            return False, None
        if mode == "within_stim":
            return True, f"stim:{stim_a}"
        return True, "within_stim_across_windows"

    if (not same_stim) and same_win:
        if mode == "within_stim":
            return False, None
        if mode == "within_window":
            return True, f"window:{win_a}"
        return True, "between_stim_same_window"

    return False, None


def _run_targeted_stats(
    rec_nr: int,
    u: int,
    is_su: bool,
    plot_type: str,
    comparison_label: str,
    groups: list[dict],
    holm_family: str,
) -> list[dict]:
    """
    Runs pairwise tests for between-stimulus same-window (unpaired Mann-Whitney U)
    and within-stimulus across-window (paired Wilcoxon) comparisons, then applies
    Holm step-down correction within each family.
    """
    rows: list[dict] = []
    for idx_a, idx_b in combinations(range(len(groups)), 2):
        ga = groups[idx_a]
        gb = groups[idx_b]
        included, fam_id = _pair_scope_and_family(
            ga["stim"], ga["win"], gb["stim"], gb["win"], holm_family
        )
        if not included or fam_id is None:
            continue

        xa = ga["values"]
        xb = gb["values"]
        same_stim = ga["stim"] == gb["stim"]

        if same_stim and len(xa) == len(xb):
            p_raw = _paired_wilcoxon(xa, xb)
            test_name = "wilcoxon_signedrank_two_sided"
        else:
            p_raw = _unpaired_mwu(xa, xb)
            test_name = "mannwhitneyu_two_sided"

        rows.append(
            dict(
                rec=rec_nr,
                unit_id=u,
                single_unit=is_su,
                plot_type=plot_type,
                comparison=comparison_label,
                holm_family_setting=holm_family,
                holm_family=fam_id,
                idx_a=idx_a,
                idx_b=idx_b,
                group_a=ga["label"],
                group_b=gb["label"],
                stim_a=ga["stim"],
                win_a=ga["win"],
                stim_b=gb["stim"],
                win_b=gb["win"],
                test=test_name,
                n_a=int(np.sum(np.isfinite(xa))),
                n_b=int(np.sum(np.isfinite(xb))),
                median_a=float(np.nanmedian(xa)) if len(xa) else np.nan,
                median_b=float(np.nanmedian(xb)) if len(xb) else np.nan,
                p_raw=float(p_raw) if np.isfinite(p_raw) else np.nan,
                p_holm=np.nan,
                stars="",
                sig=False,
            )
        )

    fam_indices: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        fam_indices.setdefault(r["holm_family"], []).append(i)

    for _, idxs in fam_indices.items():
        raw_ps = [rows[i]["p_raw"] for i in idxs]
        adj_ps = sett.holm(raw_ps)
        for i, pa in zip(idxs, adj_ps):
            p_val = float(pa) if np.isfinite(pa) else np.nan
            st = sett.stars(p_val) if np.isfinite(p_val) else ""
            rows[i]["p_holm"] = p_val
            rows[i]["stars"] = st
            rows[i]["sig"] = bool(np.isfinite(p_val) and p_val < sett.ALPHA)

    return rows


# ==================================================
# GROUPED WINDOW BOXPLOT RENDERER
# ==================================================
def _render_grouped_window_boxplot(
    rec_nr: int,
    u: int,
    is_su: bool,
    ucol: str,
    stim_col: dict[str, str],
    plot_type: str,
    comparison_label: str,
    stims: list[str],
    win_defs: list[tuple[str, str]],
    groups: list[dict],
    base_out,
    holm_family: str,
) -> list[dict]:
    if not groups or not stims or not win_defs:
        return []

    stat_rows = _run_targeted_stats(
        rec_nr=rec_nr,
        u=u,
        is_su=is_su,
        plot_type=plot_type,
        comparison_label=comparison_label,
        groups=groups,
        holm_family=holm_family,
    )

    val_records: list[dict] = []
    all_vals: list[float] = []
    for g in groups:
        vals = np.asarray(g["values"], dtype=float)
        finite_vals = vals[np.isfinite(vals)]
        all_vals.extend(finite_vals.tolist())
        for tr_i, v in enumerate(vals):
            val_records.append(
                dict(
                    rec=rec_nr,
                    unit_id=u,
                    single_unit=is_su,
                    plot_type=plot_type,
                    comparison=comparison_label,
                    stim=g["stim"],
                    window=g["win"],
                    group=g["label"],
                    trial_idx=tr_i,
                    firing_rate_hz=float(v) if np.isfinite(v) else np.nan,
                )
            )
    if val_records:
        pd.DataFrame(val_records).to_csv(
            base_out.with_name(base_out.name + "_values.csv"),
            index=False,
            encoding="utf-8",
        )

    pd.DataFrame(stat_rows).to_csv(
        base_out.with_name(base_out.name + "_stats.csv"), index=False, encoding="utf-8"
    )

    fig = plt.figure(figsize=(fc.FIG_WIDTH_IN, 7.6))
    gs = GridSpec(
        1,
        1,
        figure=fig,
        left=SHARED_LEFT,
        right=SHARED_RIGHT,
        top=0.88,
        bottom=0.12,
    )
    ax = fig.add_subplot(gs[0, 0])

    n_windows = len(win_defs)
    n_stims = len(stims)
    group_centers = np.arange(n_windows, dtype=float)
    total_group_width = 0.64
    box_w = total_group_width / max(n_stims, 1)
    offsets = (np.arange(n_stims) - 0.5 * (n_stims - 1)) * box_w

    group_by_key = {(g["win"], g["stim"]): g for g in groups}
    pos_by_group_idx: dict[int, float] = {}
    for gi, g in enumerate(groups):
        wi = next(i for i, (wk, _) in enumerate(win_defs) if wk == g["win"])
        si = stims.index(g["stim"])
        pos_by_group_idx[gi] = float(group_centers[wi] + offsets[si])

    rng = np.random.default_rng(42)
    for wi, (wk, _) in enumerate(win_defs):
        for si, sk in enumerate(stims):
            g = group_by_key.get((wk, sk))
            if g is None:
                continue
            pos = float(group_centers[wi] + offsets[si])
            vals = np.asarray(g["values"], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            col = _resolve_stim_color(stim_col, sk, ucol)

            ax.boxplot(
                [vals],
                positions=[pos],
                widths=box_w * 0.78,
                patch_artist=True,
                showfliers=False,
                zorder=2,
                boxprops=dict(
                    facecolor=col, edgecolor="k", linewidth=1.1, alpha=BOX_ALPHA
                ),
                medianprops=dict(color="k", linewidth=1.8),
                whiskerprops=dict(color="k", linewidth=1.1),
                capprops=dict(color="k", linewidth=1.1),
            )
            jitter = rng.uniform(-box_w * 0.22, box_w * 0.22, size=len(vals))
            ax.scatter(
                np.full_like(vals, pos) + jitter,
                vals,
                color=col,
                edgecolor="k",
                linewidth=0.5,
                s=28,
                alpha=0.9,
                zorder=3,
            )

    base_max = max(max(all_vals) if all_vals else 1.0, 1.0)
    step_h = base_max * BRACKET_STEP_SCALE
    tick_h = base_max * BRACKET_TICK_SCALE
    cur_y = base_max + step_h * 0.55

    for r in stat_rows:
        if not np.isfinite(r["p_holm"]):
            continue
        label = r["stars"] if (r["sig"] and r["stars"]) else "n.s."
        x1 = pos_by_group_idx[r["idx_a"]]
        x2 = pos_by_group_idx[r["idx_b"]]
        _draw_sig_bracket(ax, x1, x2, cur_y, tick_h, label, color="k")
        cur_y += step_h

    global_top = max(base_max * 1.08, cur_y + tick_h * 1.6)
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.45)
    ax.set_xticks(group_centers, [wlab for _, wlab in win_defs])
    ax.set_xlim(-0.55, n_windows - 0.45)
    ax.set_ylim(-0.05 * base_max, global_top * 1.26)
    ax.set_ylabel("Mean FR [Hz]")

    legend_handles = [
        Patch(
            facecolor=_resolve_stim_color(stim_col, sk, ucol),
            edgecolor="k",
            alpha=LEGEND_ALPHA,
            label=sett.display_name(sk),
        )
        for sk in stims
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=False,
        ncol=len(stims),
        fontsize=fc.TICK_FONTSIZE,
    )
    fc.style_legend(leg)

    fc.apply_figure_style(fig, [ax])
    _set_aligned_ylabel(fig, ax, "Mean FR [Hz]", x_fig=YLABEL_FIG_X)
    fc.save_figure_both(fig, base_out, dpi=DPI)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)
    return stat_rows


# ==================================================
# PLOT TYPE 1 & PLOT TYPE 2 BUILDERS
# ==================================================
def plot_bos_rbos_boxplot(
    rec_nr: int,
    u: int,
    is_su: bool,
    ucol: str,
    stim_col: dict[str, str],
    tr: pd.DataFrame,
    spikes: dict[int, np.ndarray],
    syl_all: pd.DataFrame | None,
    base_out,
    holm_family: str = HOLM_FAMILY,
) -> list[dict]:
    """Plot Type 1: BOS & rBOS grouped on x-axis by Pre (-2s..0s) and During [0s..stim_dur)."""
    stims = [s for s in ["BOS", "rBOS"] if s in set(sett.eval_keys(tr))]
    if not stims:
        return []

    win_defs = [
        ("pre", "Pre"),
        ("during", "During"),
    ]
    groups: list[dict] = []
    for wk, wlab in win_defs:
        for sk in stims:
            sub = sett.match_trials_for_stim(tr, sk)
            tids = sub["trial"].to_numpy()
            _, _, shift_s, stim_dur = aligned_stim_window(syl_all, sk, sub)
            w_bounds = {
                "pre": (-float(PRE_S), 0.0),
                "during": (0.0, float(stim_dur)),
            }
            a, b = w_bounds[wk]
            vals = trial_window_rates(spikes, tids, a, b, shift_s=shift_s)
            groups.append(
                dict(
                    stim=sk,
                    win=wk,
                    label=f"{sett.display_name(sk)} {wlab}",
                    values=vals,
                )
            )

    return _render_grouped_window_boxplot(
        rec_nr=rec_nr,
        u=u,
        is_su=is_su,
        ucol=ucol,
        stim_col=stim_col,
        plot_type="bos_rbos",
        comparison_label="BOS vs rBOS (Pre / During)",
        stims=stims,
        win_defs=win_defs,
        groups=groups,
        base_out=base_out,
        holm_family=holm_family,
    )


def plot_bos_vs_stim_boxplot(
    rec_nr: int,
    u: int,
    is_su: bool,
    ucol: str,
    stim_col: dict[str, str],
    tr: pd.DataFrame,
    spikes: dict[int, np.ndarray],
    syl_all: pd.DataFrame | None,
    other_stim: str,
    base_out,
    holm_family: str = HOLM_FAMILY,
) -> list[dict]:
    """
    Plot Type 2: BOS vs. `other_stim` grouped on x-axis by During [0s..stim_dur),
    Post [stim_dur..stim_dur+1s), and After [stim_dur+1s..stim_dur+2s).
    """
    avail = set(sett.eval_keys(tr))
    if "BOS" not in avail or other_stim not in avail:
        return []

    stims = ["BOS", other_stim]
    win_defs = [
        ("during", "During"),
        ("post", "Post"),
        ("after", "After"),
    ]
    groups: list[dict] = []
    for wk, wlab in win_defs:
        for sk in stims:
            sub = sett.match_trials_for_stim(tr, sk)
            tids = sub["trial"].to_numpy()
            _, _, shift_s, stim_dur = aligned_stim_window(syl_all, sk, sub)
            w_bounds = {
                "during": (0.0, float(stim_dur)),
                "post": (float(stim_dur), float(stim_dur) + float(POST_1_S)),
                "after": (
                    float(stim_dur) + float(POST_1_S),
                    float(stim_dur) + float(AFTER_2_S),
                ),
            }
            a, b = w_bounds[wk]
            vals = trial_window_rates(spikes, tids, a, b, shift_s=shift_s)
            groups.append(
                dict(
                    stim=sk,
                    win=wk,
                    label=f"{sett.display_name(sk)} {wlab}",
                    values=vals,
                )
            )

    return _render_grouped_window_boxplot(
        rec_nr=rec_nr,
        u=u,
        is_su=is_su,
        ucol=ucol,
        stim_col=stim_col,
        plot_type="bos_vs_stim",
        comparison_label=f"BOS vs {sett.display_name(other_stim)}",
        stims=stims,
        win_defs=win_defs,
        groups=groups,
        base_out=base_out,
        holm_family=holm_family,
    )


# ==================================================
# 3. MAIN PIPELINE
# ==================================================
def run_boxplots(
    rec_nr: int = REC,
    unit: int | list[int] | None = UNIT,
    pair_compare_stims: list[str] | None = None,
    holm_family: str = HOLM_FAMILY,
) -> None:
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    out_dir = sett.OUTPUT_DIR / "boxplots"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_p = rec_dir / "trials.csv"
    sp_p = rec_dir / f"spike_times_{rec_nr}.csv"
    if not tr_p.exists() or not sp_p.exists():
        print(
            f"Recording {rec_nr}: trials.csv or spike_times_{rec_nr}.csv missing -> skipped."
        )
        return

    tr = pd.read_csv(tr_p)
    df = pd.read_csv(sp_p)
    qm, unit_ids, unit_color = sett.load_units(rec_dir)
    selected_units = _resolve_units(unit, list(unit_ids))
    stim_color = sett.build_stim_colors(tr)
    syl_all = sa.load_syllables(rec_dir)

    wanted_pairs = (
        list(PAIR_COMPARE_STIMS)
        if pair_compare_stims is None
        else list(pair_compare_stims)
    )
    active_pairs = _active_stims(tr, wanted_pairs)

    all_stat_rows: list[dict] = []
    for u in selected_units:
        d_u = df[df["unit_id"] == u]
        spikes = {
            int(t): g["t_rel_onset_s"].to_numpy(float) for t, g in d_u.groupby("trial")
        }
        is_su = bool(qm.loc[u, "single_unit"])
        ucol = unit_color[u]

        rows_br = plot_bos_rbos_boxplot(
            rec_nr=rec_nr,
            u=u,
            is_su=is_su,
            ucol=ucol,
            stim_col=stim_color,
            tr=tr,
            spikes=spikes,
            syl_all=syl_all,
            base_out=out_dir / f"rec{rec_nr}_unit{u}_BOS_rBOS_boxplot",
            holm_family=holm_family,
        )
        all_stat_rows.extend(rows_br)

        for stim_x in active_pairs:
            if stim_x == "BOS":
                continue
            rows_pair = plot_bos_vs_stim_boxplot(
                rec_nr=rec_nr,
                u=u,
                is_su=is_su,
                ucol=ucol,
                stim_col=stim_color,
                tr=tr,
                spikes=spikes,
                syl_all=syl_all,
                other_stim=stim_x,
                base_out=out_dir
                / f"rec{rec_nr}_unit{u}_BOS_vs_{_safe_slug(stim_x)}_boxplot",
                holm_family=holm_family,
            )
            all_stat_rows.extend(rows_pair)

    if all_stat_rows:
        pd.DataFrame(all_stat_rows).to_csv(
            out_dir / f"rec{rec_nr}_boxplots_stats.csv", index=False, encoding="utf-8"
        )
    print(f"Recording {rec_nr}: plotted {len(selected_units)} unit(s) -> {out_dir}")


if __name__ == "__main__":
    run_boxplots()
