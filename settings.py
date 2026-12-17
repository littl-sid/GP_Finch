"""
settings.py: Central configuration for data, paths, font sizes, colors, and statistics.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_config as _fc

# ==================================================
# 1. PATHS & RECORDINGS
# ==================================================
REC_LIST = [1, 3, 5, 8, 15]
BASE_RESULTS_DIR = Path("GP_finch/sorting_results")
OUTPUT_DIR = Path(
    "GP_finch/the_results"
)  # Central figure/output folder (organized by recording)
STIM_PAD_CSV = Path("GP_finch/stim_pauses.csv")
STIM_AUDIO_DIR = Path("GP_finch/stim_label")
STIM_AUDIO_FILES: dict[str, dict[str, Path]] = {}

EDGE_S = 0.1
RECOMPUTE_CACHE: bool | None = False


def rec_output_dir(rec: int | str) -> Path:
    """Returns <OUTPUT_DIR>/rec_<rec> and creates it if needed."""
    p = OUTPUT_DIR / f"rec_{rec}"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ==================================================
# 2. FONT SIZES (TAKEN FROM figure_config.py)
# ==================================================
FONT_CFG = dict(
    base_size=_fc.BASE_FONT_SIZE,
    title_scale=_fc.TITLE_SCALE,
    label_scale=_fc.LABEL_SCALE,
    tick_scale=_fc.TICK_SCALE,
    legend_scale=_fc.LEGEND_SCALE,
)


def apply_global_font_size(
    base_size: float | None = None,
    title_scale: float | None = None,
    label_scale: float | None = None,
    tick_scale: float | None = None,
    legend_scale: float | None = None,
    font_family: str | None = None,
) -> None:
    """Applies font sizes from figure_config.py (with optional overrides) to rcParams."""
    b = _fc.BASE_FONT_SIZE if base_size is None else float(base_size)
    ts = _fc.TITLE_SCALE if title_scale is None else float(title_scale)
    ls = _fc.LABEL_SCALE if label_scale is None else float(label_scale)
    tks = _fc.TICK_SCALE if tick_scale is None else float(tick_scale)
    lgs = _fc.LEGEND_SCALE if legend_scale is None else float(legend_scale)

    if font_family:
        plt.rcParams["font.family"] = font_family

    plt.rcParams.update(
        {
            "font.size": b,
            "axes.titlesize": b * ts,
            "axes.labelsize": b * ls,
            "xtick.labelsize": b * tks,
            "ytick.labelsize": b * tks,
            "legend.fontsize": b * lgs,
            "figure.titlesize": b * ts,
        }
    )


apply_global_font_size(**FONT_CFG)

# ==================================================
# 3. STIMULI, TIME WINDOWS & SYLLABLES
# ==================================================
EVAL_STIMS: list[str] = ["BOS", "rBOS", "deletion", "intro rep"]
REF_STIM = "BOS"
SYL_STIMS: list[str] = ["BOS", "rBOS", "deletion", "intro rep"]
REVERSED_STIMS: list[str] = ["rBOS"]

STIM_ALIASES: dict[str, str | list[str]] = {
    "BOS": ["bk06pk06_BOS", "or12wh12_BOS", "BOS"],
    "rBOS": ["bk06pk06_rBOS", "or12wh12_rBOS", "rBOS"],
    "deletion": ["bk06pk06_chunk_del", "or12wh12_chunk_del_corr", "deletion"],
    "intro rep": ["bk06pk06_intro", "or12wh12_intro", "intro"],
    "WN 1": ["bk06pk06_WN_1", "WN_1"],
    "WN 2": ["bk06pk06_WN_2", "WN_2"],
}
STIM_DISPLAY_NAMES: dict[str, str] = {}

# Shared PSTH settings across scripts
PSTH_BIN_S = 0.01
PSTH_SMOOTH_S = 0.01

PRE_S = 1.0
POST_S = 1.0
FALLBACK_STIM_DUR_S = 1.5
BIN_S = PSTH_BIN_S
SMOOTH_S = PSTH_SMOOTH_S
SMOOTH_SEM_BIN_S = 0.0
RESP_LATENCY_S = 0.0
RATE_TRIM_START_S = 0.0
RATE_TRIM_END_S = 0.0


SYL_SPAN_ALPHA = 0.10
SYL_PAD_PRE_S = 0.10
SYL_PAD_POST_S = 0.10
SYL_BIN_S = PSTH_BIN_S
SYL_SMOOTH_S = PSTH_SMOOTH_S
SYL_PER_ROW = 10
POOL_MODE = "trial"
BAR_SHOW_POINTS = True
BAR_SHOW_NS = False
MIN_SEQ_BLOCK = 3
IGNORE_LABELS = ""

ADC_CHANNEL_IDX = 0
N_TRIALS_AVG = 10
SPEC_F_MIN_HZ = 500.0
SPEC_F_MAX_HZ = 8500.0
SPEC_NPERSEG = 512
SPEC_NOVERLAP = 448
SPEC_CMAP = "magma"

ENV_FS = 1000
ENV_SMOOTH_S = 0.004
ALIGN_MARGIN_S = 0.05
MIN_NCC = 0.5
SYL_SPEC_SOURCE = "wav"
WAV_SPEC_NPERSEG = 512
WAV_SPEC_NOVERLAP = 448


# ==================================================
# 4. COLORS
# ==================================================
choc = "#472C1C"
orange = "#A74010"
rust = "#5E0A0A"
blue = "#667085"
sand = "#E5C38E"

bl = "#0072B2"
verm = "#009e73"
turq = "#D55E00"
pink = "#CC79A7"

petrol = "#E241B4"
gold = "#9FC61F"

STIM_PALETTE = {
    "or12wh12_BOS": bl,
    "bk06pk06_BOS": bl,
    "or12wh12_rBOS": verm,
    "bk06pk06_rBOS": verm,
    "bk06pk06_chunk_del": pink,
    "or12wh12_chunk_del_corr": pink,
    "bk06pk06_intro": turq,
    "or12wh12_intro": turq,
    "gold": gold,
}


def _mix(c, other, f):
    a, b = np.array(mcolors.to_rgb(c)), np.array(mcolors.to_rgb(other))
    return tuple(a * (1 - f) + b * f)


def _variant(c):
    r, g, b = mcolors.to_rgb(c)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return _mix(c, "white", 0.45) if lum < 0.3 else _mix(c, "black", 0.35)


def make_stim_colors(all_stims, palette=None):
    palette = STIM_PALETTE if palette is None else palette
    colors = {s: mcolors.to_rgb(palette[s]) for s in all_stims if s in palette}
    used = {tuple(np.round(c, 4)) for c in colors.values()}
    pool = [
        mcolors.to_rgb(c)
        for k, c in palette.items()
        if k not in all_stims and tuple(np.round(mcolors.to_rgb(c), 4)) not in used
    ]
    pool = (pool + [_variant(c) for c in pool]) or [(0.5, 0.5, 0.5)]
    i = 0
    for s in all_stims:
        if s not in colors:
            colors[s] = pool[i % len(pool)]
            i += 1
    return colors


def make_unit_colors(unit_ids) -> dict:
    return {
        u: colorsys.hls_to_rgb((i * 0.618034) % 1, 0.45, 0.8)
        for i, u in enumerate(unit_ids)
    }


def load_units(rec_dir: Path):
    qm = pd.read_csv(Path(rec_dir) / "quality_metrics.csv", index_col=0)
    qm["single_unit"] = qm["single_unit"].astype(bool)
    unit_ids = list(qm.index)
    return qm, unit_ids, make_unit_colors(unit_ids)


# ==================================================
# 5. STIMULUS & PAUSE HELPERS
# ==================================================
def _norm_bird(name: str) -> str:
    s = str(name).strip().lower()
    return "or12wh12" if s == "wh12or12" else s


def _norm_stim_token(tok: str) -> str:
    s = str(tok).strip().lower().replace(" ", "_")
    mapping = {
        "intro": "intro",
        "bos": "BOS",
        "rbos": "rBOS",
        "chunk_del": "chunk_del",
        "chunk_del_corr": "chunk_del_corr",
        "wn_1": "WN_1",
        "wn_2": "WN_2",
    }
    return mapping.get(s, str(tok).strip())


def load_stim_pauses(
    csv_path: Path | None = None,
) -> dict[tuple[str, str], tuple[float, float]]:
    p = STIM_PAD_CSV if csv_path is None else Path(csv_path)
    if not p.exists():
        return {}

    df = None
    for sep in (None, ";", ","):
        try:
            cand = pd.read_csv(p, sep=sep, engine="python")
            if len(cand.columns) >= 4:
                df = cand
                break
        except Exception:
            continue
    if df is None or df.empty:
        return {}

    cols = {str(c).strip().lower(): c for c in df.columns}
    bird_col = cols.get("bird")
    stim_col = cols.get("stimulus") or cols.get("stim")
    pre_col = next((v for k, v in cols.items() if "pre" in k), None)
    post_col = next((v for k, v in cols.items() if "post" in k), None)
    if not (stim_col and pre_col and post_col):
        return {}

    work = df.copy()
    if bird_col:
        work[bird_col] = work[bird_col].replace("", np.nan).ffill()
    else:
        work["_bird"] = ""
        bird_col = "_bird"

    out: dict[tuple[str, str], tuple[float, float]] = {}
    for _, row in work.iterrows():
        stim_raw = row[stim_col]
        if pd.isna(stim_raw) or not str(stim_raw).strip():
            continue
        bird = _norm_bird(row[bird_col]) if pd.notna(row[bird_col]) else ""
        stim_tok = _norm_stim_token(stim_raw)
        try:
            pre_s = float(str(row[pre_col]).replace(",", "."))
            post_s = float(str(row[post_col]).replace(",", "."))
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(pre_s) and np.isfinite(post_s)):
            continue
        full_key = f"{bird}_{stim_tok}".strip("_").lower()
        out[(bird, full_key)] = (pre_s, post_s)
        out[(bird, stim_tok.lower())] = (pre_s, post_s)
        out[("", full_key)] = (pre_s, post_s)
        out[("", stim_tok.lower())] = (pre_s, post_s)
    return out


_STIM_PAUSE_CACHE: dict[tuple[str, str], tuple[float, float]] | None = None


def get_stim_trim_s(
    raw_stim: str | None,
    default_pre: float = RATE_TRIM_START_S,
    default_post: float = RATE_TRIM_END_S,
) -> tuple[float, float]:
    global _STIM_PAUSE_CACHE
    if _STIM_PAUSE_CACHE is None:
        _STIM_PAUSE_CACHE = load_stim_pauses()
    if not raw_stim or not _STIM_PAUSE_CACHE:
        return float(default_pre), float(default_post)

    s_low = str(raw_stim).strip().lower()
    bird = ""
    for prefix in ("bk06pk06", "or12wh12", "wh12or12"):
        if s_low.startswith(prefix + "_"):
            bird = _norm_bird(prefix)
            break

    for key in (
        (bird, s_low),
        ("", s_low),
        (bird, s_low.removeprefix(bird + "_")),
        ("", s_low.removeprefix(bird + "_")),
    ):
        if key in _STIM_PAUSE_CACHE:
            return _STIM_PAUSE_CACHE[key]

    return float(default_pre), float(default_post)


def resolve_stim_candidates(key_or_name: str) -> list[str]:
    if key_or_name in STIM_ALIASES:
        val = STIM_ALIASES[key_or_name]
        return [val] if isinstance(val, str) else list(val)
    return [key_or_name]


def match_trials_for_stim(tr: pd.DataFrame, key_or_name: str) -> pd.DataFrame:
    cands = resolve_stim_candidates(key_or_name)
    sub = tr[tr["stim"].isin(cands) & tr["onset_s"].notna()].copy()
    return sub.sort_values("trial")


STIM_DISPLAY_NAMES.update(
    {
        "intro": "intro rep",
        "bk06pk06_intro": "intro rep",
        "or12wh12_intro": "intro rep",
    }
)


def display_name(key_or_name: str) -> str:
    key = str(key_or_name)
    if key in STIM_DISPLAY_NAMES:
        return STIM_DISPLAY_NAMES[key]
    low_map = {str(k).lower(): v for k, v in STIM_DISPLAY_NAMES.items()}
    if key.lower() in low_map:
        return low_map[key.lower()]
    return key


def median_dur(sub: pd.DataFrame, fallback: float = FALLBACK_STIM_DUR_S) -> float:
    if len(sub) > 0 and sub["stim_dur_s"].notna().any():
        return float(sub["stim_dur_s"].dropna().median())
    return fallback


def build_stim_colors(tr: pd.DataFrame) -> dict:
    raw = sorted(s for s in tr["stim"].unique() if pd.notna(s) and s != "unknown")
    base = make_stim_colors(raw)
    base["unknown"] = (0.6, 0.6, 0.6)
    colors = dict(base)
    for key in list(STIM_ALIASES) + list(EVAL_STIMS) + raw:
        if key in colors:
            continue
        cands = resolve_stim_candidates(key)
        found = next((base[c] for c in cands if c in base), None)
        colors[key] = found if found is not None else make_stim_colors([key])[key]
        if found is not None:
            for c in cands:
                colors.setdefault(c, found)
    return colors


def rec_window(tr: pd.DataFrame) -> tuple[float, float]:
    keys = set(EVAL_STIMS) | {"BOS", "rBOS"}
    durs = [median_dur(match_trials_for_stim(tr, k), 0.0) for k in keys]
    return -PRE_S, max(max(durs), FALLBACK_STIM_DUR_S) + POST_S


def eval_keys(tr: pd.DataFrame, keys=None) -> list[str]:
    keys = EVAL_STIMS if keys is None else keys
    return [k for k in keys if len(match_trials_for_stim(tr, k)) > 0]


# ==================================================
# 6. STATISTICS
# ==================================================
ALPHA = 0.05
HOLM_FAMILY = "unit_stim"
SYL_TEST = "ranksum"
MIN_TRIALS = 3


def holm(p):
    p = np.asarray(p, float)
    adj = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv, m = p[ok], int(ok.sum())
    if m == 0:
        return adj
    order = np.argsort(pv)
    step = np.maximum.accumulate((m - np.arange(m)) * pv[order])
    out = np.empty(m)
    out[order] = np.minimum(step, 1.0)
    adj[ok] = out
    return adj


def adjust(res: pd.DataFrame, col: str, family: str | None = None) -> pd.Series:
    family = HOLM_FAMILY if family is None else family
    by = {"all": [], "unit": ["unit_id"], "unit_stim": ["unit_id", "stim"]}[family]
    if not by:
        return pd.Series(holm(res[col].to_numpy()), index=res.index)
    return res.groupby(by)[col].transform(
        lambda x: pd.Series(holm(x.to_numpy()), index=x.index)
    )


def compare_groups(x, y, test: str | None = None) -> float:
    from scipy import stats

    test = SYL_TEST if test is None else test
    x, y = np.asarray(x, float), np.asarray(y, float)
    try:
        if test == "signedrank":
            if len(x) != len(y):
                return np.nan
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            if len(x) < MIN_TRIALS:
                return np.nan
            if np.all(x == y):
                return 1.0
            return float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        if len(x) < MIN_TRIALS or len(y) < MIN_TRIALS:
            return np.nan
        if np.ptp(np.r_[x, y]) == 0:
            return 1.0
        return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def stars(p, alpha: float | None = None) -> str:
    alpha = ALPHA if alpha is None else alpha
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < alpha else ""
