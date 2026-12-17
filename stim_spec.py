"""
plot_stim_specs.py:
Plots onset-aligned (t = 0) stimulus spectrograms in stacked rows for
each recording using settings from settings.py, stim_audio.py, and
figure_config.py without arbitrary scaling adjustments.

FIXES (vs. earlier version):
  * Stimulus keys are resolved through all aliases / display names
    (e.g. "intro" <-> "intro rep"), so the wavspec.npz entry is found again
    instead of silently falling back to stim_cache.npz (different dB scale).
  * Raw wav fallback is normalized to [-1, 1] (int16 no longer ~90 dB too loud).
  * NORM_MODE: "none" (absolute dB, default; correct when all stimuli are cuts
    of the same recording), "noise" (align each spectrogram's noise floor) or
    "max" (align peaks; NOT recommended, raises the noise floor of quiet cuts).
  * Onset (t = 0) is always the SONG onset: first syllable; if there are no
    syllables, detected from the spectrogram; trial table only as fallback.
  * Warns if the noise floors of the stimuli differ strongly (= different sources).
  * The spectrogram source used per stimulus is printed.

Saves PNG and PDF figures under:
  <OUTPUT_DIR>/stim_specs/rec_<rec>_stimuli_onset_aligned.png
  <OUTPUT_DIR>/stim_specs/rec_<rec>_stimuli_onset_aligned.pdf
"""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# 1. GLOBAL SETTINGS (EDIT HERE)
# ==================================================
RECS = (5, 3)
STIM_KEYS = ("BOS", "rBOS", "deletion", "intro")
OUT_DIR = sett.OUTPUT_DIR / "stim_specs"

FIG_WIDTH_IN = fc.FIG_WIDTH_IN
ROW_HEIGHT_IN = 2.60
EXTRA_HEIGHT_IN = 1.00

SPEC_CMAP = getattr(sett, "SPEC_CMAP", "magma")
SPEC_F_MIN_KHZ = float(getattr(sett, "SPEC_F_MIN_HZ", 500.0)) / 1000.0
SPEC_F_MAX_KHZ = float(getattr(sett, "SPEC_F_MAX_HZ", 8500.0)) / 1000.0
SPEC_NPERSEG = int(getattr(sett, "SPEC_NPERSEG", 512))
SPEC_NOVERLAP = int(getattr(sett, "SPEC_NOVERLAP", 448))

DPI = 200

# "none"  : absolute dB from the cache (use when all stimuli are cuts of the same
#           recording and come from the same source file)
# "noise" : shift each spectrogram so its noise floor (NOISE_PCT percentile) is
#           identical -> fallback if stimuli come from different sources
# "max"   : shift each spectrogram so its peak = 0 dB (raises noise floor of
#           quiet stimuli, usually not wanted)
NORM_MODE = "none"
NOISE_PCT = 5.0
NOISE_WARN_DB = 10.0
# Percentiles for the shared color range
VMIN_PCT = 2.0
VMAX_PCT = 99.8


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================
def resolve_stim_key(stim_key: str, available_stims: list[str]) -> str:
    """Finds the matching stimulus key in the available dataset (e.g., 'rBOS' vs 'rbos')."""
    if stim_key in available_stims:
        return stim_key
    low_map = {str(s).lower(): s for s in available_stims}
    if stim_key.lower() in low_map:
        return low_map[stim_key.lower()]
    # alias match, e.g. "intro" -> "bk06pk06_intro" / "or12wh12_intro"
    for cand in key_candidates(stim_key):
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    return stim_key


def stim_name_set(stim_key: str) -> set[str]:
    """All lower-case names that refer to the same stimulus (for matching tables)."""
    return {c.lower() for c in key_candidates(stim_key)}


def detect_song_span(
    t: np.ndarray,
    S_db: np.ndarray,
    min_dur_s: float = 0.03,
    smooth_s: float = 0.02,
    min_rise_db: float = 8.0,
    frac: float = 0.3,
) -> tuple[float, float] | None:
    """
    Detects song onset/offset from the spectrogram itself: band power envelope,
    threshold = noise floor + max(min_rise_db, frac * dynamic range), first/last
    sustained (>= min_dur_s) supra-threshold segment.
    """
    from scipy.ndimage import uniform_filter1d

    t = np.asarray(t, float)
    S = np.asarray(S_db, float)
    if S.ndim != 2 or S.shape[1] < 5 or len(t) != S.shape[1]:
        return None
    p = np.where(np.isfinite(S), 10.0 ** (S / 10.0), 0.0)
    env = 10.0 * np.log10(np.maximum(p.mean(axis=0), 1e-30))
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return None
    env = uniform_filter1d(env, size=max(1, int(round(smooth_s / dt))))
    floor, peak = np.percentile(env, 10), np.percentile(env, 99)
    thr = floor + max(min_rise_db, frac * (peak - floor))
    above = env > thr
    if not above.any():
        return None
    edges = np.diff(np.r_[0, above.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    keep = [(i0, i1) for i0, i1 in zip(starts, ends) if (i1 - i0 + 1) * dt >= min_dur_s]
    if not keep:
        return None
    return float(t[keep[0][0]]), float(t[keep[-1][1]])


def get_stim_onset_offset(
    tr: pd.DataFrame,
    syl_df: pd.DataFrame,
    stim_key: str,
    t_min_raw: float,
    t_max_raw: float,
    t: np.ndarray | None = None,
    S_db: np.ndarray | None = None,
) -> tuple[float, float | None]:
    """
    Returns the SONG onset (-> t = 0) and offset. Priority:
      1. first / last used syllable (syllable table)
      2. detected from the spectrogram (band-power envelope)
      3. trial table columns
      4. start of the spectrogram (last resort)
    """
    t_on = None
    t_off = None
    src_on = src_off = None

    # 1. syllables
    if syl_df is not None and len(syl_df) > 0:
        s = syl_df.sort_values("t_on_s")
        if "used" in s.columns and s["used"].any():
            s = s[s["used"]]
        if len(s) > 0:
            t_on, src_on = float(s["t_on_s"].min()), "syllables"
            t_off, src_off = float(s["t_off_s"].max()), "syllables"

    # 2. spectrogram detection
    if (t_on is None or t_off is None) and t is not None and S_db is not None:
        det = detect_song_span(t, S_db)
        if det is not None:
            if t_on is None:
                t_on, src_on = det[0], "spectrogram detection"
            if t_off is None:
                t_off, src_off = det[1], "spectrogram detection"

    # 3. trial table
    if (t_on is None or t_off is None) and tr is not None and len(tr) > 0:
        stim_col = (
            "stim"
            if "stim" in tr.columns
            else ("alias" if "alias" in tr.columns else None)
        )
        sub = (
            tr[tr[stim_col].astype(str).str.lower().isin(stim_name_set(stim_key))]
            if stim_col is not None
            else tr
        )
        if len(sub) > 0:
            if t_on is None:
                for c_on in ("stim_on_s", "t_on_s", "onset_s"):
                    if c_on in sub.columns and sub[c_on].notna().any():
                        t_on, src_on = float(sub[c_on].median()), f"trials.{c_on}"
                        break
            if t_off is None:
                for c_off in ("stim_off_s", "t_off_s", "offset_s"):
                    if c_off in sub.columns and sub[c_off].notna().any():
                        t_off, src_off = float(sub[c_off].median()), f"trials.{c_off}"
                        break

    # 4. last resort
    if t_on is None or not np.isfinite(t_on):
        t_on, src_on = float(t_min_raw), "START OF FILE (fallback!)"

    print(
        f"  [{stim_key}] onset={t_on:.3f}s ({src_on}); "
        f"offset={'-' if t_off is None else f'{t_off:.3f}s'} ({src_off})",
        flush=True,
    )
    return float(t_on), (
        float(t_off) if t_off is not None and np.isfinite(t_off) else None
    )


def key_candidates(stim_key: str) -> list[str]:
    """All names under which a stimulus might be stored (aliases, display names)."""
    base = [stim_key, stim_key.lower(), stim_key.upper()]
    try:
        base += list(sett.resolve_stim_candidates(stim_key))
    except Exception:
        pass
    names = getattr(sett, "STIM_DISPLAY_NAMES", {}) or {}
    disp = names.get(stim_key, names.get(stim_key.lower()))
    if disp:
        base.append(disp)
        base += list(sett.resolve_stim_candidates(disp))
    base += [k for k, v in names.items() if v == stim_key]
    # "intro" <-> "intro rep" (settings.py renamed the stimulus)
    if stim_key.lower() in ("intro", "intro rep", "intro_rep"):
        base += ["intro", "intro rep", "intro_rep"]
    # also try the generic alias group the key belongs to
    for k, v in getattr(sett, "STIM_ALIASES", {}).items():
        vals = [v] if isinstance(v, str) else list(v)
        if stim_key == k or stim_key in vals:
            base += [k] + vals
    out = []
    for c in base:
        for variant in (c, c.lower(), c.upper()):
            if variant not in out:
                out.append(variant)
    return out


def load_stim_spec(rec_dir: Path, tr: pd.DataFrame, stim_key: str):
    """Returns (t_s, f_khz, S_db) for a stimulus or None."""
    cands = key_candidates(stim_key)

    wp = rec_dir / "syl_data" / "wavspec.npz"
    if getattr(sett, "SYL_SPEC_SOURCE", "wav") == "wav" and wp.exists():
        with np.load(wp) as z:
            for cand in cands:
                if f"{cand}__t" in z.files:
                    print(
                        f"  [{stim_key}] spectrogram from wavspec.npz ('{cand}')",
                        flush=True,
                    )
                    return (
                        np.asarray(z[f"{cand}__t"], dtype=float),
                        np.asarray(z[f"{cand}__f"], dtype=float),
                        np.asarray(z[f"{cand}__S"], dtype=float),
                    )
            print(
                f"  [{stim_key}] WARNING: no match in wavspec.npz. "
                f"Tried {cands}; available: {sorted({f.split('__')[0] for f in z.files})}",
                flush=True,
            )

    cp = rec_dir / "stim_cache.npz"
    if cp.exists():
        with np.load(cp) as z:
            for cand in cands:
                if f"{cand}__spec_t" in z.files:
                    print(
                        f"  [{stim_key}] spectrogram from stim_cache.npz ('{cand}')",
                        flush=True,
                    )
                    return (
                        np.asarray(z[f"{cand}__spec_t"], dtype=float),
                        np.asarray(z[f"{cand}__spec_f"], dtype=float),
                        np.asarray(z[f"{cand}__spec_S"], dtype=float),
                    )

    for col in ("wav_path", "stim_wav", "wav_file"):
        if col in tr.columns:
            stim_col = (
                "stim"
                if "stim" in tr.columns
                else ("alias" if "alias" in tr.columns else None)
            )
            sub = (
                tr[tr[stim_col].astype(str).str.lower().isin(stim_name_set(stim_key))]
                if stim_col is not None
                else tr
            )
            vals = (
                sub[col].dropna().astype(str).tolist()
                if len(sub)
                else tr[col].dropna().astype(str).tolist()
            )
            seen = set()
            for w in vals:
                if w in seen:
                    continue
                seen.add(w)
                p = Path(w)
                if not p.is_absolute():
                    p = rec_dir / p
                if p.exists():
                    sr, y = wavfile.read(p)
                    if np.issubdtype(y.dtype, np.integer):
                        y = y.astype(float) / float(np.iinfo(y.dtype).max)
                    else:
                        y = y.astype(float)
                    if y.ndim > 1:
                        y = y.mean(axis=1)
                    f, t, Sxx = spectrogram(
                        y, fs=sr, nperseg=SPEC_NPERSEG, noverlap=SPEC_NOVERLAP
                    )
                    S_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
                    print(
                        f"  [{stim_key}] spectrogram from raw wav ({p.name})",
                        flush=True,
                    )
                    return t, f / 1000.0, S_db

    return None


def _style_ticks(ax, axis: str = "both"):
    """Applies tick typography from figure_config to tick labels."""
    if axis in ("x", "both"):
        for lbl in ax.get_xticklabels():
            lbl.set_fontsize(fc.TICK_FONTSIZE)
            lbl.set_fontweight(fc.TICK_FONTWEIGHT)
            lbl.set_color("k")
    if axis in ("y", "both"):
        for lbl in ax.get_yticklabels():
            lbl.set_fontsize(fc.TICK_FONTSIZE)
            lbl.set_fontweight(fc.TICK_FONTWEIGHT)
            lbl.set_color("k")


def _choose_time_step(span_s: float) -> float:
    """Selects a clean major tick spacing in seconds for the time axis."""
    if span_s <= 2.5:
        return 0.5
    if span_s <= 6.0:
        return 1.0
    if span_s <= 12.0:
        return 2.0
    return 5.0


def draw_syllable_letters(
    ax_lbl,
    syl_df: pd.DataFrame,
    t_onset: float,
    xlo: float,
    xhi: float,
):
    """Draws onset-aligned syllable labels centered above each spectrogram."""
    ax_lbl.set_facecolor("w")
    ax_lbl.set_xlim(xlo, xhi)
    ax_lbl.set_ylim(0.0, 1.0)
    ax_lbl.set_yticks([])
    ax_lbl.set_xticks([])
    for spine in ax_lbl.spines.values():
        spine.set_visible(False)
    ax_lbl.tick_params(
        axis="both", which="both", length=0, labelbottom=False, labelleft=False
    )

    if syl_df is None or len(syl_df) == 0:
        return

    s = syl_df.sort_values("t_on_s").reset_index(drop=True)
    if "used" in s.columns and s["used"].any():
        s = s[s["used"]].reset_index(drop=True)

    for _, row in s.iterrows():
        t0 = float(row["t_on_s"]) - t_onset
        t1 = float(row["t_off_s"]) - t_onset
        lbl = str(row.get("label", "")).strip()
        if not lbl or t1 < xlo or t0 > xhi:
            continue
        mid = 0.5 * (max(t0, xlo) + min(t1, xhi))
        ax_lbl.text(
            mid,
            -0.14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=fc.TICK_FONTSIZE,
            fontweight=fc.TICK_FONTWEIGHT,
            color="k",
        )


def plot_rec_stimuli_onset_aligned(
    rec_nr: int,
    stim_entries: list[dict],
    base_out: Path,
):
    """
    Plots all available stimuli for a recording onset-aligned (t = 0) stacked
    vertically with fixed width FIG_WIDTH_IN and dynamic height.
    """
    valid_entries = [e for e in stim_entries if e["spec"] is not None]
    if not valid_entries:
        print(
            f"Warning: No spectrograms found for rec_{rec_nr} -> skipped.", flush=True
        )
        return

    t_prep0 = time.perf_counter()
    prepared = []
    all_t_rel = []
    all_S_finite = []

    for e in valid_entries:
        t_raw, f_raw, S_raw = e["spec"]
        t_raw = np.asarray(t_raw, dtype=float)
        f_raw = np.asarray(f_raw, dtype=float)
        S_raw = np.asarray(S_raw, dtype=float)

        f_mask = (f_raw >= SPEC_F_MIN_KHZ) & (f_raw <= SPEC_F_MAX_KHZ)
        if not np.any(f_mask):
            f_mask = np.ones_like(f_raw, dtype=bool)
        f_sub = f_raw[f_mask]
        S_sub = S_raw[f_mask, :]

        if S_sub.size == 0 or len(t_raw) < 2:
            continue

        t_on_raw, t_off_raw = get_stim_onset_offset(
            tr=e["tr"],
            syl_df=e["syl_df"],
            stim_key=e["resolved_stim"],
            t_min_raw=float(np.min(t_raw)),
            t_max_raw=float(np.max(t_raw)),
            t=t_raw,
            S_db=S_sub,
        )
        fin_all = S_sub[np.isfinite(S_sub)]
        if NORM_MODE == "max" and fin_all.size:
            S_sub = S_sub - np.max(fin_all)
        elif NORM_MODE == "noise" and fin_all.size:
            S_sub = S_sub - np.percentile(fin_all, NOISE_PCT)
        t_rel = t_raw - t_on_raw
        t_off_rel = (t_off_raw - t_on_raw) if t_off_raw is not None else None

        all_t_rel.extend([float(np.min(t_rel)), float(np.max(t_rel))])
        fin = S_sub[np.isfinite(S_sub)]
        if fin.size:
            all_S_finite.append(fin)

        prepared.append(
            dict(
                req_stim=e["req_stim"],
                resolved_stim=e["resolved_stim"],
                stim_color=e["stim_color"],
                syl_df=e["syl_df"],
                t_rel=t_rel,
                f_sub=f_sub,
                S_sub=S_sub,
                t_on_raw=t_on_raw,
                t_off_rel=t_off_rel,
            )
        )

    if not prepared:
        print(f"Warning: No valid spectrogram data for rec_{rec_nr}.", flush=True)
        return

    print(
        f"[rec_{rec_nr}] Prepared {len(prepared)} stimuli in {time.perf_counter() - t_prep0:.2f}s",
        flush=True,
    )

    floors = {
        it["resolved_stim"]: float(
            np.percentile(it["S_sub"][np.isfinite(it["S_sub"])], NOISE_PCT)
        )
        for it in prepared
    }
    print(
        "  noise floor (p%g) per stimulus: " % NOISE_PCT
        + ", ".join(f"{k}={v:.1f} dB" for k, v in floors.items()),
        flush=True,
    )
    if (
        NORM_MODE == "none"
        and max(floors.values()) - min(floors.values()) > NOISE_WARN_DB
    ):
        print(
            "  WARNING: noise floors differ by "
            f"{max(floors.values()) - min(floors.values()):.0f} dB -> stimuli come from "
            "different sources (wavspec.npz vs stim_cache.npz vs wav?). "
            "Check the '[stim] spectrogram from ...' lines above, or set NORM_MODE='noise'.",
            flush=True,
        )

    n_rows = len(prepared)
    fig_height_in = EXTRA_HEIGHT_IN + n_rows * ROW_HEIGHT_IN

    xlo = float(np.min(all_t_rel))
    xhi = float(np.max(all_t_rel))
    if all_S_finite:
        cat_S = np.concatenate(all_S_finite)
        vmin = float(np.percentile(cat_S, VMIN_PCT))
        vmax = float(np.percentile(cat_S, VMAX_PCT))
        if NORM_MODE == "max":
            vmax = min(vmax, 0.0)
        print(
            "  color range: "
            f"vmin={vmin:.1f} dB, vmax={vmax:.1f} dB; per-stimulus median: "
            + ", ".join(
                f"{it['resolved_stim']}={np.nanmedian(it['S_sub']):.1f}"
                for it in prepared
            ),
            flush=True,
        )
    else:
        vmin, vmax = -90.0, -10.0

    t_draw0 = time.perf_counter()
    fig = plt.figure(figsize=(FIG_WIDTH_IN, fig_height_in))
    fig.patch.set_facecolor("w")

    row_ratios = []
    for _ in range(n_rows):
        row_ratios.extend([0.07, 1.0])

    gs = GridSpec(
        2 * n_rows,
        2,
        figure=fig,
        height_ratios=row_ratios,
        width_ratios=[1.0, 0.022],
        hspace=0.12,
        wspace=0.018,
        left=0.14,
        right=0.92,
        top=0.96,
        bottom=max(0.08, 0.34 / fig_height_in),
    )

    spec_axes = []
    last_mesh = None

    for idx, item in enumerate(prepared):
        ax_lbl = fig.add_subplot(gs[2 * idx, 0])
        ax_spec = fig.add_subplot(gs[2 * idx + 1, 0], sharex=ax_lbl)

        ax_spec.set_facecolor("k")
        last_mesh = ax_spec.pcolormesh(
            item["t_rel"],
            item["f_sub"],
            item["S_sub"],
            shading="auto",
            cmap=SPEC_CMAP,
            vmin=vmin,
            vmax=vmax,
            zorder=2,
        )

        ax_spec.axvline(0.0, color="w", ls="--", lw=3, zorder=4)
        if item["t_off_rel"] is not None:
            ax_spec.axvline(item["t_off_rel"], color="w", ls="--", lw=3, zorder=4)

        ax_spec.set_xlim(xlo, xhi)
        ax_spec.set_ylim(float(item["f_sub"].min()), float(item["f_sub"].max()))
        ax_spec.set_yticks([2, 4, 6, 8])
        ax_spec.spines[["top", "right"]].set_visible(False)

        ax_spec.text(
            -0.022,
            0.5,
            sett.display_name(item["resolved_stim"]),
            transform=ax_spec.transAxes,
            ha="right",
            va="center",
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color=item["stim_color"],
        )

        if idx == n_rows - 1:
            ax_spec.set_xlabel(
                "Time [s]",
                fontsize=fc.LABEL_FONTSIZE,
                fontweight=fc.LABEL_FONTWEIGHT,
                color="k",
            )

        draw_syllable_letters(
            ax_lbl=ax_lbl,
            syl_df=item["syl_df"],
            t_onset=item["t_on_raw"],
            xlo=xlo,
            xhi=xhi,
        )
        spec_axes.append(ax_spec)

    ax_cbar = fig.add_subplot(gs[:, 1])
    if last_mesh is not None:
        cbar = fig.colorbar(last_mesh, cax=ax_cbar)
        cbar.set_label(
            {"max": "Power [dB re. max]", "noise": "Power [dB re. noise]"}.get(
                NORM_MODE, "Power [dB]"
            ),
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color="k",
        )
        cbar.ax.tick_params(
            axis="y",
            which="both",
            labelsize=fc.TICK_FONTSIZE,
            colors="k",
            width=1.2,
            length=4,
        )
        _style_ticks(cbar.ax, axis="y")

    fc.apply_figure_style(fig, spec_axes)
    fig.patch.set_facecolor("w")

    step_s = _choose_time_step(max(xhi - xlo, 0.1))
    bot_ax = spec_axes[-1]
    bot_ax.xaxis.set_visible(True)
    bot_ax.xaxis.set_major_locator(MultipleLocator(step_s))

    for idx, ax_s in enumerate(spec_axes):
        ax_s.set_yticks([2, 4, 6, 8])
        ax_s.tick_params(
            axis="y",
            which="both",
            left=True,
            labelleft=True,
            labelsize=fc.TICK_FONTSIZE,
            colors="k",
            width=1.2,
            length=4,
        )
        _style_ticks(ax_s, axis="y")

        if idx < n_rows - 1:
            ax_s.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        else:
            ax_s.tick_params(
                axis="x",
                which="major",
                bottom=True,
                labelbottom=True,
                labelsize=fc.TICK_FONTSIZE,
                colors="k",
                width=1.2,
                length=4,
            )
            _style_ticks(ax_s, axis="x")

    if spec_axes:
        x0 = spec_axes[0].get_position().x0
        y_top = spec_axes[0].get_position().y1
        y_bot = spec_axes[-1].get_position().y0
        y_mid = 0.5 * (y_top + y_bot)

        fig.text(
            x0 - 0.088,
            y_mid,
            "Freq [kHz]",
            ha="center",
            va="center",
            rotation=90,
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color="k",
        )

    print(
        f"[rec_{rec_nr}] Figure drawn in {time.perf_counter() - t_draw0:.2f}s; saving PNG & PDF...",
        flush=True,
    )
    t_save0 = time.perf_counter()
    fc.save_figure_both(fig, base_out, dpi=DPI)
    plt.close(fig)
    print(
        f"[rec_{rec_nr}] Saved PNG & PDF in {time.perf_counter() - t_save0:.2f}s",
        flush=True,
    )


# ==================================================
# 3. MAIN PIPELINE
# ==================================================
def run_spectrograms(recs=RECS, stim_keys=STIM_KEYS, out_dir: Path = OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rec_nr in recs:
        t_rec0 = time.perf_counter()
        print(f"=== Processing rec_{rec_nr} ===", flush=True)
        rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
        tr_path = rec_dir / "trials.csv"
        if not tr_path.exists():
            print(f"Warning: {tr_path} not found -> rec_{rec_nr} skipped.", flush=True)
            continue

        tr = pd.read_csv(tr_path)
        stim_colors = sett.build_stim_colors(tr)
        syl_all = sa.load_syllables(rec_dir)

        avail_stims = []
        if len(syl_all) > 0 and "stim" in syl_all.columns:
            avail_stims.extend(syl_all["stim"].dropna().astype(str).unique().tolist())
        for col in ("stim", "alias"):
            if col in tr.columns:
                avail_stims.extend(tr[col].dropna().astype(str).unique().tolist())

        stim_entries = []
        for req_stim in stim_keys:
            resolved_stim = resolve_stim_key(req_stim, avail_stims)
            stim_color = stim_colors.get(
                resolved_stim,
                stim_colors.get(req_stim, getattr(sett, "violett", "#4A4A4A")),
            )
            print(f"  [{req_stim}] resolved to '{resolved_stim}'", flush=True)
            spec_tuple = load_stim_spec(rec_dir, tr, resolved_stim)

            if len(syl_all) > 0 and "stim" in syl_all.columns:
                syl_sub = syl_all[
                    syl_all["stim"]
                    .astype(str)
                    .str.lower()
                    .isin(stim_name_set(resolved_stim))
                ]
                if syl_sub.empty:
                    print(
                        f"  [{req_stim}] WARNING: no syllables found for "
                        f"'{resolved_stim}'. stims in syllable table: "
                        f"{sorted(syl_all['stim'].dropna().astype(str).unique())}",
                        flush=True,
                    )
            else:
                syl_sub = pd.DataFrame()

            stim_entries.append(
                dict(
                    req_stim=req_stim,
                    resolved_stim=resolved_stim,
                    stim_color=stim_color,
                    spec=spec_tuple,
                    syl_df=syl_sub,
                    tr=tr,
                )
            )

        base_out = out_dir / f"rec_{rec_nr}_stimuli"
        plot_rec_stimuli_onset_aligned(
            rec_nr=rec_nr,
            stim_entries=stim_entries,
            base_out=base_out,
        )
        print(
            f"=== Finished rec_{rec_nr} in {time.perf_counter() - t_rec0:.2f}s ===",
            flush=True,
        )


if __name__ == "__main__":
    run_spectrograms()
