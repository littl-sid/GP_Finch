"""
plot_stim_specs.py:
Plots onset-aligned (t = 0) stimulus spectrograms in stacked rows
using settings from settings.py, stim_audio.py, and figure_config.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

import figure_config as fc
import settings as sett
import stim_audio as sa

RECS = (5, 3)
STIM_KEYS = ("BOS", "rBOS", "deletion", "intro rep")
OUT_DIR = sett.OUTPUT_DIR / "stim_specs"

FIG_WIDTH_IN = fc.FIG_WIDTH_IN
ROW_HEIGHT_IN = 2.60
EXTRA_HEIGHT_IN = 1.00

SPEC_CMAP = getattr(sett, "SPEC_CMAP", "magma")
SPEC_F_MIN_KHZ = float(getattr(sett, "SPEC_F_MIN_HZ", 500.0)) / 1000.0
SPEC_F_MAX_KHZ = float(getattr(sett, "SPEC_F_MAX_HZ", 8500.0)) / 1000.0
DPI = 200
PDF = False


def _load_spec(rec_dir: Path, key: str):
    wp = rec_dir / "syl_data" / "wavspec.npz"
    if getattr(sett, "SYL_SPEC_SOURCE", "wav") == "wav" and wp.exists():
        with np.load(wp) as z:
            for cand in (key, key.lower(), key.upper()):
                if f"{cand}__t" in z.files:
                    return z[f"{cand}__t"], z[f"{cand}__f"], z[f"{cand}__S"]

    cp = rec_dir / "stim_cache.npz"
    if cp.exists():
        with np.load(cp) as z:
            for cand in (key, key.lower(), key.upper()):
                if f"{cand}__spec_t" in z.files:
                    return (
                        z[f"{cand}__spec_t"],
                        z[f"{cand}__spec_f"],
                        z[f"{cand}__spec_S"],
                    )
    return None


def _get_t0_and_offset(
    tr: pd.DataFrame, syl_sub: pd.DataFrame, key: str, fallback_t0: float
) -> tuple[float, float | None]:
    t0 = None
    t_off = None

    if syl_sub is not None and len(syl_sub) > 0 and "t_on_s" in syl_sub.columns:
        s = (
            syl_sub[syl_sub["used"]]
            if "used" in syl_sub.columns and syl_sub["used"].any()
            else syl_sub
        )
        on_vals = s["t_on_s"].to_numpy(dtype=float)
        on_vals = on_vals[np.isfinite(on_vals)]
        if len(on_vals) > 0:
            t0 = float(np.min(on_vals))
        if "t_off_s" in s.columns:
            off_vals = s["t_off_s"].to_numpy(dtype=float)
            off_vals = off_vals[np.isfinite(off_vals)]
            if len(off_vals) > 0:
                t_off = float(np.max(off_vals))

    sub = (
        sett.match_trials_for_stim(tr, key)
        if tr is not None and len(tr) > 0
        else pd.DataFrame()
    )
    if (
        t0 is None
        and len(sub) > 0
        and "onset_s" in sub.columns
        and sub["onset_s"].notna().any()
    ):
        t0 = float(sub["onset_s"].median())
    if t0 is None or not np.isfinite(t0):
        t0 = float(fallback_t0)

    if t_off is None and len(sub) > 0:
        if "offset_s" in sub.columns and sub["offset_s"].notna().any():
            t_off = float(sub["offset_s"].median())
        elif "stim_dur_s" in sub.columns and sub["stim_dur_s"].notna().any():
            base_on = (
                float(sub["onset_s"].median())
                if "onset_s" in sub.columns and sub["onset_s"].notna().any()
                else t0
            )
            t_off = base_on + float(sub["stim_dur_s"].median())

    return t0, (float(t_off) if t_off is not None and np.isfinite(t_off) else None)


def _save_fig(fig, base_path: Path) -> None:
    exts = (".png", ".pdf") if PDF else (".png",)
    try:
        fc.save_figure_both(fig, base_path, dpi=DPI, exts=exts)
    except TypeError:
        stem = Path(base_path).with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
        if PDF:
            fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def plot_rec(rec_nr: int, out_dir: Path = OUT_DIR):
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    tr_path = rec_dir / "trials.csv"
    if not tr_path.exists():
        return

    tr = pd.read_csv(tr_path)
    stim_colors = sett.build_stim_colors(tr)
    syl_all = sa.load_syllables(rec_dir)

    rows = []
    all_S = []
    for key in STIM_KEYS:
        spec = _load_spec(rec_dir, key)
        if spec is None:
            continue
        t, f, S = [np.asarray(a, dtype=float) for a in spec]
        fm = (f >= SPEC_F_MIN_KHZ) & (f <= SPEC_F_MAX_KHZ)
        f_sub = f[fm]
        S_sub = S[fm, :]

        syl_sub = (
            syl_all[syl_all["stim"].astype(str) == key].copy()
            if len(syl_all) > 0 and "stim" in syl_all.columns
            else pd.DataFrame()
        )
        t0, t_off = _get_t0_and_offset(tr, syl_sub, key, float(np.min(t)))
        t_rel = t - t0
        t_off_rel = (t_off - t0) if t_off is not None else None

        fin = S_sub[np.isfinite(S_sub)]
        if fin.size:
            all_S.append(fin)

        rows.append(
            dict(
                key=key,
                color=stim_colors.get(key, "k"),
                t_rel=t_rel,
                f_sub=f_sub,
                S_sub=S_sub,
                syl_sub=syl_sub,
                t0=t0,
                t_off_rel=t_off_rel,
            )
        )

    if not rows:
        return

    vmin, vmax = np.percentile(np.concatenate(all_S), [10, 99.5])
    xlo = min(float(np.min(r["t_rel"])) for r in rows)
    xhi = max(float(np.max(r["t_rel"])) for r in rows)

    n_rows = len(rows)
    fig = plt.figure(figsize=(FIG_WIDTH_IN, EXTRA_HEIGHT_IN + n_rows * ROW_HEIGHT_IN))
    fig.patch.set_facecolor("w")

    gs = GridSpec(
        n_rows,
        2,
        figure=fig,
        width_ratios=[1.0, 0.022],
        hspace=0.22,
        wspace=0.02,
        left=0.14,
        right=0.92,
        top=0.95,
        bottom=0.09,
    )

    axes = []
    mesh = None
    for i, r in enumerate(rows):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        ax.set_facecolor(plt.get_cmap(SPEC_CMAP)(0.0))
        mesh = ax.pcolormesh(
            r["t_rel"],
            r["f_sub"],
            r["S_sub"],
            shading="auto",
            cmap=SPEC_CMAP,
            vmin=vmin,
            vmax=vmax,
        )
        ax.axvline(0.0, color="w", ls="--", lw=2)
        if r["t_off_rel"] is not None:
            ax.axvline(r["t_off_rel"], color="w", ls="--", lw=2)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(SPEC_F_MIN_KHZ, SPEC_F_MAX_KHZ)
        ax.set_yticks([2, 4, 6, 8])
        ax.spines[["top", "right"]].set_visible(False)

        ax.text(
            -0.02,
            0.5,
            sett.display_name(r["key"]),
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=fc.LABEL_FONTSIZE,
            fontweight=fc.LABEL_FONTWEIGHT,
            color=r["color"],
        )

        if len(r["syl_sub"]) > 0:
            s_u = (
                r["syl_sub"][r["syl_sub"]["used"]]
                if "used" in r["syl_sub"].columns
                else r["syl_sub"]
            )
            for _, row in s_u.iterrows():
                mid = 0.5 * (float(row["t_on_s"]) + float(row["t_off_s"])) - r["t0"]
                ax.text(
                    mid,
                    1.02,
                    str(row["label"]),
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=fc.TICK_FONTSIZE,
                    fontweight=fc.TICK_FONTWEIGHT,
                    color="k",
                )

        if i < n_rows - 1:
            ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        else:
            ax.set_xlabel("Time [s]")
            ax.xaxis.set_major_locator(MultipleLocator(1.0))

        axes.append(ax)

    if mesh is not None:
        cbar = fig.colorbar(mesh, cax=fig.add_subplot(gs[:, 1]))
        cbar.set_label("Power [dB]")

    fc.apply_figure_style(fig, axes, supy_text="Freq [kHz]")
    _save_fig(fig, Path(out_dir) / f"rec_{rec_nr}_stimuli")
    plt.close(fig)


if __name__ == "__main__":
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    for rec in RECS:
        plot_rec(rec)
