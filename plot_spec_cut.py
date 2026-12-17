"""
plot_bos_cut_spec.py:
Erzeugt ein zugeschnittenes Spektrogramm (standardmäßig BOS für Recording 1),
das am Song-Onset (t = 0 s in Neuralzeit) startet und kurz hinter dem ersten
Vorkommen des Labels 'w' stoppt.

Speichert unter:
  <the_results>/stim_specs/rec<X>_<STIM>_cutted_spec.{png,pdf}

Nutzt settings.py, figure_config.py und stim_audio.py.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# KONFIGURATION
# ==================================================
REC = 1
STIM_KEY = "BOS"
STOP_LABEL = "w"
STOP_OCCURRENCE = 1  # 1 = erstes 'w'
START_AT_ONSET_S = 0.0  # Song-Onset in Neuralzeit (rel. onset_s)
POST_STOP_PAD_S = 0.02  # kleiner Nachlauf hinter dem Offset des ersten 'w' [s]
SHOW_SYL_LABELS = True
SHOW_STOP_LINE = True
DPI = getattr(sett, "DPI", getattr(fc, "DPI", 200))


def _stim_specs_out_dir() -> Path:
    """Zielordner <the_results>/specs."""
    base_out = getattr(sett, "OUTPUT_DIR", None)
    if base_out is not None:
        p = Path(base_out)
        if p.name == "the_results":
            return p / "stim_specs"
        return p.parent / "the_results" / "stim_specs"
    base_res = getattr(sett, "BASE_RESULTS_DIR", None)
    if base_res is not None:
        return Path(base_res).parent / "the_results" / "stim_specs"
    return Path("the_results") / "stim_specs"


def _save_png_and_pdf(fig, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    stem = base_path.with_suffix("")
    if hasattr(fc, "save_figure_both"):
        try:
            fc.save_figure_both(fig, stem, dpi=DPI)
            if not stem.with_suffix(".png").exists():
                fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
            if not stem.with_suffix(".pdf").exists():
                fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            return
        except TypeError:
            pass
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def _load_spectrogram(rec_dir: Path, tr: pd.DataFrame, key: str):
    """Lädt Spektrogramm (t in Neuralzeit [s], f [kHz], S [dB]) aus wavspec.npz,
    stim_cache.npz oder notfalls direkt aus WAV/not.mat."""
    wp = rec_dir / "syl_data" / "wavspec.npz"
    if getattr(sett, "SYL_SPEC_SOURCE", "wav") == "wav" and wp.exists():
        with np.load(wp) as z:
            if f"{key}__t" in z.files:
                return z[f"{key}__t"], z[f"{key}__f"], z[f"{key}__S"]

    cp = rec_dir / "stim_cache.npz"
    if cp.exists():
        with np.load(cp) as z:
            if f"{key}__spec_t" in z.files:
                return z[f"{key}__spec_t"], z[f"{key}__spec_f"], z[f"{key}__spec_S"]

    xlo, xhi = sett.rec_window(tr)
    cache = sa.get_stim_cache(rec_dir, tr, [key], xlo, xhi, recompute=False)
    entry = cache.get(key)
    if entry is not None:
        return entry["spec_t"], entry["spec_f"], entry["spec_S"]
    return None


def _get_stop_time_s(
    rec_dir: Path, tr: pd.DataFrame, key: str, stop_label: str, occ: int
):
    """Bestimmt den Offset-Zeitpunkt [s, Neuralzeit] des `occ`-ten Vorkommens von `stop_label`."""
    syl = sa.load_syllables(rec_dir, key)
    if len(syl) == 0:
        xlo, xhi = sett.rec_window(tr)
        cache = sa.get_stim_cache(rec_dir, tr, [key], xlo, xhi, recompute=False)
        syl, _, _ = sa.build_syllables(tr, key, cache.get(key))
    if syl is None or len(syl) == 0:
        raise RuntimeError(
            f"Keine Silbendaten für Stimulus '{key}' in {rec_dir} gefunden."
        )

    s_used = syl[syl["used"]].sort_values("t_on_s").reset_index(drop=True)
    matches = s_used[s_used["label"].astype(str) == str(stop_label)]
    if len(matches) < occ:
        avail = "".join(s_used["label"].astype(str).tolist())
        raise ValueError(
            f"Label '{stop_label}' (Vorkommen #{occ}) in '{key}' nicht gefunden. "
            f"Vorhandene Labels: '{avail}'"
        )

    target_row = matches.iloc[occ - 1]
    stop_t = float(target_row["t_off_s"]) + float(POST_STOP_PAD_S)
    return stop_t, s_used, float(target_row["t_on_s"]), float(target_row["t_off_s"])


def plot_cut_spectrogram(
    rec: int = REC,
    key: str = STIM_KEY,
    stop_label: str = STOP_LABEL,
    occ: int = STOP_OCCURRENCE,
) -> Path:
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec}"
    tr_path = rec_dir / "trials.csv"
    if not tr_path.exists():
        raise FileNotFoundError(f"trials.csv nicht gefunden: {tr_path}")
    tr = pd.read_csv(tr_path)

    spec = _load_spectrogram(rec_dir, tr, key)
    if spec is None:
        raise RuntimeError(f"Kein Spektrogramm für rec={rec}, stim='{key}' verfügbar.")

    t, f, S = spec
    t0 = float(START_AT_ONSET_S)
    t1, syl_df, w_on, w_off = _get_stop_time_s(rec_dir, tr, key, stop_label, occ)
    if t1 <= t0:
        raise ValueError(f"Ungültiges Zeitfenster: t0={t0:.3f} s >= t1={t1:.3f} s")

    mask = (t >= t0) & (t <= t1)
    if np.sum(mask) < 2:
        mask = (t >= t0 - 0.02) & (t <= t1 + 0.02)

    t_cut = t[mask]
    S_cut = S[:, mask]

    vmin = float(np.percentile(S_cut, 10))
    vmax = float(np.percentile(S_cut, 99.5))

    fig_w = getattr(fc, "FIG_WIDTH_IN", 8.0)
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, 3.8))

    pcm = ax.pcolormesh(
        t_cut,
        f,
        S_cut,
        shading="auto",
        cmap=sett.SPEC_CMAP,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_facecolor(plt.get_cmap(sett.SPEC_CMAP)(0.0))
    ax.set_xlim(t0, t1)
    ax.set_ylim(sett.SPEC_F_MIN_HZ / 1000.0, sett.SPEC_F_MAX_HZ / 1000.0)

    if SHOW_SYL_LABELS and syl_df is not None and len(syl_df) > 0:
        in_win = syl_df[(syl_df["t_off_s"] >= t0) & (syl_df["t_on_s"] <= t1)]
        sa.draw_syllable_labels(ax, in_win, t0, t1)

    # if SHOW_STOP_LINE:
    #     ax.axvline(
    #         w_off,
    #         color="w",
    #         ls=getattr(fc, "SYL_LINE_LS", "--"),
    #         lw=getattr(fc, "SYL_LINE_LW", 1.0),
    #         alpha=0.85,
    #     )

    ax.set_xlabel(
        "Time rel. Onset [s]",
        fontsize=fc.LABEL_FONTSIZE,
        fontweight=fc.LABEL_FONTWEIGHT,
    )
    ax.set_ylabel(
        "Freq [kHz]", fontsize=fc.LABEL_FONTSIZE, fontweight=fc.LABEL_FONTWEIGHT
    )
    # ax.set_title(
    #     f"Rec {rec} | {sett.display_name(key)} (onset -> after #{occ} '{stop_label}')",
    #     fontsize=fc.TITLE_FONTSIZE,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    # )

    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label("Power [dB]", fontsize=fc.LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=fc.TICK_FONTSIZE)

    fc.apply_figure_style(fig, [ax])

    safe_key = str(key).replace(" ", "_")
    out_base = _stim_specs_out_dir() / f"rec{rec}_{safe_key}_cutted_spec"
    _save_png_and_pdf(fig, out_base)
    plt.close(fig)

    print(
        f"Saved cutted spectrogram [{t0:.3f} s .. {t1:.3f} s, '{stop_label}' #{occ} "
        f"on={w_on:.3f}s off={w_off:.3f}s] -> {out_base.with_suffix('.png')} & .pdf"
    )
    return out_base


if __name__ == "__main__":
    plot_cut_spectrogram(REC, STIM_KEY, STOP_LABEL, STOP_OCCURRENCE)
