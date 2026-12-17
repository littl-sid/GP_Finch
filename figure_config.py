"""
figure_config.py: Central layout dimensions, export helpers (PNG + PDF),
and unified figure styling. Font sizes are defined here and applied across
all plots and settings.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors

# ==================================================
# LAYOUT & MARGINS
# ==================================================
FIG_WIDTH_IN = 20.0
SHARED_LEFT = 0.095
SHARED_RIGHT = 0.965
SHARED_WSPACE = 0.02
SHARED_CBAR_RATIO = 0.02
YLABEL_FIG_X = 0.015

# ==================================================
# FONT SIZES (SINGLE SOURCE OF TRUTH)
# ==================================================
BASE_FONT_SIZE = 22.0
TITLE_SCALE = 1.2
LABEL_SCALE = 1.0
TICK_SCALE = 0.88
LEGEND_SCALE = 0.8
TEXT_SCALE = 0.6

TICK_FONTSIZE = BASE_FONT_SIZE * TICK_SCALE
TICK_FONTWEIGHT = "bold"

LABEL_FONTSIZE = BASE_FONT_SIZE * LABEL_SCALE
LABEL_FONTWEIGHT = "bold"

TITLE_FONTSIZE = BASE_FONT_SIZE * TITLE_SCALE
TITLE_FONTWEIGHT = "bold"

LEGEND_FONTSIZE = BASE_FONT_SIZE * LEGEND_SCALE
LEGEND_FONTWEIGHT = "normal"

TEXT_FONTSIZE = BASE_FONT_SIZE * TEXT_SCALE
TEXT_FONTWEIGHT = "bold"

# ==================================================
# COLORS & ALPHAS
# ==================================================
SPIKE_COLOR = "#000000"
STIM_HIGHLIGHT_ALPHA = 0.11
PAST_GRAY_COLOR = "#D0D5DD"


# ==================================================
# PATH & EXPORT HELPERS
# ==================================================
def rec_fig_dir(rec: int | str, subdir: str | None = None) -> Path:
    """Returns <OUTPUT_DIR>/rec_<rec>[/<subdir>] and creates the folder."""
    import settings as sett

    base = sett.rec_output_dir(rec)
    out = base / subdir if subdir else base
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_figure_both(
    fig,
    base_path: Path | str,
    dpi: int = 200,
    exts: tuple[str, ...] = (".png", ".pdf"),
) -> list[Path]:
    """Saves a figure with tight whitespace margins as PNG and PDF."""
    stem = Path(base_path).with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in exts:
        target = stem.with_suffix(ext)
        fig.savefig(
            target,
            dpi=dpi,
            facecolor="w",
            edgecolor="w",
            bbox_inches="tight",
        )
        print(f"Saved: {target}")
        saved.append(target)
    return saved


# ==================================================
# STYLING HELPERS
# ==================================================
def contrast_text_color(rgb_or_hex) -> str:
    r, g, b, _ = mcolors.to_rgba(rgb_or_hex)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#111111" if lum > 0.55 else "#FFFFFF"


def style_legend(
    legend, fontsize: float = LEGEND_FONTSIZE, fontweight: str = LEGEND_FONTWEIGHT
):
    if legend is None:
        return
    for txt in legend.get_texts():
        txt.set_fontsize(fontsize)
        txt.set_fontweight(fontweight)


def apply_figure_style(
    fig,
    axes,
    supx_text: str | None = None,
    supy_text: str | None = None,
    supx_y: float = 0.02,
    supy_x: float = 0.015,
):
    for ax in axes:
        if ax is None:
            continue
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=TICK_FONTSIZE,
            colors="k",
            width=1.1,
        )
        for lbl in ax.get_xticklabels():
            lbl.set_fontsize(TICK_FONTSIZE)
            lbl.set_fontweight(TICK_FONTWEIGHT)
            if not getattr(lbl, "_keep_colored_stim", False):
                lbl.set_color("k")
        for lbl in ax.get_yticklabels():
            lbl.set_fontsize(TICK_FONTSIZE)
            lbl.set_fontweight(TICK_FONTWEIGHT)
            if not getattr(lbl, "_keep_colored_stim", False):
                lbl.set_color("k")

        if ax.xaxis.label.get_text():
            ax.set_xlabel(
                ax.xaxis.label.get_text(),
                fontsize=LABEL_FONTSIZE,
                fontweight=LABEL_FONTWEIGHT,
                color="k",
            )
        if ax.yaxis.label.get_text():
            ax.set_ylabel(
                ax.yaxis.label.get_text(),
                fontsize=LABEL_FONTSIZE,
                fontweight=LABEL_FONTWEIGHT,
                color="k",
            )
        if ax.get_title():
            ax.set_title(
                ax.get_title(),
                fontsize=TITLE_FONTSIZE,
                fontweight=TITLE_FONTWEIGHT,
                color="k",
            )

    if supx_text is not None:
        fig.supxlabel(
            supx_text,
            y=supx_y,
            fontsize=LABEL_FONTSIZE,
            fontweight=LABEL_FONTWEIGHT,
            color="k",
        )
    if supy_text is not None:
        fig.supylabel(
            supy_text,
            x=supy_x,
            fontsize=LABEL_FONTSIZE,
            fontweight=LABEL_FONTWEIGHT,
            color="k",
        )
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_fontsize(TITLE_FONTSIZE)
        fig._suptitle.set_fontweight(TITLE_FONTWEIGHT)
