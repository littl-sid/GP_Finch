"""
plot_syl.py:
Standalone script that generates both syllable-zoom figures in a single pass:
  1. Single syllables per chunk (g1, e1, g2, e2, ...) -> rec<rec>_unit_<u>_<stim>_<labels>.{png,pdf}
  2. Consecutive syllable pairs per chunk as a unified panel without a gap,
     with each sub-label (g1, e1, ...) aligned directly above [on, off] of its syllable
     -> rec<rec>_unit_<u>_<stim>_<labels>_pairs.{png,pdf}

Uses settings.py and figure_config.py and saves both PNG and PDF
in the target folder <OUTPUT_DIR>/syls (or the_results/syls).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import figure_config as fc
import settings as sett
import stim_audio as sa

# ==================================================
# WHAT TO PLOT  (one dict = one set of figures)
# ==================================================
TARGETS = [
    dict(rec=3, unit=11, stim="BOS", labels="ge"),
    # dict(rec=3, unit=12, stim="BOS", labels="ge"),
    # dict(rec=5, unit=2, stim="deletion", labels="kl"),
]

# ==================================================
# LOOK (from settings / figure_config where available)
# ==================================================
PAD_PRE_S = getattr(sett, "SYL_PAD_PRE_S", 0.04)
PAD_POST_S = getattr(sett, "SYL_PAD_POST_S", 0.04)
BIN_S = getattr(sett, "SYL_BIN_S", getattr(sett, "BIN_S", 0.007))
SMOOTH_S = getattr(sett, "SYL_SMOOTH_S", getattr(sett, "SMOOTH_S", 0.007))

SYL_COUNT = False  # False = restart count at 1 per chunk/meta-repeat; True = global count across the stimulus
MAX_GAP_S = getattr(sett, "SYL_MAX_GAP_S", None)
MAX_COLS = getattr(sett, "SYL_MAX_COLS", 14)
SPIKE_COLOR = getattr(fc, "SPIKE_COLOR", "k")
SYL_LINE_LS = getattr(fc, "SYL_LINE_LS", "--")
SYL_LINE_LW = getattr(fc, "SYL_LINE_LW", 0.9)
FIG_W = getattr(fc, "WIDE_FIG_WIDTH_IN", getattr(fc, "FIG_WIDTH_IN", 20.0))
DPI = getattr(sett, "DPI", getattr(fc, "DPI", 200))


def _syls_output_dir() -> Path:
    """Returns <OUTPUT_DIR>/syls (defaulting to <BASE_RESULTS_DIR.parent>/the_results/syls)."""
    base_out = getattr(sett, "OUTPUT_DIR", None)
    if base_out is not None:
        return Path(base_out) / "syls"
    base_res = getattr(sett, "BASE_RESULTS_DIR", None)
    if base_res is not None:
        return Path(base_res).parent / "the_results" / "syls"
    return Path("the_results") / "syls"


def _save_png_and_pdf(fig, base_path: Path) -> None:
    """Saves `fig` as both `.png` and `.pdf` in `base_path.parent`."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    stem = base_path.with_suffix("")
    if hasattr(fc, "save_figure_both"):
        try:
            fc.save_figure_both(fig, stem, dpi=DPI)
            if not stem.with_suffix(".png").exists():
                fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
            if not stem.with_suffix(".pdf").exists():
                fig.savefig(stem.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
            return
        except TypeError:
            pass
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")


# ==================================================
# HELPERS
# ==================================================
def spec_of(rec_dir: Path, key: str):
    """(times in neural time, freqs kHz, dB) of the stimulus."""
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
    return None


def find_unit(units, wanted):
    for u in units:
        if str(u) == str(wanted):
            return u
    raise KeyError(f"unit {wanted} not found, available: {list(units)}")


def _format_local_syl_names(labels_series: pd.Series) -> list[str]:
    """Assigns syllable names like 'g1', 'e1', 'g2', ... starting fresh at 1 for a single chunk."""
    counts: dict[str, int] = {}
    out: list[str] = []
    for raw in labels_series.astype(str):
        counts[raw] = counts.get(raw, 0) + 1
        out.append(f"{raw}{counts[raw]}")
    return out


def _build_syl_markers_ms(c: dict) -> list[float]:
    """All actual onset and offset timestamps (in ms rel. panel onset c['on'])."""
    panel_on = float(c["on"])
    sub_items = c.get("sub_items") or [dict(name=c["name"], on=c["on"], off=c["off"])]
    markers_ms = []
    for sub in sub_items:
        markers_ms.append((float(sub["on"]) - panel_on) * 1000.0)
        markers_ms.append((float(sub["off"]) - panel_on) * 1000.0)
    deduped = []
    for m in markers_ms:
        if not any(abs(m - prev) < 1e-6 for prev in deduped):
            deduped.append(m)
    return deduped


def make_single_chunks(syl_all: pd.DataFrame, labels: str):
    """Individual selected syllables grouped into chunks of immediately consecutive syllables."""
    s = syl_all.sort_values("t_on_s").reset_index(drop=True)
    global_names = list(sa.syl_names(s["label"]))
    sel = s["label"].isin(list(labels))
    chunks, cur, prev_pos, prev_off = [], [], None, None
    for pos in np.flatnonzero(sel):
        row = s.iloc[pos]
        new = prev_pos is not None and (
            pos != prev_pos + 1
            or (MAX_GAP_S is not None and row["t_on_s"] - prev_off > MAX_GAP_S)
        )
        if new:
            chunks.append(cur)
            cur = []
        t0, t1 = float(row["t_on_s"]), float(row["t_off_s"])
        cur.append(
            dict(
                name=global_names[pos],
                label=str(row["label"]),
                on=t0,
                off=t1,
                sub_items=[dict(name=global_names[pos], on=t0, off=t1)],
            )
        )
        prev_pos, prev_off = pos, t1
    if cur:
        chunks.append(cur)

    if not SYL_COUNT:
        for ch in chunks:
            local_names = _format_local_syl_names(
                pd.Series([item["label"] for item in ch])
            )
            for item, lname in zip(ch, local_names):
                item["name"] = lname
                item["sub_items"] = [dict(name=lname, on=item["on"], off=item["off"])]

    return chunks


def make_pair_chunks(syl_all: pd.DataFrame, labels: str):
    """
    Immediately consecutive pairs from `labels` (e.g., 'g' directly followed by 'e'),
    as a single contiguous panel (no gap), keeping the exact [on, off] boundaries
    of each sub-syllable for label placement and markers.
    """
    if len(labels) < 2 or syl_all is None or len(syl_all) < 2:
        return []

    s = syl_all.sort_values("t_on_s").reset_index(drop=True)
    global_names = list(sa.syl_names(s["label"]))
    seq = list(labels)
    k = len(seq)

    pairs = []
    pair_idx = 0
    for pos in range(len(s) - k + 1):
        window = s.iloc[pos : pos + k]
        if list(window["label"].astype(str)) == seq:
            pair_idx += 1
            first_row = window.iloc[0]
            last_row = window.iloc[-1]
            t_on = float(first_row["t_on_s"])
            t_off = float(last_row["t_off_s"])

            sub_items = [
                dict(
                    label=str(wrow["label"]),
                    name=global_names[idx],
                    on=float(wrow["t_on_s"]),
                    off=float(wrow["t_off_s"]),
                )
                for idx, (_, wrow) in enumerate(window.iterrows(), start=pos)
            ]

            pairs.append(
                dict(
                    start_pos=pos,
                    end_pos=pos + k - 1,
                    pair_no=pair_idx,
                    name=" ".join(item["name"] for item in sub_items),
                    label=labels,
                    on=t_on,
                    off=t_off,
                    sub_items=sub_items,
                )
            )

    chunks, cur, prev_end, prev_off = [], [], None, None
    for p in pairs:
        is_new_chunk = prev_end is not None and (
            p["start_pos"] != prev_end + 1
            or (MAX_GAP_S is not None and p["on"] - prev_off > MAX_GAP_S)
        )
        if is_new_chunk:
            chunks.append(cur)
            cur = []
        cur.append(p)
        prev_end = p["end_pos"]
        prev_off = p["off"]
    if cur:
        chunks.append(cur)

    if not SYL_COUNT:
        for ch in chunks:
            flat_sub_labels = pd.Series(
                [sub["label"] for p in ch for sub in p["sub_items"]]
            )
            local_sub_names = _format_local_syl_names(flat_sub_labels)
            cursor = 0
            for p in ch:
                for sub in p["sub_items"]:
                    sub["name"] = local_sub_names[cursor]
                    cursor += 1
                p["name"] = " ".join(sub["name"] for sub in p["sub_items"])

    return chunks


def window_data(tr_k: pd.DataFrame, spikes: dict, on: float, off: float):
    """Spikes (rel. window onset) and PSTH across all usable trials."""
    lo_w, hi_w = on - PAD_PRE_S, off + PAD_POST_S
    dur = off - on
    edges = np.arange(-PAD_PRE_S, dur + PAD_POST_S + BIN_S / 2, BIN_S)
    rel, rates, n_bad = [], [], 0

    for _, r in tr_k.iterrows():
        lo = sett.EDGE_S - r["onset_s"]
        hi = r["duration_s"] - r["onset_s"] - sett.EDGE_S
        if lo_w < lo or hi_w > hi:
            n_bad += 1
            continue
        t = spikes.get(int(r["trial"]), np.empty(0)) - on
        t = t[(t >= -PAD_PRE_S) & (t <= dur + PAD_POST_S)]
        rel.append(t)
        h = np.histogram(t, edges)[0] / BIN_S
        rates.append(gaussian_filter1d(h, SMOOTH_S / BIN_S) if SMOOTH_S > 0 else h)

    H = np.array(rates) if rates else np.zeros((0, len(edges) - 1))
    m = H.mean(0) if len(H) else np.zeros(len(edges) - 1)
    se = H.std(0, ddof=1) / np.sqrt(len(H)) if len(H) > 1 else np.zeros_like(m)
    return dict(rel=rel, edges=edges, mean=m, sem=se, n_bad=n_bad)


def _draw_aligned_syllable_titles(ax_spec, c: dict, sub_fs: float) -> list:
    """
    Places each sub-label (e.g., 'g1' and 'e1') centered above the exact
    [on, off] interval of the corresponding syllable (in panel axis coordinates).
    """
    x0_s = float(c["on"]) - PAD_PRE_S
    x1_s = float(c["off"]) + PAD_POST_S
    span_s = max(x1_s - x0_s, 1e-9)

    texts = []
    sub_items = c.get("sub_items") or [dict(name=c["name"], on=c["on"], off=c["off"])]
    for sub in sub_items:
        s_on = float(sub["on"])
        s_off = float(sub["off"])
        mid_s = 0.5 * (s_on + s_off)
        x_frac = (mid_s - x0_s) / span_s
        txt = ax_spec.text(
            x_frac,
            1.03,
            str(sub["name"]),
            transform=ax_spec.transAxes,
            ha="center",
            va="bottom",
            fontsize=sub_fs,
            fontweight=fc.TITLE_FONTWEIGHT,
            color="k",
        )
        texts.append(txt)
    return texts


# ==================================================
# SHARED RENDERER FOR BOTH FIGURES
# ==================================================
def _render_chunk_figure(
    rec: int,
    u,
    qm: pd.DataFrame,
    unit_color,
    tr_k: pd.DataFrame,
    spikes: dict,
    stim_col,
    spec,
    chunks: list[list[dict]],
    out_file: Path,
    unit_desc: str,
) -> None:
    if not chunks:
        print(f"rec {rec}, unit {u}: nothing to plot for {unit_desc} -> skipped")
        return

    rows = []
    for ci, ch in enumerate(chunks):
        parts = [ch[i : i + MAX_COLS] for i in range(0, len(ch), MAX_COLS)]
        for pi, part in enumerate(parts):
            rows.append((ci + 1, pi > 0, part))

    data = []
    for _, _, part in rows:
        cols = []
        for item in part:
            d = window_data(tr_k, spikes, item["on"], item["off"])
            d.update(item)
            cols.append(d)
        data.append(cols)

    n_bad = sum(c["n_bad"] for cols in data for c in cols)
    if n_bad:
        print(
            f"  note ({unit_desc}): {n_bad} windows lie outside the usable recording and were skipped"
        )

    ymax = max(
        1.0,
        max(float(np.max(c["mean"] + c["sem"])) for cols in data for c in cols) * 1.12,
    )
    spec_vmin = spec_vmax = None
    if spec is not None:
        spec_vmin, spec_vmax = np.percentile(spec[2], 10), np.percentile(spec[2], 99.5)

    sub_fs = max(9.0, fc.TITLE_FONTSIZE - 2)
    widths = [
        [c["off"] - c["on"] + PAD_PRE_S + PAD_POST_S for c in cols] for cols in data
    ]
    w_tot = max(sum(w) for w in widths)
    n_rows = len(rows)
    row_h, head, foot = 5.8, 1.8, 0.7
    fig_w = float(FIG_W)

    fig = plt.figure(figsize=(fig_w, head + foot + n_rows * row_h))
    outer = GridSpec(
        n_rows,
        1,
        figure=fig,
        hspace=0.52,
        left=1.1 / fig_w,
        right=0.99,
        top=1 - head / (head + foot + n_rows * row_h),
        bottom=foot / (head + foot + n_rows * row_h),
    )

    all_axes = []
    header_texts = []
    row_ylabel_axes = []

    for ri, ((chunk_no, cont, part), cols, w) in enumerate(zip(rows, data, widths)):
        spacer = w_tot - sum(w)
        ratios = w + ([spacer] if spacer > 1e-9 else [])
        inner = GridSpecFromSubplotSpec(
            3,
            len(ratios),
            subplot_spec=outer[ri],
            width_ratios=ratios,
            height_ratios=[1.15, 1.9, 1.15],
            hspace=0.07,
            wspace=0.14,
        )
        row_psth_axes = []
        left_axes = []

        for ci, c in enumerate(cols):
            a_s = fig.add_subplot(inner[0, ci])
            a_r = fig.add_subplot(inner[1, ci], sharex=a_s)
            a_p = fig.add_subplot(inner[2, ci], sharex=a_s)
            all_axes.extend([a_s, a_r, a_p])
            row_psth_axes.append(a_p)

            dur = c["off"] - c["on"]
            x0, x1 = -PAD_PRE_S * 1000, (dur + PAD_POST_S) * 1000

            if spec is not None:
                t, f, S = spec
                m = (t >= c["on"] - PAD_PRE_S - 0.01) & (
                    t <= c["off"] + PAD_POST_S + 0.01
                )
                if m.sum() > 1:
                    a_s.pcolormesh(
                        (t[m] - c["on"]) * 1000,
                        f,
                        S[:, m],
                        shading="auto",
                        cmap=sett.SPEC_CMAP,
                        vmin=spec_vmin,
                        vmax=spec_vmax,
                    )
            a_s.set_facecolor(plt.get_cmap(sett.SPEC_CMAP)(0.0))
            a_s.set_ylim(sett.SPEC_F_MIN_HZ / 1000, sett.SPEC_F_MAX_HZ / 1000)

            header_texts.extend(_draw_aligned_syllable_titles(a_s, c, sub_fs))

            markers_ms = _build_syl_markers_ms(c)
            for xv in markers_ms:
                a_s.axvline(xv, color="w", ls=SYL_LINE_LS, lw=SYL_LINE_LW)

            n = len(c["rel"])
            if n:
                x = np.concatenate([t * 1000 for t in c["rel"]])
                y = np.concatenate([np.full(len(t), i) for i, t in enumerate(c["rel"])])
                a_r.vlines(x, y - 0.42, y + 0.42, colors=SPIKE_COLOR, lw=0.9, alpha=1.0)
            a_r.set_ylim(max(n, 1) - 0.5, -0.5)

            xc = 0.5 * (c["edges"][:-1] + c["edges"][1:]) * 1000
            a_p.plot(xc, c["mean"], color=stim_col, lw=2.0)
            a_p.fill_between(
                xc,
                np.maximum(0, c["mean"] - c["sem"]),
                c["mean"] + c["sem"],
                color=stim_col,
                alpha=0.28,
                lw=0,
            )
            a_p.set_ylim(0, ymax)

            span_alpha = float(getattr(sett, "SYL_SPAN_ALPHA", 0.18))
            panel_on = float(c["on"])
            sub_items = c.get("sub_items") or [
                dict(name=c["name"], on=c["on"], off=c["off"])
            ]
            for a in (a_r, a_p):
                for xv in markers_ms:
                    a.axvline(xv, color="k", ls=SYL_LINE_LS, lw=SYL_LINE_LW, alpha=0.7)
                for sub in sub_items:
                    s_x0 = (float(sub["on"]) - panel_on) * 1000.0
                    s_x1 = (float(sub["off"]) - panel_on) * 1000.0
                    if s_x1 > s_x0:
                        a.axvspan(s_x0, s_x1, color=stim_col, alpha=span_alpha, lw=0)
            a_p.set_xlim(x0, x1)

            a_s.tick_params(labelbottom=False)
            a_r.tick_params(labelbottom=False)
            a_p.xaxis.set_major_locator(plt.MaxNLocator(3))

            if ci == 0:
                left_axes.extend([a_s, a_r, a_p])
                a_s.set_ylabel("Freq [kHz]")
                a_r.set_ylabel("Trial")
                a_p.set_ylabel("FR [Hz]")
                a_r.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
                tag = f"Meta Repeat {chunk_no}" + (" (cont.)" if cont else "")
                txt = a_s.text(
                    0.0,
                    1.45,
                    tag,
                    transform=a_s.transAxes,
                    fontweight=fc.TITLE_FONTWEIGHT,
                    fontsize=sub_fs,
                    ha="left",
                    va="bottom",
                )
                header_texts.append(txt)
            else:
                for a in (a_s, a_r, a_p):
                    a.tick_params(labelleft=False)

            for a in (a_r, a_p):
                a.spines[["top", "right"]].set_visible(False)

        if left_axes:
            row_ylabel_axes.append(left_axes)

        if row_psth_axes:
            x_left = min(ax.get_position().x0 for ax in row_psth_axes)
            x_right = max(ax.get_position().x1 for ax in row_psth_axes)
            y_bot = min(ax.get_position().y0 for ax in row_psth_axes)
            fig.text(
                0.5 * (x_left + x_right),
                y_bot - 0.048,
                "Time rel. syllable onset [ms]",
                ha="center",
                va="top",
                fontsize=fc.LABEL_FONTSIZE,
                fontweight=fc.LABEL_FONTWEIGHT,
                color="k",
            )

    fc.apply_figure_style(fig, all_axes)
    for row_left_axes in row_ylabel_axes:
        fig.align_ylabels(row_left_axes)
    for txt in header_texts:
        txt.set_fontsize(sub_fs)
        txt.set_fontweight(fc.TITLE_FONTWEIGHT)

    _save_png_and_pdf(fig, out_file)
    plt.close(fig)
    print(
        f"rec {rec}, unit {u} [{unit_desc}]: {len(chunks)} chunks "
        f"({', '.join(str(len(c)) for c in chunks)}) -> {out_file.with_suffix('.png')} & .pdf"
    )


# ==================================================
# RUN BOTH FIGURES PER TARGET
# ==================================================
def plot_both_for_target(rec: int, unit, key: str, labels: str) -> None:
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec}"
    qm, units, unit_color = sett.load_units(rec_dir)
    u = find_unit(units, unit)
    tr = pd.read_csv(rec_dir / "trials.csv")
    spk = pd.read_csv(rec_dir / f"spike_times_{rec}.csv")
    spk = spk[spk["unit_id"].astype(str) == str(u)]
    spikes = {int(k): g["t_rel_onset_s"].to_numpy() for k, g in spk.groupby("trial")}
    stim_col = sett.build_stim_colors(tr).get(key, "k")
    tr_k = sett.match_trials_for_stim(tr, key)

    syl = sa.load_syllables(rec_dir, key)
    syl = syl[syl["used"]] if len(syl) else syl
    if len(tr_k) == 0 or len(syl) == 0:
        print(
            f"rec {rec}, unit {u}: no trials / no syllables for stimulus '{key}' -> skipped"
        )
        return

    spec = spec_of(rec_dir, key)
    out_dir = _syls_output_dir()
    safe_key = key.replace(" ", "_")
    safe_lbl = "".join(labels)

    # 1. Single syllables (g1, e1, g2, e2, ...)
    single_chunks = make_single_chunks(syl, labels)
    _render_chunk_figure(
        rec=rec,
        u=u,
        qm=qm,
        unit_color=unit_color,
        tr_k=tr_k,
        spikes=spikes,
        stim_col=stim_col,
        spec=spec,
        chunks=single_chunks,
        out_file=out_dir / f"rec{rec}_unit_{u}_{safe_key}_{safe_lbl}",
        unit_desc=f"single '{labels}'",
    )

    # 2. Pairs in chunk as one panel without gap, with g1 / e1 aligned over [on, off]
    pair_chunks = make_pair_chunks(syl, labels)
    _render_chunk_figure(
        rec=rec,
        u=u,
        qm=qm,
        unit_color=unit_color,
        tr_k=tr_k,
        spikes=spikes,
        stim_col=stim_col,
        spec=spec,
        chunks=pair_chunks,
        out_file=out_dir / f"rec{rec}_unit_{u}_{safe_key}_{safe_lbl}_pairs",
        unit_desc=f"pairs '{labels}'",
    )


if __name__ == "__main__":
    for t in TARGETS:
        plot_both_for_target(t["rec"], t["unit"], t["stim"], t["labels"])
