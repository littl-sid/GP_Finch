"""
syl_main.py: syllable PREPROCESSING + STATISTICS (computation only, no figures except a
small alignment control figure). The figures are made by plot_syl.py from the saved files.

Per recording (rec_X/):
  stim_cache.npz            ADC spectrogram + envelope per stimulus (slow: reads the .rhd files)
  syl_data/syllables.csv    every syllable of every stimulus in NEURAL time (rel. onset_s)
  syl_data/wavspec.npz      wav spectrograms shifted to neural time (for the single-syllable figures)
  syl_data/syl_rates.csv    firing rate per unit x trial x syllable
  syl_data/syl_tests.csv    per unit x stimulus x syllable: mean/SEM vs the same syllable in
                            sett.REF_STIM, p-value, Holm-adjusted p-value (sett.HOLM_FAMILY)
  syl_data/label_rates.csv  samples of the pooled-by-label analysis (sett.POOL_MODE)
  syl_data/label_tests.csv  per unit x stimulus x LABEL (all 'a' together, ...) vs the same label in BOS
  syl_data/stim_rates.csv   firing rate per unit x trial over the whole stimulus (box plot)
  syl_data/stim_tests.csv   per unit x stimulus vs reference
  syl_data/qc/*.png         control: wav envelope shifted onto the ADC envelope
  syl_data/params.json      settings used

All global settings (stimuli, Holm family, windows, test) are in settings.py,
and figure styling defaults are in figure_config.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only saves figures, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_config as fc
import settings as sett
import stim_audio as sa

REC_LIST = sett.REC_LIST


# ==================================================
# SPIKE RATES
# ==================================================
def count_in(t: np.ndarray, a: float, b: float) -> int:
    return int(np.sum((t >= a) & (t < b)))


def syllable_rates(units, tr, syl, spikes):
    """Rate of every unit in every syllable window of every trial."""
    rows = []
    for key, g in syl[syl["used"]].groupby("stim"):
        t_s = sett.match_trials_for_stim(tr, key)
        for _, trial_row in t_s.iterrows():
            k = int(trial_row["trial"])
            onset, tdur = float(trial_row["onset_s"]), float(trial_row["duration_s"])
            lo, hi = sett.EDGE_S - onset, tdur - onset - sett.EDGE_S  # usable range
            for _, s in g.iterrows():
                a = s["t_on_s"] + sett.RESP_LATENCY_S
                b = s["t_off_s"] + sett.RESP_LATENCY_S
                ok = (a >= lo) and (b <= hi) and (b > a)
                for u in units:
                    t = spikes.get(u, {}).get(k, np.empty(0))
                    n = count_in(t, a, b) if ok else np.nan
                    rows.append(
                        (
                            u,
                            key,
                            k,
                            int(s["syl_idx"]),
                            int(s["ref_idx"]),
                            s["label"],
                            n,
                            b - a,
                            n / (b - a) if ok else np.nan,
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "unit_id",
            "stim",
            "trial",
            "syl_idx",
            "ref_idx",
            "label",
            "n_spikes",
            "dur_s",
            "rate_hz",
        ],
    )


def stimulus_rates(units, tr, keys, spikes):
    """Rate of every unit over the whole stimulus (minus RATE_TRIM_*) in every trial."""
    rows = []
    for key in keys:
        t_s = sett.match_trials_for_stim(tr, key)
        med = sett.median_dur(t_s)
        for _, r in t_s.iterrows():
            k, onset, tdur = (
                int(r["trial"]),
                float(r["onset_s"]),
                float(r["duration_s"]),
            )
            d = r["stim_dur_s"] if np.isfinite(r["stim_dur_s"]) else med
            if hasattr(sett, "get_stim_trim_s"):
                pre, post = sett.get_stim_trim_s(
                    str(r["stim"]), sett.RATE_TRIM_START_S, sett.RATE_TRIM_END_S
                )
            else:
                pre, post = sett.RATE_TRIM_START_S, sett.RATE_TRIM_END_S
            a, b = pre, d - post
            ok = (
                (b > a)
                and (a >= sett.EDGE_S - onset)
                and (b <= tdur - onset - sett.EDGE_S)
            )
            for u in units:
                t = spikes.get(u, {}).get(k, np.empty(0))
                n = count_in(t, a, b) if ok else np.nan
                rows.append((u, key, k, n, b - a, n / (b - a) if ok else np.nan))
    return pd.DataFrame(
        rows, columns=["unit_id", "stim", "trial", "n_spikes", "win_s", "rate_hz"]
    )


def sem(x):
    x = x[~np.isnan(x)]
    return np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


# ==================================================
# STATISTICS
# ==================================================
def test_syllables(rates: pd.DataFrame, qm) -> pd.DataFrame:
    """Every syllable of every stimulus (not the reference) vs the SAME syllable in the reference."""
    ref = sett.REF_STIM
    grp = {
        k: g.sort_values("trial")["rate_hz"].to_numpy()
        for k, g in rates.groupby(["unit_id", "stim", "syl_idx"])
    }
    info = rates.drop_duplicates(["stim", "syl_idx"]).set_index(["stim", "syl_idx"])
    lab_pool = {
        k: g.sort_index(level="trial")["rate_hz"].to_numpy()
        for k, g in rates[rates["stim"] == ref]
        .groupby(["unit_id", "label", "trial"])["rate_hz"]
        .mean()
        .to_frame()
        .groupby(level=["unit_id", "label"])
    }
    rows = []
    for (u, s, j), x in grp.items():
        if s == ref:
            continue
        r = int(info.loc[(s, j), "ref_idx"])
        lab = info.loc[(s, j), "label"]
        pooled = False
        y = grp.get((u, ref, r)) if r >= 0 else None
        if y is None and r < 0:
            y, pooled = lab_pool.get((u, lab)), True
        if y is None:
            continue
        rows.append(
            dict(
                unit_id=u,
                single_unit=bool(qm.loc[u, "single_unit"]),
                stim=s,
                syl_idx=j,
                label=info.loc[(s, j), "label"],
                ref_idx=r,
                ref_pooled=pooled,
                ref_label=(
                    lab
                    if pooled
                    else (info.loc[(ref, r), "label"] if (ref, r) in info.index else "")
                ),
                n_ref=int((~np.isnan(y)).sum()),
                n_stim=int((~np.isnan(x)).sum()),
                mean_ref=np.nanmean(y) if (~np.isnan(y)).any() else np.nan,
                sem_ref=sem(y),
                mean_stim=np.nanmean(x) if (~np.isnan(x)).any() else np.nan,
                sem_stim=sem(x),
                p=sett.compare_groups(x, y),
            )
        )
    res = pd.DataFrame(rows)
    if len(res):
        res["delta_hz"] = res["mean_stim"] - res["mean_ref"]
        res["p_holm"] = sett.adjust(res, "p")
        res["sig"] = res["p_holm"] < sett.ALPHA
    return res


def pooled_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """Samples for the pooled-by-label analysis (see sett.POOL_MODE): one row per
    unit x stimulus x label x trial (mode 'trial') or per occurrence (mode 'occurrence').
    """
    r = rates.dropna(subset=["rate_hz"])
    if sett.POOL_MODE == "trial":
        return r.groupby(["unit_id", "stim", "label", "trial"], as_index=False).agg(
            rate_hz=("rate_hz", "mean"), n_occ=("rate_hz", "size")
        )
    out = r[["unit_id", "stim", "label", "trial", "syl_idx", "rate_hz"]].copy()
    out["n_occ"] = 1
    return out


def test_labels(lrates: pd.DataFrame, qm) -> pd.DataFrame:
    """Every label of every stimulus (not the reference) vs the SAME label in the reference."""
    ref = sett.REF_STIM
    grp = {
        k: g.sort_values(["trial"] + (["syl_idx"] if "syl_idx" in g else []))[
            "rate_hz"
        ].to_numpy()
        for k, g in lrates.groupby(["unit_id", "stim", "label"])
    }
    rows = []
    for (u, s, L), x in grp.items():
        y = grp.get((u, ref, L))
        if s == ref or y is None:
            continue
        rows.append(
            dict(
                unit_id=u,
                single_unit=bool(qm.loc[u, "single_unit"]),
                stim=s,
                label=L,
                n_ref=len(y),
                n_stim=len(x),
                mean_ref=np.mean(y),
                sem_ref=sem(y),
                mean_stim=np.mean(x),
                sem_stim=sem(x),
                p=sett.compare_groups(x, y),
            )
        )
    res = pd.DataFrame(rows)
    if len(res):
        res["delta_hz"] = res["mean_stim"] - res["mean_ref"]
        res["p_holm"] = sett.adjust(res, "p")
        res["sig"] = res["p_holm"] < sett.ALPHA
    return res


def test_stimuli(srates: pd.DataFrame, qm) -> pd.DataFrame:
    ref = sett.REF_STIM
    grp = {
        k: g.sort_values("trial")["rate_hz"].to_numpy()
        for k, g in srates.groupby(["unit_id", "stim"])
    }
    rows = []
    for (u, s), x in grp.items():
        y = grp.get((u, ref))
        if s == ref or y is None:
            continue
        rows.append(
            dict(
                unit_id=u,
                single_unit=bool(qm.loc[u, "single_unit"]),
                stim=s,
                mean_ref=np.nanmean(y) if (~np.isnan(y)).any() else np.nan,
                mean_stim=np.nanmean(x) if (~np.isnan(x)).any() else np.nan,
                p=sett.compare_groups(x, y),
            )
        )
    res = pd.DataFrame(rows)
    if len(res):
        fam = "unit" if sett.HOLM_FAMILY == "unit_stim" else sett.HOLM_FAMILY
        res["p_holm"] = sett.adjust(res, "p", fam)
        res["sig"] = res["p_holm"] < sett.ALPHA
    return res


# ==================================================
# CONTROL FIGURE
# ==================================================
def qc_figure(path: Path, key, info, syl, cache_entry):
    env_t, env = cache_entry["env_t"], cache_entry["env"]
    wav_env = info["wav_env"]
    t_w = (np.arange(len(wav_env)) + 0.5) / sett.ENV_FS + info["shift"]
    fig, ax = plt.subplots(
        2,
        1,
        figsize=(fc.FIG_WIDTH_IN, 5.5),
        sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    ax[0].plot(env_t, env / np.nanpercentile(env, 99), "k", lw=0.8)
    ax[0].set_ylabel("ADC envelope")
    ax[1].plot(t_w, wav_env / np.percentile(wav_env, 99), color="tab:blue", lw=0.8)
    ax[1].set_ylabel("wav envelope\n(shifted)")
    for a in ax:
        for _, r in syl[syl["used"]].iterrows():
            a.axvspan(r["t_on_s"], r["t_off_s"], color="tab:orange", alpha=0.18, lw=0)
    for _, r in syl[syl["used"]].iterrows():
        ax[0].text(
            0.5 * (r["t_on_s"] + r["t_off_s"]),
            1.02,
            r["label"],
            ha="center",
            va="bottom",
            fontsize=fc.TICK_FONTSIZE,
            fontweight="bold",
            transform=ax[0].get_xaxis_transform(),
        )
    ax[1].set_xlim(env_t[0], env_t[-1])
    fig.supxlabel("Time rel. onset [s]", fontsize=fc.LABEL_FONTSIZE)
    # fig.suptitle(
    #     f"{key}: shift {info['shift']:+.3f} s, correlation {info['ncc']:.2f}",
    #     fontsize=fc.TITLE_FONTSIZE,
    #     fontweight=fc.TITLE_FONTWEIGHT,
    # )
    fc.apply_figure_style(fig, list(ax))
    dpi = getattr(sett, "DPI", 150)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def report_mapping(syl: pd.DataFrame) -> None:
    """Console summary: which syllable of a stimulus corresponds to which BOS syllable.
    Nothing is removed here; syllables without partner are only reported."""
    ref = sett.REF_STIM
    u = syl[syl["used"]]
    rs = u[u["stim"] == ref].sort_values("syl_idx")
    print(f"  syllables: {ref} has {len(rs)}: {''.join(rs['label'])}")
    for key, g in u[u["stim"] != ref].groupby("stim"):
        g = g.sort_values("syl_idx")
        no_partner = g[g["ref_idx"] < 0]
        missing = rs[~rs["syl_idx"].isin(g["ref_idx"])]
        print(f"  {key}: {len(g)} syllables: {''.join(g['label'])}")
        print(
            f"    {len(g) - len(no_partner)} matched to {ref} | {len(no_partner)} only in {key}"
            f" | {len(missing)} of {ref} not in {key}"
        )
        if len(missing):
            print(
                f"    {ref} syllables without partner: "
                + ", ".join(
                    f"#{i}={l}" for i, l in zip(missing["syl_idx"], missing["label"])
                )
            )
        if len(no_partner):
            print(
                f"    {key} syllables without partner: "
                + ", ".join(
                    f"#{i}={l}"
                    for i, l in zip(no_partner["syl_idx"], no_partner["label"])
                )
            )


def check_syllables(syl: pd.DataFrame, tr: pd.DataFrame) -> None:
    """Control: every syllable must lie inside the stimulus [0, stim_dur_s] (neural time);
    otherwise the wav <-> ADC alignment is wrong. Also prints how every syllable found its BOS partner.
    """
    print("  syllable check (all syllables of the not.mat files are used):")
    for key, g in syl.groupby("stim"):
        g = g[g["used"]]
        dur = sett.median_dur(sett.match_trials_for_stim(tr, key))
        out = g[(g["t_on_s"] < -0.1) | (g["t_off_s"] > dur + 0.1)]
        how = g["ref_how"].value_counts().to_dict()
        print(
            f"    {key}: {len(g)} syllables | BOS partner: {how} | stimulus length {dur:.2f} s"
        )
        if len(out):
            print(
                f"    !!! {len(out)} syllables lie OUTSIDE the stimulus -> alignment wrong? "
                f"{[(r.label, round(r.t_on_s, 2)) for r in out.itertuples()][:8]}"
            )


# ==================================================
# ONE RECORDING
# ==================================================
def run_recording(rec_nr: int, recompute: bool) -> None:
    rec_dir = sett.BASE_RESULTS_DIR / f"rec_{rec_nr}"
    out = rec_dir / "syl_data"
    (out / "qc").mkdir(parents=True, exist_ok=True)
    needed = [
        rec_dir / "trials.csv",
        rec_dir / f"spike_times_{rec_nr}.csv",
        rec_dir / "quality_metrics.csv",
    ]
    if not all(p.exists() for p in needed):
        print(f"Recording {rec_nr}: input files missing -> skipped")
        return
    print(f"\n===== Recording {rec_nr} =====")
    tr = pd.read_csv(rec_dir / "trials.csv")
    df = pd.read_csv(rec_dir / f"spike_times_{rec_nr}.csv")
    qm, units, _ = sett.load_units(rec_dir)
    spikes = {
        u: {int(k): g["t_rel_onset_s"].to_numpy() for k, g in d.groupby("trial")}
        for u, d in df.groupby("unit_id")
    }

    keys = sett.eval_keys(tr)
    print("stimuli:", keys)
    xlo, xhi = sett.rec_window(tr)
    cache = sa.get_stim_cache(rec_dir, tr, keys, xlo, xhi, recompute)

    # ---- syllables ----
    tables, wavspec = [], {}
    for key in [k for k in keys if k in sett.SYL_STIMS]:
        t, ws, info = sa.build_syllables(tr, key, cache.get(key))
        if t is None:
            continue
        tables.append(t)
        wavspec.update(
            {f"{key}__t": ws["t"], f"{key}__f": ws["f"], f"{key}__S": ws["S"]}
        )
        qc_figure(
            out / "qc" / f"qc_{key.replace(' ', '_')}.png", key, info, t, cache[key]
        )
    if not tables:
        print(
            "\n!!! NO SYLLABLES for this recording -> single_syl, single_syl_bar and qc stay empty."
        )
        print(
            "    Reasons are printed above (wav/not.mat not found, or ADC signal not readable)."
        )
        print(f"    Working directory: {Path.cwd()}")
        print(f"    SYL_STIMS: {sett.SYL_STIMS} | stimuli of this recording: {keys}")
        syl = pd.DataFrame()
    else:
        syl = sa.add_ref_index(pd.concat(tables, ignore_index=True))
        syl.to_csv(out / "syllables.csv", index=False)
        check_syllables(syl, tr)
        report_mapping(syl)
        np.savez_compressed(out / "wavspec.npz", **wavspec)
        if sett.REF_STIM not in set(syl["stim"]):
            print(
                f"WARNING: reference stimulus {sett.REF_STIM} has no syllables -> no bar plots"
            )

    # ---- syllable rates + tests ----
    if len(syl):
        rates = syllable_rates(units, tr, syl, spikes)
        rates.to_csv(out / "syl_rates.csv", index=False)
        nv = rates.groupby(["stim", "syl_idx"])["rate_hz"].apply(
            lambda x: x.notna().any()
        )
        if (~nv).any():
            print(
                f"  !!! {int((~nv).sum())} syllables have NO valid trial (window outside the file): "
                f"{[(s, i) for (s, i), ok in nv.items() if not ok][:8]}"
            )
        tests = test_syllables(rates, qm)
        tests.to_csv(out / "syl_tests.csv", index=False)
        lrates = pooled_rates(rates)
        lrates.to_csv(out / "label_rates.csv", index=False)
        ltests = test_labels(lrates, qm)
        ltests.to_csv(out / "label_tests.csv", index=False)
        print(
            f"{len(tests)} syllable tests ({int(tests['sig'].sum()) if len(tests) else 0} "
            f"significant after Holm, family='{sett.HOLM_FAMILY}')"
        )

    # ---- whole stimulus rates + tests ----
    srates = stimulus_rates(units, tr, keys, spikes)
    srates.to_csv(out / "stim_rates.csv", index=False)
    stests = test_stimuli(srates, qm)
    stests.to_csv(out / "stim_tests.csv", index=False)

    def _plain(v):  # json needs str keys and plain values
        if isinstance(v, dict):
            return {str(k): _plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_plain(x) for x in v]
        return str(v) if isinstance(v, Path) else v

    params = {
        k: _plain(v)
        for k, v in vars(sett).items()
        if k.isupper()
        and not k.startswith("_")
        and k != "STIM_PALETTE"
        and isinstance(v, (int, float, str, bool, list, dict, Path, type(None)))
    }
    (out / "params.json").write_text(json.dumps(params, indent=2, default=str))
    print(f"saved to {out}")


if __name__ == "__main__":
    recompute = sa.decide_recompute(
        [sett.BASE_RESULTS_DIR / f"rec_{r}" / "stim_cache.npz" for r in REC_LIST]
    )
    for rec_nr in REC_LIST:
        run_recording(rec_nr, recompute)
