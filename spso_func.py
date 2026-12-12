import glob
import re
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spikeinterface.core as sc
import spikeinterface.full as si
from intan.io import load_rhd_file
from probeinterface import Probe
from scipy.ndimage import maximum_filter1d


def file_time(f):
    return datetime.strptime(Path(f).stem.split("_", 1)[-1][-13:], "%y%m%d_%H%M%S")


def read_stim_log(rhd_file, fs):
    folder, stem = Path(rhd_file).parent, Path(rhd_file).stem
    txts = sorted(
        (p for p in folder.iterdir() if p.suffix.lower() == ".txt"),
        key=lambda p: p.stem != stem,
    )
    clean = lambda s: re.sub(r"\s*Kopie.*$", "", re.sub(r"\.wav$", "", s, flags=re.I))
    for txt in txts:  # alle Kandidaten probieren, nicht nur den ersten
        events, start = [], None
        for line in txt.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            p = [s.strip() for s in line.split(",")]
            if len(p) < 4 or p[2].lower() not in ("start", "end"):
                continue
            if p[2].lower() == "start":
                if start is not None:  # vorheriges start ohne end nicht verlieren
                    events.append((start[0], np.nan, start[1]))
                start = (int(p[0]) / fs, clean(p[3]))
            elif start is not None:
                events.append((start[0], int(p[0]) / fs, start[1]))
                start = None
        if start is not None:  # start ohne end am Dateiende
            events.append((start[0], np.nan, start[1]))
        if events:
            return events
    return []


def find_stim(adc, fs, win_s=0.01, merge_s=1.0):
    """Cross-check: [onset, offset] pairs (s) from the ADC envelope; gaps > merge_s split stimuli."""
    # Envelope of the signal:
    #  - subtract the median (= resting level) and take the absolute value,
    #    so positive and negative swings both count as "signal"
    #  - running maximum over win_s (10 ms) bridges the tiny pauses between
    #    oscillations/syllables, giving one smooth bump per sound
    env = maximum_filter1d(np.abs(adc - np.median(adc)), max(int(win_s * fs), 1))
    # Typical envelope level (mostly silence) and its typical spread (MAD)
    med = np.median(env)
    # Threshold = 8 spreads above the typical level, but at least 5% of the maximum
    # (the second part protects against a perfectly flat channel where MAD = 0)
    thr = max(
        med + 8 * np.median(np.abs(env - med)), 0.05 * env.max()
    )  # robust for flat ADC
    # All sample indices where the envelope is above threshold
    idx = np.flatnonzero(env > thr)
    # Nothing found (or channel is all zeros) -> return an empty (0, 2) array
    if len(idx) == 0 or env.max() == 0:
        return np.empty((0, 2))
    # Positions where the gap between two above-threshold samples exceeds merge_s:
    # these separate different stimuli
    cuts = np.flatnonzero(np.diff(idx) > merge_s * fs)
    # First sample of every stimulus (onset) and last sample (offset)
    on, off = idx[np.r_[0, cuts + 1]], idx[np.r_[cuts, len(idx) - 1]]
    # Convert to seconds. The centered max-filter widens the signal by half a
    # window on each side, so move the onset later and the offset earlier by win_s/2
    return (
        np.c_[on + win_s * fs / 2, off - win_s * fs / 2] / fs
    )  # correct max-filter shift


# =======================================================
# 3. LOAD DATA
# =======================================================


def load_data(ds, channels_ref, trial_starts, OUT, ALIGN):
    # recs: one recording object per file; trials: one info dict per file
    recs, trials = [], []
    for i, file in enumerate(ds):
        f = load_rhd_file(file)
        # Safety checks: stop if channels or sampling rate differ between files,
        # because concatenating them would silently give wrong results
        assert list(f["channel_names"]) == channels_ref, f"Channel mismatch: {file}"
        fs = f["fs"]
        if i == 0:
            fs0 = fs
        assert fs == fs0, f"Sampling rate differs: {file}"

        # Voltage data, shape (16 channels, n_samples)
        amp = f["amplifier_data"]  # (16, n_samples), already in µV
        # SpikeInterface wants (samples, channels), hence the transpose (.T);
        # float32 saves memory; the list means "one segment"
        rec = sc.NumpyRecording([amp.T.astype("float32")], sampling_frequency=fs)
        # Data are already in µV, so gain 1 and offset 0 (no further scaling)
        rec.set_channel_gains(1.0)
        rec.set_channel_offsets(0.0)
        recs.append(rec)

        # Stimulus timing from the log file (list of (onset, offset, name))
        ev = read_stim_log(file, fs)
        # Stimulus timing detected from the first ADC channel (cross-check)
        adc = find_stim(f["board_adc_data"][0], fs)
        # One table row per trial. Only the FIRST stimulus per file is stored
        # (n_stim_* tells you if there were more). NaN / "unknown" if nothing found.
        trials.append(
            {
                "trial": i,
                "file": file,
                "start_s": trial_starts[i],
                "n_samples": amp.shape[1],
                "duration_s": amp.shape[1] / fs,
                "stim": ev[0][2] if ev else "unknown",
                "onset_txt_s": ev[0][0] if ev else np.nan,
                "offset_txt_s": ev[0][1] if ev else np.nan,
                "onset_adc_s": adc[0, 0] if len(adc) else np.nan,
                "offset_adc_s": adc[0, 1] if len(adc) else np.nan,
                "n_stim_txt": len(ev),
                "n_stim_adc": len(adc),
            }
        )
    # After the loop "fs" holds the value of the last file; all are equal (asserted)
    fs = fs0
    # Trial table; "onset_s"/"offset_s" are the ones used downstream (chosen by ALIGN)
    tr = pd.DataFrame(trials)
    tr["onset_s"], tr["offset_s"] = tr[f"onset_{ALIGN}_s"], tr[f"offset_{ALIGN}_s"]
    # Stimulus duration = offset - onset
    tr["stim_dur_s"] = tr["offset_s"] - tr["onset_s"]
    tr.to_csv(OUT / "trials.csv", index=False)

    # How well do log file and ADC agree? (ADC minus txt, in milliseconds)
    diff_ms = (tr["onset_adc_s"] - tr["onset_txt_s"]) * 1e3
    # Console summary: number of trials, chosen alignment, trials without onset
    print(
        f"{len(tr)} trials | aligned to '{ALIGN}' | missing onset: {tr['onset_s'].isna().sum()}"
    )

    # How many trials per stimulus (should be the same number for each)
    print("Trials per stimulus:\n", tr["stim"].value_counts().to_string())

    pd.set_option("display.max_colwidth", None)  # Spalteninhalt nie abschneiden
    pd.set_option("display.width", 250)  # Zeile nicht umbrechen
    pd.set_option("display.max_columns", None)  # alle Spalten zeigen
    bad = tr[tr["stim"] == "unknown"]
    print(bad[["trial", "file", "n_stim_txt", "n_stim_adc", "onset_adc_s"]])

    return recs, tr


def save_data_loaded(recs, tr, OUT):
    raw = si.concatenate_recordings(recs)
    shutil.rmtree(OUT / "raw", ignore_errors=True)
    raw.save(folder=OUT / "raw")
    tr.to_csv(OUT / "trials.csv", index=False)


def load_saved_loaded(OUT):
    raw = si.load(OUT / "raw")
    tr = pd.read_csv(OUT / "trials.csv")
    return raw, tr


# ==================================================
# 4. PREPROCESSING
# ==================================================


def preprocess(raw, probe, OUT):
    # Attach the probe. Depending on the SpikeInterface version this changes the object
    # in place (returns None) or returns a new one; the next line handles both cases.
    # group_mode="by_shank" creates the "group" property (one group per shank).
    out = raw.set_probe(probe, group_mode="by_shank")

    raw = out if out is not None else raw
    # Stop if the shank grouping was not created (sorting per shank would not work)
    assert "group" in raw.get_property_keys(), "Probe/groups not set"
    # Should print the four shank groups, e.g. [0 1 2 3]
    print("Shank groups:", np.unique(raw.get_property("group")))

    # Bandpass: 300-6000 Hz -> remove slow waves and high-frequency noise
    rec = si.bandpass_filter(raw, freq_min=300, freq_max=6000)
    # Find broken/noisy channels: a channel whose noise level (std) is more than
    # 5 MAD away from the other channels is flagged as bad
    bad_ids, _ = si.detect_bad_channels(rec, method="std", std_mad_threshold=5, seed=0)
    print("Bad channels:", list(bad_ids))
    # Remove them, if there are any
    if len(bad_ids):
        rec = rec.remove_channels(bad_ids)
    # Common median reference: at every time point subtract the median across all
    # channels. Noise seen on all channels at once disappears, spikes (local) stay.
    rec = si.common_reference(rec, reference="global", operator="median")
    # Save the preprocessed data to disk as a binary file (fast for the sorter);
    # delete an older version first
    shutil.rmtree(OUT / "preprocessed", ignore_errors=True)
    return rec.save(folder=OUT / "preprocessed")


# ==================================================
# 5. ATIFACT CHECK
# ==================================================
def trial_bounds(tr):
    n_s = tr["n_samples"].to_numpy()
    cum_end = np.cumsum(n_s)
    cum_start = cum_end - n_s
    return n_s, cum_start, cum_end


def artifact_check(rec, tr, fs, OUT):
    n_s, cum_start, cum_end = trial_bounds(tr)

    # For every trial with a valid onset, cut out -10 ms ... +50 ms around the onset
    # (the "if o > 0.01" test also skips NaN onsets, because NaN > 0.01 is False)
    seg = [
        rec.get_traces(
            start_frame=int(cum_start[i] + (o - 0.01) * fs),
            end_frame=int(cum_start[i] + (o + 0.05) * fs),
        )
        for i, o in enumerate(tr["onset_s"])
        if o > 0.01
    ]
    if seg:
        # Mean over trials -> shape (time, channels)
        m = np.mean(seg, axis=0)
        plt.figure(figsize=(8, 6))
        # Plot all channels stacked (each shifted by 50 µV so they do not overlap);
        # x axis in ms relative to the onset
        plt.plot(
            (np.arange(len(m)) / fs - 0.01) * 1e3,
            m + 50 * np.arange(m.shape[1]),
            lw=0.7,
        )
        # Red line marks the onset
        plt.axvline(0, c="r")
        plt.xlabel("ms rel. onset")
        plt.title("Trial average around onset (artifact check)")
        plt.savefig(OUT / "onset_artifact_check.png", dpi=120)
        plt.close()
    return cum_end, cum_start


# ==================================================
# 7. QUALITY METRICS
# ==================================================


def quality(an, sorting, OUT):
    # Extensions in dependency order: pick a random subset of spikes -> extract their
    # waveforms -> average them into templates -> estimate noise -> amplitude per spike
    an.compute("random_spikes", seed=0)
    an.compute("waveforms")
    an.compute("templates")
    an.compute(
        "noise_levels",
        random_slices_kwargs=dict(num_chunks_per_segment=20, chunk_size=1000, seed=0),
    )
    an.compute("spike_amplitudes")
    # Quality metrics (one number per unit and metric)
    an.compute(
        "quality_metrics",
        metric_names=[
            "snr",  # signal-to-noise ratio of the template
            "isi_violation",  # inter-spike-interval violations (too short intervals)
            "rp_violation",  # refractory period contamination estimate
            "presence_ratio",  # fraction of the recording in which the unit is active
            "amplitude_cutoff",  # estimated fraction of spikes missed below threshold
            "firing_rate",  # mean firing rate (Hz)
        ],
    )

    qm = an.get_extension("quality_metrics").get_data()
    # Single unit: wenig Refraktaerverletzungen, wenig abgeschnittene Amplituden,
    # genug Spikes (NaN -> False -> multi-unit)
    n_spikes = pd.Series(sorting.count_num_spikes_per_unit())
    qm["n_spikes"] = n_spikes.reindex(qm.index).to_numpy()
    qm["single_unit"] = (
        (qm["rp_contamination"] < 0.1)
        & (qm["amplitude_cutoff"] < 0.1)
        # & (qm["n_spikes"] > 300)
    )
    # Remember which shank each unit comes from
    qm["shank"] = sorting.get_property("group")
    qm.to_csv(OUT / "quality_metrics.csv")
    print(f"{int(qm['single_unit'].sum())} single units of {len(qm)} units")

    # Save the whole analyzer so the plotting script can load it without re-sorting
    an_folder = OUT / "sorting_analyzer"
    shutil.rmtree(an_folder, ignore_errors=True)
    an.save_as(folder=an_folder, format="binary_folder")
    return qm


def clean_units(
    sorting,
    rec,
    fs,
    min_sim=0.9,
    rp_ms=1.5,
    max_viol=0.015,
    win_ms=0.3,
    min_frac=0.3,
    min_ratio=5,
):
    """1) gleiche Shank: Units mit fast gleichem Template zusammenfuehren, wenn der
       zusammengelegte Zug keine Refraktaerverletzungen bekommt (Uebersplit).
    2) verschiedene Shanks: Units mit (fast) gleichzeitigen Spikes als Duplikat
       erkennen und die mit der kleineren Amplitude entfernen."""
    an = si.create_sorting_analyzer(sorting, rec, sparse=True, format="memory")
    for ext in ("random_spikes", "waveforms", "templates", "template_similarity"):
        an.compute(ext, **({"seed": 0} if ext == "random_spikes" else {}))
    sim = an.get_extension("template_similarity").get_data()
    ptp = np.ptp(an.get_extension("templates").get_data(), axis=1).max(axis=1)
    uids = list(sorting.unit_ids)
    ext = si.get_template_extremum_channel(an, peak_sign="neg", outputs="index")
    ch_group = np.asarray(rec.get_property("group"))
    grp = np.array([ch_group[ext[u]] for u in uids])
    st = {
        u: np.sort(sorting.get_unit_spike_train(unit_id=u, segment_index=0))
        for u in uids
    }
    dur = rec.get_total_duration()
    viol = lambda x: np.mean(np.diff(np.sort(x)) / fs * 1e3 < rp_ms)

    # ---- Schritt 1: Uebersplits innerhalb einer Shank ----
    parent = {u: u for u in uids}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for i, u in enumerate(uids):
        for j in range(i + 1, len(uids)):
            v = uids[j]
            if sim[i, j] >= min_sim:
                m = viol(np.r_[st[u], st[v]])
                print(
                    f"Merge-Kandidat {u}/{v}: sim={sim[i, j]:.2f}, viol_merged={m:.4f}"
                )
                if m < max_viol:
                    parent[find(v)] = find(u)
    members = {}
    for u in uids:
        members.setdefault(find(u), []).append(u)
    G = list(members)  # eine Gruppe = eine neue Unit
    g_st = {g: np.sort(np.concatenate([st[u] for u in members[g]])) for g in G}
    g_ptp = {g: max(ptp[uids.index(u)] for u in members[g]) for g in G}
    g_grp = {g: grp[uids.index(g)] for g in G}
    print("Zusammengefuehrt:", [m for m in members.values() if len(m) > 1])

    # ---- Schritt 2: Duplikate zwischen Shanks ----
    w = int(win_ms * 1e-3 * fs)

    def coinc(a, b):
        i = np.searchsorted(b, a)
        d = np.minimum(
            np.abs(a - b[np.clip(i - 1, 0, len(b) - 1)]),
            np.abs(a - b[np.clip(i, 0, len(b) - 1)]),
        )
        return np.mean(d <= w)

    drop = set()
    for a_i, a in enumerate(G):
        for b in G[a_i + 1 :]:
            if g_grp[a] == g_grp[b] or len(g_st[a]) == 0 or len(g_st[b]) == 0:
                continue
            c = max(coinc(g_st[a], g_st[b]), coinc(g_st[b], g_st[a]))
            chance = 1 - np.exp(-(len(g_st[b]) / dur) * 2 * win_ms * 1e-3)
            if c > min_frac and c > min_ratio * chance:
                weak = a if g_ptp[a] < g_ptp[b] else b
                print(
                    f"Duplikat {a} (shank {g_grp[a]}) / {b} (shank {g_grp[b]}): "
                    f"coinc={c:.2f}, chance={chance:.3f} -> entferne {weak}"
                )
                drop.add(weak)
    keep = [g for g in G if g not in drop]
    print(f"{len(uids)} Units -> {len(keep)} Units")

    # ---- neues Sorting bauen (ohne merge_units) ----
    new = si.NumpySorting.from_unit_dict(
        [{g: g_st[g] for g in keep}], sampling_frequency=fs
    )
    new.set_property("group", np.array([g_grp[g] for g in keep]))
    return new
