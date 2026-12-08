# =============================================================================
# OVERVIEW
# -> turn raw Intan recordings (many .rhd files, one per trial) into a table
# of sorted spikes (which neuron fired when, relative to the stimulus).
#
# Pipeline:
# 1. Find the files and read stimulus timing/names (.txt log, ADC as cross-check)
# 2. Define the probe geometry (which channel sits where, on which shank)
# 3. Load all files into SpikeInterface recording objects
# 4. Preprocess: concatenate -> bandpass -> remove bad channels -> common reference
# 5. Spike sorting with MountainSort5, separately for every shank
# 6. Quality metrics -> label each unit as single unit (SU) or multi-unit (MU)
# 7. Build one spike table (one row per spike) and save it as CSV
#
# Outputs (all in OUT):
#   trials.csv, onset_artifact_check.png, preprocessed/, sorting_raw/,
#   quality_metrics.csv, sorting_analyzer/, spike_times_<REC>.csv
# =============================================================================

"""
plot_unit_summary
"""

# ----- Imports ---------------------------------------------------------------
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

# ----- User settings ---------------------------------------------------------
np.random.seed(0)

# Recording Session:
REC = 5
# Stimulus onset to use for all time alignment:
ALIGN = "txt"

EDGE_S = 0.02  # drop spikes this close to file borders (filter transients / jump)
BIN_S = 0.05  # PSTH bin width (s)

# Output folder; create it (and parents) if it does not exist yet
OUT = Path(f"GP_finch/sorting/rec_{REC}")
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1: STIMULUS TIMING
# Two independent ways to know when the stimulus played:
#   - read_stim_log: the .txt written by the playback software (names + times)
#   - find_stim:     detected from the audio signal recorded on the ADC channel
# =============================================================================
def read_stim_log(rhd_file, fs):
    """Parse the .txt next to the .rhd (lines: 'sample, hh:mm:ss, start|end, name.wav, x').
    Returns a list of (start_s, end_s, stim_name); [] if no log is found."""
    # Look for .txt files in the same folder as the .rhd file.
    # The sort key is False (=0) for a .txt with the same name as the .rhd and
    # True (=1) for all others, so a matching name is tried first.
    txts = sorted(
        Path(rhd_file).parent.glob("*.txt"), key=lambda p: p.stem != Path(rhd_file).stem
    )
    # No log file at all -> return an empty list (caller then uses NaN / "unknown")
    if not txts:
        return []
    # events: finished (start, end, name) triples; start: remembers an open "start" line
    events, start = [], None
    # Go through the first log file line by line
    for line in txts[0].read_text().splitlines():
        # Split at commas and remove spaces: ["768", "00:00:00", "start", "name.wav", "0"]
        p = [s.strip() for s in line.split(",")]
        # Skip lines that are too short or are neither "start" nor "end"
        if len(p) < 4 or p[2] not in ("start", "end"):
            continue
        if p[2] == "start":
            # Clean the stimulus name: remove ".wav", then remove " Kopie..." at the end,
            # so "bk06pk06_7L Kopie.wav" and "bk06pk06_7L.wav" give the same name
            name = re.sub(
                r"\s*Kopie.*$", "", re.sub(r"\.wav$", "", p[3])
            )  # "7L Kopie.wav" -> "7L"
            # Debug output: shows which stimulus belongs to which file
            print("stim:", name, "file:", rhd_file)
            # Remember onset in seconds (sample number / sampling rate) and the name
            start = (int(p[0]) / fs, name)
        elif start is not None:
            # An "end" line closes the open "start": store (onset_s, offset_s, name)
            events.append((start[0], int(p[0]) / fs, start[1]))
            start = None
    return events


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


# =============================================================================
# 2: FILES + PROBE GEOMETRY
# Find all recordings in chronological order and describe where each
# recording channel sits on the 4-shank, 16-contact probe.
# =============================================================================
# Extract the recording time from the file name (last 13 characters of the part
# after the first "_" must look like yymmdd_HHMMSS)
def file_time(f):
    return datetime.strptime(Path(f).stem.split("_", 1)[-1][-13:], "%y%m%d_%H%M%S")


# All .rhd files of this recording, sorted by recording time (NOT by path name!)
ds = sorted(glob.glob(f"GP_finch/data/recording_{REC}/*/*/*.rhd"), key=file_time)
# Start time of each file in seconds relative to the first file (first file = 0)
trial_starts = np.array([(file_time(f) - file_time(ds[0])).total_seconds() for f in ds])
# Channel names of the first file are the reference; all other files must match
channels_ref = list(load_rhd_file(ds[0])["channel_names"])

# Probe layout: electrode number -> shank, position (x, y in micrometers) and
# the amplifier channel number it is wired to. y = depth along the shank.
electrodes = {
    1: {"shank": 0, "x": 0, "y": 0, "channel": 20},
    4: {"shank": 0, "x": 0, "y": 50, "channel": 23},
    2: {"shank": 0, "x": 0, "y": 100, "channel": 21},
    3: {"shank": 0, "x": 0, "y": 150, "channel": 22},
    5: {"shank": 1, "x": 125, "y": 0, "channel": 12},
    8: {"shank": 1, "x": 125, "y": 50, "channel": 15},
    6: {"shank": 1, "x": 125, "y": 100, "channel": 13},
    7: {"shank": 1, "x": 125, "y": 150, "channel": 14},
    9: {"shank": 2, "x": 250, "y": 0, "channel": 16},
    12: {"shank": 2, "x": 250, "y": 50, "channel": 19},
    10: {"shank": 2, "x": 250, "y": 100, "channel": 17},
    11: {"shank": 2, "x": 250, "y": 150, "channel": 18},
    13: {"shank": 3, "x": 375, "y": 0, "channel": 8},
    16: {"shank": 3, "x": 375, "y": 50, "channel": 11},
    14: {"shank": 3, "x": 375, "y": 100, "channel": 9},
    15: {"shank": 3, "x": 375, "y": 150, "channel": 10},
}

# Translate channel names (e.g. "A-020") to the row number in the data matrix:
# take the number after "-" and map it to the row index in channels_ref
row_of_channel = {int(n.split("-")[1]): i for i, n in enumerate(channels_ref)}
# Create an empty 2D probe with positions in micrometers
probe = Probe(ndim=2, si_units="um")
# Set contact positions (in the order of the dict), round contacts of 7.5 um radius,
# and the shank each contact belongs to (later used to sort each shank separately)
probe.set_contacts(
    positions=np.array(
        [[e["x"], e["y"]] for e in electrodes.values()], dtype="float64"
    ),
    shapes="circle",
    shape_params={"radius": 7.5},
    shank_ids=[str(e["shank"]) for e in electrodes.values()],
)
# Give every contact its electrode number as ID
probe.set_contact_ids([str(i) for i in electrodes])
# Link every contact to the data row (recording channel) that measures it
probe.set_device_channel_indices(
    [row_of_channel[e["channel"]] for e in electrodes.values()]
)

# =============================================================================
# 3: LOAD DATA
# For every file: load the voltage data, wrap it in a SpikeInterface recording,
# read the stimulus info, and collect one row of trial information.
# =============================================================================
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
# If this difference is large, the log marks something other than the real sound onset
print(
    f"Onset ADC - txt: median {diff_ms.median():.1f} ms, max |diff| {diff_ms.abs().max():.1f} ms"
)
# How many trials per stimulus (should be the same number for each)
print("Trials per stimulus:\n", tr["stim"].value_counts().to_string())

# =============================================================================
# 4: PREPROCESSING
# Glue files together, keep only the spike frequency band, drop broken
# channels, subtract noise that is common to all channels.
# =============================================================================
# Join all files into ONE long recording, so every unit gets one consistent ID
raw = si.concatenate_recordings(recs)
# Attach the probe. Depending on the SpikeInterface version this changes the object
# in place (returns None) or returns a new one; the next line handles both cases.
# group_mode="by_shank" creates the "group" property (one group per shank).
out = raw.set_probe(
    probe, group_mode="by_shank"
)  # in-place (None) or new object, depending on version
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
rec = rec.save(folder=OUT / "preprocessed")

# ----- Artifact check --------------------------------------------------------
# Average the signal around the stimulus onset across all trials. Random noise
# averages out; anything that happens in EVERY trial at the same time (e.g.
# electrical crosstalk from the speaker) stays visible as a sharp deflection at 0 ms.
# Number of samples per trial, cumulative end and start sample of every trial
# in the concatenated recording
n_s = tr["n_samples"].to_numpy()
cum_end = np.cumsum(n_s)
cum_start = cum_end - n_s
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
        (np.arange(len(m)) / fs - 0.01) * 1e3, m + 50 * np.arange(m.shape[1]), lw=0.7
    )
    # Red line marks the onset
    plt.axvline(0, c="r")
    plt.xlabel("ms rel. onset")
    plt.title("Trial average around onset (artifact check)")
    plt.savefig(OUT / "onset_artifact_check.png", dpi=120)
    plt.close()

# =============================================================================
# 5: SPIKE SORTING (MountainSort5, separately for each shank)
# Detects spikes and groups them by waveform shape into "units".
# =============================================================================
# Delete an older sorting result, otherwise the sorter refuses to write
shutil.rmtree(OUT / "sorting_raw", ignore_errors=True)
sorting = si.run_sorter_by_property(
    "mountainsort5",
    rec,
    # Sort every value of the "group" property (= every shank) on its own
    grouping_property="group",
    folder=str(OUT / "sorting_raw"),
    # Scheme 2: learn the clusters on a representative subset, then assign all spikes
    scheme="2",
    filter=False,  # already filtered
    # Only negative deflections count as spikes
    detect_sign=-1,
    # A spike must be 5.5 x the noise level deep
    detect_threshold=5.5,
    # Peaks closer than 0.5 ms are treated as the same event
    detect_time_radius_msec=0.5,
    # scheme2_detect_channel_radius=150,  # use all 4 contacts of the shank (150 µm span)
)


# =============================================================================
# 6: QUALITY METRICS -> SINGLE UNIT (SU) vs MULTI-UNIT (MU)
# The "analyzer" computes extra info per unit (waveforms, templates, amplitudes)
# and from that the quality metrics used to decide how clean each unit is.
# =============================================================================
# Analyzer = container for all per-unit analyses; sparse=True means each unit is
# only evaluated on the channels near it (faster, less noise)
an = si.create_sorting_analyzer(sorting, rec, sparse=True, format="memory")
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
# A unit counts as single unit only if ALL four criteria are met:
# clear signal, few refractory violations, present throughout, few missed spikes
qm["single_unit"] = (
    (qm["snr"] > 4)
    & (qm["rp_contamination"] < 0.1)
    & (qm["presence_ratio"] > 0.9)
    & (qm["amplitude_cutoff"] < 0.1)
)  # NaN -> False -> multi-unit
# Remember which shank each unit comes from
qm["shank"] = sorting.get_property("group")
qm.to_csv(OUT / "quality_metrics.csv")
print(f"{int(qm['single_unit'].sum())} single units of {len(qm)} units")

# Save the whole analyzer so the plotting script can load it without re-sorting
an_folder = OUT / "sorting_analyzer"
shutil.rmtree(an_folder, ignore_errors=True)
an.save_as(folder=an_folder, format="binary_folder")

# =============================================================================
# 7: SPIKE TABLE -> CSV
# One row per spike: which unit, which trial/stimulus, and when it happened in
# three time references (trial start, stimulus onset, first file).
# =============================================================================
# Per-trial arrays for fast lookup by trial index
dur, onset, stim = (
    tr["duration_s"].to_numpy(),
    tr["onset_s"].to_numpy(),
    tr["stim"].to_numpy(),
)
# Amplitude of every spike, as a dict {unit_id: array} (segment 0 = the only segment)
amps = an.get_extension("spike_amplitudes").get_data(outputs="by_unit")[0]
frames = []
for u in sorting.unit_ids:
    # Spike positions of this unit as sample numbers in the concatenated recording
    smp = sorting.get_unit_spike_train(unit_id=u, segment_index=0)
    # Which trial does each spike belong to? cum_end holds the end sample of each
    # trial, so searchsorted(..., side="right") gives the first trial that ends after the spike
    k = np.searchsorted(cum_end, smp, side="right")  # trial index per spike
    # Spike time in seconds since the start of ITS trial
    t = (smp - cum_start[k]) / fs
    # Keep only spikes at least EDGE_S away from both file borders
    keep = (t > EDGE_S) & (t < dur[k] - EDGE_S)
    k, t = k[keep], t[keep]
    frames.append(
        pd.DataFrame(
            {
                "unit_id": u,
                "shank": qm.loc[u, "shank"],
                "single_unit": bool(qm.loc[u, "single_unit"]),
                "trial": k,
                "stim": stim[k],
                # seconds since start of the trial file
                "t_trial_s": t,
                "t_rel_onset_s": t - onset[k],  # 0 = stimulus onset
                # seconds since the start of the first file (whole session)
                "t_abs_s": trial_starts[k] + t,
                # spike amplitude (absolute value, µV), same filter as above
                "amplitude_uV": np.abs(amps[u][keep]),
            }
        )
    )

# Stack all units into one table and save (rows = spikes)
df = pd.concat(frames, ignore_index=True)
df.to_csv(OUT / f"spike_times_{REC}.csv", index=False)
print(f"{df['unit_id'].nunique()} units, {len(df)} spikes saved -> {OUT}")
