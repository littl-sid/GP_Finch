import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import json

import spikeinterface.full as si
from intan.io import load_rhd_file
from probeinterface import Probe

import spso_func as fun

# ----- SETTINGS ------------------------------
np.random.seed(0)

# Recording Session: [1, 3, 5, 8, 15] -> HVC, 15 is mMAN
REC_LIST = [1, 3, 5, 8, 15]

for REC in REC_LIST:
    # Stimulus onset to use for all time alignment:
    ALIGN = "adc"  # or "txt"
    EDGE_S = 0.1  # drop spikes this close to file borders (filter transients / jump)
    BIN_S = 0.05  # PSTH bin width (s)

    # Output folder; create it (and parents) if it does not exist yet
    OUT = Path(f"GP_finch/sorting_results/rec_{REC}")
    OUT.mkdir(parents=True, exist_ok=True)

    CH_FILE = OUT / "channels_ref.json"

    # ----- RUN MODULES ------------------------------
    mod_1 = True
    mod_4 = True
    mod_5 = True
    mod_6 = True
    mod_7 = True
    mod_8 = True

    if mod_6 and not (mod_7 and mod_8):
        print("WARNING: new sorting but metrics and spike tables old!")

    # ==================================================
    # 1. FILES
    # ==================================================
    if mod_1:
        # All .rhd files of this recording, sorted by recording time (not path name)
        ds = sorted(
            glob.glob(f"GP_finch/data/recording_{REC}/*/*/*.rhd"), key=fun.file_time
        )
        trial_starts = np.array(
            [(fun.file_time(f) - fun.file_time(ds[0])).total_seconds() for f in ds]
        )
        channels_ref = list(load_rhd_file(ds[0])["channel_names"])
        CH_FILE.write_text(json.dumps(channels_ref))
        recs, tr = fun.load_data(ds, channels_ref, trial_starts, OUT, ALIGN)
        fun.save_data_loaded(recs, tr, OUT)

    # ==================================================
    # 2. PROBE
    # ==================================================

    # Channel names of the first file are the reference; all other files must match
    channels_ref = json.loads(CH_FILE.read_text())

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

    # ==================================================
    # 3. LOAD TRIALS
    # ==================================================
    tr = pd.read_csv(OUT / "trials.csv")
    trial_starts = tr["start_s"].to_numpy()

    # ==================================================
    # 4. PREPROCESSING
    # ==================================================

    # Glue files together, keep only the spike frequency band, drop broken channels,
    # subtract noise that is common to all channels.
    if mod_4:
        raw, tr = fun.load_saved_loaded(OUT)
        fun.preprocess(raw, probe, OUT)

    rec = si.load(OUT / "preprocessed")
    fs = rec.sampling_frequency

    # ==================================================
    # 5. ATIFACT CHECK
    # ==================================================

    if mod_5:
        # Average the signal around the stimulus onset across all trials. Random noise
        # averages out; anything that happens in EVERY trial at the same time (e.g.
        # electrical crosstalk from the speaker) stays visible as a sharp deflection at 0 ms.
        # Number of samples per trial, cumulative end and start sample of every trial
        # in the concatenated recording
        # only some plotting -> check
        fun.artifact_check(rec, tr, fs, OUT)

    # ==================================================
    # 6. SPIKE SORTING
    # ==================================================

    if mod_6:
        # Delete an older sorting result, otherwise the sorter refuses to write
        shutil.rmtree(OUT / "sorting_raw", ignore_errors=True)
        sorting = si.run_sorter(
            "mountainsort5",
            rec,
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
            scheme2_phase1_detect_channel_radius=150,  # Phase 1 (Training)
            scheme2_detect_channel_radius=150,  # Phase 2 (alle Spikes)
        )

        shutil.rmtree(OUT / "sorting_saved", ignore_errors=True)
        sorting.save(folder=OUT / "sorting_saved")
        shutil.rmtree(OUT / "sorting_saved", ignore_errors=True)
        sorting.save(folder=OUT / "sorting_saved")

    # ==================================================
    # 7. QUALITY METRICS
    # ==================================================
    # Merge Single Units
    # Analyzer = container for all per-unit analyses; sparse=True means each unit is
    # only evaluated on the channels near it (faster, less noise)

    # sorting = si.load(OUT / "sorting_saved")

    # if mod_7:
    #     an = si.create_sorting_analyzer(sorting, rec, sparse=True, format="memory")
    #     qm = fun.quality(an, sorting, OUT)
    # else:
    #     an = si.load_sorting_analyzer(OUT / "sorting_analyzer")
    #     qm = pd.read_csv(OUT / "quality_metrics.csv", index_col=0)

    if mod_7:
        sorting = si.load(OUT / "sorting_saved")
        sorting = fun.clean_units(sorting, rec, fs)
        sorting.save(
            folder=OUT / "sorting_clean", overwrite=True
        )  # gemergtes Sorting merken
        an = si.create_sorting_analyzer(sorting, rec, sparse=True, format="memory")
        qm = fun.quality(an, sorting, OUT)
    else:
        sorting = si.load(OUT / "sorting_clean")
        an = si.load_sorting_analyzer(OUT / "sorting_analyzer")
        qm = pd.read_csv(OUT / "quality_metrics.csv", index_col=0)

    # ==================================================
    # 8. SPIKE TABLE
    # ==================================================

    if mod_8:
        n_s, cum_start, cum_end = fun.trial_bounds(tr)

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
