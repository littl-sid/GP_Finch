# 1. Terms

| Term                    | Meaning, explained simply                                                                                                                                                     |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Electrode / contact** | One recording site -> here 16 per recording/Session                                                                                                                           |
| **Shank**               | One prong of the electrode. 4 shanks with 4 contacts each -> contact spacing 50 µm, shank spacing 125 µm.                                                                     |
| **Trial**               | One run = one `.rhd` file = one stimulus with some pause before and after.                                                                                                    |
| **Stimulus / onset**    | The played sound -> Onset = the moment it starts.                                                                                                                             |
| **Unit**                | A group of spikes that look alike -> Ideally = one neuron                                                                                                                     |
| **SU (single unit)**    | A unit where we are fairly sure it is exactly one neuron                                                                                                                      |
| **MU (multi-unit)**     | A unit that probably contains several neurons or background activity. It is not discarded, only labelled differently                                                          |
| **Spike sorting**       | Sorting spikes into units. like: multiple microphones in a room with many speakers. You recognise speakers by their voice (shape) and by how loud they are on each microphone |
| **Cluster**             | result of sorting -> Each cluster becomes unit                                                                                                                                |
| **Template**            | The average spike shape of a unit on every channel -> fingerprint                                                                                                             |
| **Refractory period**   | After a spike, a neuron cannot fire again for ~1–2 ms. Two spikes less than 1.5 ms apart within one unit are a warning sign that two neurons are mixed together.              |
| **ISI**                 | Inter-spike interval = time between two spikes                                                                                                                                |
| **Reference**           | Subtracting noise that appears on all channels at the same time.                                                                                                              |
| **fun.x**               | Function loaded from `spso.func.py`                                                                                                                                           |

# 2. Spike Sorting
### Settings:
- ALIGN = "txt"` or `"adc"` -> determines which time counts as 0 later
---
### Module 1: Read files and determine stimulus times
**What**:
 (`fun.load_data`, `fun.read_stim_log`, `fun.find_stim`)
- All `.rhd` files of the recording sorted **by recording time**, not file name -> time is in the file name (`yymmdd_HHMMSS`) -> `fun.file_time` reads it
- For each file, voltage data loaded (16 channels, in µV) and wrapped into SpikeInterface object
- For each file, the stimulus time is determined in 2 ways:
    - `read_stim_log`: from `.txt` file of playback software (lines `sample, time, start|end, name.wav`). Sample number divided by 30000 = seconds. The name is cleaned
    - `find_stim`: from recorded audio signal (ADC channel) -> An envelope is computed and a threshold crossing = sound is playing.
- One row per trial goes into `trials.csv` (stimulus name, onset/offset from txt and from ADC, duration, number of stimuli found).
**Notes:**
- Spike times only useful relative to stimulus onset -> timing accuracy important for every other analysis
- Safety checks (`assert`): all files must have the same channel names and the same sampling rate. Otherwise gluing them together would be silently wrong.
- Trials without a found name get `"unknown"`-> .txt file is probably missing. This is still used for spike sorting but will be excluded in analysis, because the kind of stimulus is missing.

### Module 2: Probe (where does each channel sit?)
**What:**
dictionary `electrodes` describes, for each of the 16 contacts: shank, position (x, y in µm), and which amplifier channel it is wired to. From this`Probe` object is built that assigns location and shank to each data channel.
**Notes:**
- sorter must know which channels belong together and how far apart they are.
- The shank group is needed by the sorting to sort each shank separately.
- The mapping channel name → row in the data matrix (`row_of_channel`) makes sure that position and data really match. A mistake here would assign the whole result wrongly
### Module 3: Loading
**What:**
 intermediate loading from previous steps -> modularising

### Module 4: Preprocessing 
**What:**
`fun.preprocess`
1. **Attach probe** (`set_probe(..., group_mode="by_shank")`)  -> every channel has a property `group` = shank
2. **Bandpass 300–6000 Hz** -> Slow fluctuations (breathing, movement, field potentials) lie below 300 Hz, high-frequency noise above 6000 Hz. Spikes lie in between
3. **Find broken channels** (`detect_bad_channels`, method `std`, threshold 5 MAD) -> channel that is much noisier than the rest would spoil the result -> we found none so far (I think)
4. **Common median reference.** At every time point the median across all channels is subtracted. Disturbances that occur everywhere at once (mains hum, movement) disappear. Spikes are local and stay. The **median** instead of the mean is more robust because a strong spike on one channel does not distort it. It is global over all 16 channels because with only 4 channels per shank the median would be unstable.
-> everything is saved as `preprocessed/` so the sorter can access it quickly

**Notes:**
-> The filter runs **after** gluing the trials together. At every trial boundary the signal has a jump, and the filter briefly produces an artifact there. Countermeasure so far: spikes closer than `EDGE_S = 0.1 s` to a file boundary are discarded **in the spike table**. The sorter and the quality metrics still see these edge regions, though. This is acceptable because there is 1 s of baseline at the edges, but its a compromise.

### Module 5: Artifact check
**What:** 
`fun.artifact_check`
-> For every trial the function cuts out 10 ms before to 50 ms after onset, averages across all trials and plots it -> see if there is an onset artifact

**Notes:** 
Noise and spikes are not locked to the onset and average out. Electrical crosstalk from the loudspeaker happens in **every** trial at the same time and stays in the average as a sharp deflection at 0 ms. If that were the case, false "units" could arise that only "fire" at stimulus onset.

### Module 6: Spike sorting (MountainSort5)

```python
si.run_sorter_by_property(
    "mountainsort5", rec, grouping_property="group",
    scheme="2", filter=False, detect_sign=-1,
    detect_threshold=5.5, detect_time_radius_msec=0.5,
    scheme2_detect_channel_radius=150,
)
```

**What the algorithm does** (according to terminal):
1. **Detection** -> looks for places where signal goes deeper than 5.5 times the noise.
2. **Cutting out** -> Around every hit, a short snippet is cut out across all 4 channels of the shank.
3. **Reduce (PCA)** and **cluster (Isosplit)** -> Similar snippets form a cluster. The algorithm decides the number of clusters itself; each cluster becomes a unit.
4. **Scheme 2** -> Clustering first happens only on a 300 s excerpt ("training") -> then its applied to the rest

**Notes:**
Manu checked this with his code I guess, so I wont change anything

| Parameter                           | Reason                                                                                                                                          |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `grouping_property="group"`         | shanks are 125 µm apart, the contacts only 50 µm. Cells are almost only seen by one shank. Sorting each shank separately is simpler and cleaner |
| `filter=False`                      | Already filtered in Module 4                                                                                                                    |
| `detect_sign=-1`                    | Spikes are negative deflections in our data                                                                                                     |
| `detect_threshold=5.5`              | Common default. Higher = fewer but cleaner spikes                                                                                               |
| `detect_time_radius_msec=0.5`       | Events closer than 0.5 ms count as the same spike                                                                                               |
| `scheme2_detect_channel_radius=150` | This is I think what Manu meant to change, what he showed us in the plot                                                                        |
-> The result is saved as `sorting_saved/`
-> sorter is **not deterministic**. -> new sorting may give slightly different units -> SU count and the individual units should therefore be reported as "the result of this run"

### Module 7: Quality Metrics
#### A: Clean up units
**What:
`fun.clean_units`
- **Merge oversplits within a shank** -> Two units are merged if both True:
	- Their templates are almost the same (`template_similarity >= min_sim = 0.9`).
	- The merged spike train has **no refractory violations** (fraction of ISIs < 1.5 ms is below `max_viol = 0.015`).
- **Remove duplicates between shanks** -> same cell can be seen by two shanks
	- because each shank is sorted separately, two units arise -> both fire practically **at the same time** (±`win_ms = 0.3 ms`)
	- If the fraction of simultaneous spikes is above `min_frac = 0.3` and more than `min_ratio = 5` times as high as chance -> unit with the **smaller amplitude** is removed (merging would be the same spike twice)
-> New sorting is saved (`sorting_clean/`); the property `group` is set again (the quality metrics need it). The console prints every candidate with numbers and at the end `29 Units -> 25 Units`.

**Notes:**
- sorter does not know the difference between "good" and "bad" and likes to split one cell into several units (**oversplit**)
- On template plots (if we would do this, this is actually done afterwards) -> units with almost identical shape
- If they were left separate, the same cell would count multiple times as an SU. -> dissorts analysis -> That is why cleaning happens **before** the metrics.
- thresholds are guessed values not literature values
#### B: Quality metrics and SU/MU 
**What:**
`fun.quality`
- analyzer -> stores waveforms, templates, noise level and the amplitude of each spike per unit
- From this, SpikeInterface computes metrics per unit:

| Parameter                              | What it detects                                                                                           |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `snr`                                  | How strongly does the unit stand out from the noise?                                                      |
| `rp_contamination`, `isi_violations_*` | Spikes within the refractory period, i.e. several cells mixed in one unit.                                |
| `amplitude_cutoff`                     | How many spikes probably lie below the detection threshold and are missing? A cut-off unit is incomplete. |
| `presence_ratio`                       | In what fraction of the recording is the unit active? Detects "cell disappears".                          |
| `firing_rate`                          | Mean firing rate (Hz).                                                                                    |
**current SU rule** (in `fun.quality`):
-> can bechanged/expanded, ...
```python
qm["single_unit"] = (
    (qm["rp_contamination"] < 0.1)
    & (qm["amplitude_cutoff"] < 0.1)
    # & (qm["n_spikes"] > 300)     # currently commented out
)
```
-> A unit is an SU if it has **few refractory violations** and **few missing spikes**
-> If a value is missing (NaN), the condition counts as not met -> MU

-> `quality_metrics.csv` and the whole analyzer (`sorting_analyzer/`) saved so that the plot script can load them 

**Notes:**
- There is **no universal** SU definition ->Thresholds are conventions that vary 
- `rp_contamination` is unreliable with few spikes
- Unit with a very high SNR and only 1 violation can get `rp_contamination = 1.0` and fail, even though it might be clean.

### Module 8: Spike table
**What:** 
For each unit, gets the list of spike times (one row per spike):
1. **Which trial** -> `np.searchsorted(cum_end, smp, side="right")` finds, for every spike, the trial it lies in.
2. **Time within the trial** -> `t = (smp - cum_start[k]) / fs`. Samples minus the trial start, divided by the sampling rate = seconds
3. **Remove edges** -> Spikes closer than `EDGE_S = 0.1 s` to the start or end of the trial are discarded (filter artifacts, jump).
4. **Three time references** 
    - `t_trial_s`: seconds since trial start,
    - `t_rel_onset_s`: seconds relative to stimulus onset (**0 = onset**, needed for raster and PSTH),
    - `t_abs_s`: seconds since the first file (for stability over the session).
5. Also per spike: unit ID, shank, whether SU, trial, stimulus name, amplitude (µV, absolute value).
-> Everything is joined into `spike_times_<REC>.csv`. This is the file for further analysis.

---
# 3. Weaknesses
1. **The sorter is not deterministic.** The number of units and individual units can vary between runs. The result applies to the saved run. To show stability, you would need several runs and a comparison (we don't have time for that).
2. **Filtering after gluing.** Artifacts at file boundaries are only removed in the spike table (`EDGE_S`), not for the sorter and the metrics.
3. **Only the first stimulus per file** is stored in `trials.csv`. Files with several stimuli (would not work here (but is not a problem for us)
4. **Thresholds are conventions or starting values, not based limits.** 
5. **`rp_contamination` is unreliable with few spikes.** But we should have enough spikes. 
6. **The fixed `max_viol` value** in `clean_units` ignores the firing rate. A rate-dependent threshold would be cleaner (but still no time. its GP chill).
7. **Only 4 contacts per shank (50 µm spacing).** Little spatial information from the electrode
8. **The artifact check is only a control** and depends on the accuracy of the onset -> but we don't even look at it/need it

---
# 4. FAQ
**"How do you know a unit is a single cell?"**
We don't, with certainty. We use indicators: few spikes in the refractory period (no two cells mixed) and few cut-off amplitudes (completely captured). 

**"Why are there so many MUs?"** 
The sorter has to assign every spike to some group. Weak background activity forms its own clusters, and with 4 contacts similar cells can hardly be separated.

**"How reproducible is this?"** 
The sorter varies slightly between runs. That is why one run is saved and everything else is derived from it. The more stable, large units usually reappear. This could be shown with several runs and a comparison, which we don't have time for.

**"Why were the thresholds chosen like this?"** 
As reasoned starting values. The SU threshold for `rp_contamination` lies in a natural gap of the values, and superfluous criteria were removed. The selection should be backed up by looking at the plots of borderline cases.

**"How accurate is the time relative to the stimulus?"** 
Determined independently from txt and ADC; the difference is printed to the console (`Onset ADC - txt`). The source used can be chosen via `ALIGN`.

**"What was preprocessed?"** 
Bandpass 300–6000 Hz, common median reference across all 16 channels, defective channels would be removed (I think none found so far).
