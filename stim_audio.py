"""
stim_audio.py: everything that has to do with the stimulus SOUND (shared by main_plot.py,
syl_main.py, plot_boxplots.py, and plot_syl.py).

  * ADC channel of the .rhd files -> trial-averaged spectrogram + envelope, cached in
    rec_X/stim_cache.npz (the slow part: loading the .rhd files)
  * stimulus wav + not.mat (syllable labels, onsets, offsets)  ->  aligned to the neural time
    axis (= time relative to onset_s, the same axis as all spike times):
        t_neural = t_wav + shift
    `shift` is found by cross-correlating the amplitude envelope of the wav with the
    envelope of the stimulus recorded on the ADC channel (the wav is the same sound
    that was played, only the start is cut off / the end is different).
  * drawing syllable labels above a spectrogram (like in song.py)
"""

from __future__ import annotations

import difflib
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve, spectrogram

import figure_config as fc
import settings as sett

CACHE_PARTS = ["env_t", "env", "spec_t", "spec_f", "spec_S"]


# ==================================================
# 1. ENVELOPE / SPECTROGRAM HELPERS
# ==================================================
def envelope(x, fs: float) -> np.ndarray:
    """Smooth amplitude envelope at sett.ENV_FS (index i <-> time (i + 0.5) / ENV_FS).
    sqrt-compressed so that weak syllables also count."""
    x = np.abs(np.asarray(x, float) - np.median(x))
    idx = np.floor(np.arange(len(x)) / fs * sett.ENV_FS).astype(int)
    n = idx[-1] + 1
    env = np.bincount(idx, weights=x, minlength=n) / np.maximum(
        np.bincount(idx, minlength=n), 1
    )
    env = gaussian_filter1d(env, sett.ENV_SMOOTH_S * sett.ENV_FS)
    return np.sqrt(env)


def spec_db(sig, fs, nperseg, noverlap):
    """(times, freqs in kHz, power in dB) of the band SPEC_F_MIN_HZ..SPEC_F_MAX_HZ."""
    nperseg = min(nperseg, len(sig))
    noverlap = min(noverlap, max(0, nperseg - 1))
    freqs, times, Sxx = spectrogram(
        sig, fs=fs, nperseg=nperseg, noverlap=noverlap, scaling="density"
    )
    S = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
    m = (freqs >= sett.SPEC_F_MIN_HZ) & (freqs <= sett.SPEC_F_MAX_HZ)
    return times, freqs[m] / 1000.0, S[m]


def ncc_slide(tpl, sig) -> np.ndarray:
    """Pearson correlation of `tpl` with every window of `sig` of the same length."""
    tpl, sig = np.asarray(tpl, float), np.asarray(sig, float)
    n = len(tpl)
    if n < 3 or len(sig) < n:
        return np.full(max(len(sig) - n + 1, 0), np.nan)
    tz = tpl - tpl.mean()
    tn = np.sqrt((tz**2).sum())
    if tn < 1e-12:
        return np.full(len(sig) - n + 1, np.nan)
    num = fftconvolve(sig, tz[::-1], mode="valid")
    c1, c2 = np.r_[0, np.cumsum(sig)], np.r_[0, np.cumsum(sig**2)]
    s1, s2 = c1[n:] - c1[:-n], c2[n:] - c2[:-n]
    var = np.maximum(s2 - s1**2 / n, 1e-12)
    return num / (tn * np.sqrt(var))


# ==================================================
# 2. ADC CACHE (spectrogram + envelope of the stimulus as recorded in the .rhd files)
# ==================================================
def _signature(xlo, xhi) -> np.ndarray:
    return np.array(
        [
            sett.ADC_CHANNEL_IDX,
            sett.SPEC_F_MIN_HZ,
            sett.SPEC_F_MAX_HZ,
            sett.SPEC_NPERSEG,
            sett.SPEC_NOVERLAP,
            sett.ENV_FS,
            sett.ENV_SMOOTH_S,
            sett.N_TRIALS_AVG,
            xlo,
            xhi,
        ],
        float,
    )


def decide_recompute(cache_paths: list[Path]) -> bool:
    """sett.RECOMPUTE_CACHE decides; None = ask once."""
    if sett.RECOMPUTE_CACHE is not None:
        return bool(sett.RECOMPUTE_CACHE)
    if not any(p.exists() for p in cache_paths):
        return True
    try:
        ans = input("Stimulus caches found. Recompute from the .rhd files? [y/N]: ")
    except EOFError:
        return False
    return ans.strip().lower() in {"j", "ja", "y", "yes"}


def compute_stim_entry(trials_df: pd.DataFrame, xlo: float, xhi: float):
    """Mean spectrogram (dB) and mean envelope of the ADC signal, aligned to onset_s = 0."""
    from intan.io import load_rhd_file  # only needed here (slow part)

    envs, specs, spec_t, spec_f = [], [], None, None
    n_env = int(round((xhi - xlo) * sett.ENV_FS))
    used = 0
    why: dict[str, int] = {}
    for _, row in trials_df.iterrows():
        if used >= sett.N_TRIALS_AVG:
            break
        path, onset = Path(str(row["file"])), float(row["onset_s"])
        if not path.exists() or not np.isfinite(onset):
            why["rhd file not found / no onset"] = (
                why.get("rhd file not found / no onset", 0) + 1
            )
            if len(why) == 1 and why["rhd file not found / no onset"] == 1:
                print(f"    e.g. missing: {path.resolve()}")
            continue
        try:
            f = load_rhd_file(path)
        except Exception as e:
            why[f"load_rhd_file failed: {e!r}"] = (
                why.get(f"load_rhd_file failed: {e!r}", 0) + 1
            )
            continue
        fs = float(f["fs"])
        adc = np.asarray(f.get("board_adc_data", []), float)
        sig = (
            adc
            if adc.ndim == 1
            else (
                adc[sett.ADC_CHANNEL_IDX]
                if adc.ndim == 2 and adc.shape[0] > sett.ADC_CHANNEL_IDX
                else None
            )
        )
        if sig is None:
            why["no ADC channel in file"] = why.get("no ADC channel in file", 0) + 1
            continue
        # envelope (computed on the whole file, then cut)
        env_full = envelope(sig, fs)
        i0 = int(round((onset + xlo) * sett.ENV_FS))
        seg = np.full(n_env, np.nan)
        a, b = max(0, i0), min(len(env_full), i0 + n_env)
        if b > a:
            seg[a - i0 : b - i0] = env_full[a:b]
        envs.append(seg)
        # spectrogram of the same window (zero padded outside the file)
        s0, s1 = int(np.floor((onset + xlo) * fs)), int(np.ceil((onset + xhi) * fs))
        raw = np.zeros(max(1, s1 - s0))
        a, b = max(0, s0), min(len(sig), s1)
        if b > a:
            raw[a - s0 : b - s0] = sig[a:b]
        if len(raw) < 64:
            continue
        t, fr, S = spec_db(raw, fs, sett.SPEC_NPERSEG, sett.SPEC_NOVERLAP)
        if spec_t is None:
            spec_t, spec_f = xlo + t, fr
        if S.shape == (len(spec_f), len(spec_t)):
            specs.append(S)
        used += 1
    if not specs or not envs:
        print(f"    ADC extraction FAILED: {why or 'no trials'}")
        return None
    return dict(
        env_t=xlo + (np.arange(n_env) + 0.5) / sett.ENV_FS,
        env=np.nanmean(np.stack(envs), axis=0),
        spec_t=spec_t,
        spec_f=spec_f,
        spec_S=np.mean(np.stack(specs), axis=0),
    )


def get_stim_cache(rec_dir: Path, tr: pd.DataFrame, keys, xlo, xhi, recompute=False):
    """{key: dict(env_t, env, spec_t, spec_f, spec_S) | None}. Missing keys are computed
    and added to rec_dir/stim_cache.npz."""
    path = Path(rec_dir) / "stim_cache.npz"
    sig = _signature(xlo, xhi)
    store: dict[str, np.ndarray] = {}
    if path.exists() and not recompute:
        try:
            with np.load(path, allow_pickle=False) as d:
                if (
                    "_sig" in d
                    and d["_sig"].shape == sig.shape
                    and np.allclose(d["_sig"], sig)
                ):
                    store = {k: d[k] for k in d.files if k != "_sig"}
        except Exception:
            store = {}
    out, changed = {}, False
    for key in keys:
        names = [f"{key}__{p}" for p in CACHE_PARTS]
        if all(n in store for n in names):
            out[key] = {p: store[f"{key}__{p}"] for p in CACHE_PARTS}
            continue
        print(
            f"  computing stimulus spectrogram/envelope for {key} (loading .rhd files)"
        )
        entry = compute_stim_entry(sett.match_trials_for_stim(tr, key), xlo, xhi)
        out[key] = entry
        if entry is not None:
            for p in CACHE_PARTS:
                store[f"{key}__{p}"] = entry[p]
            changed = True
    if changed or (recompute and store):
        np.savez_compressed(path, _sig=sig, **store)
    return out


# ==================================================
# 3. STIMULUS WAV + NOT.MAT  ->  SYLLABLES IN NEURAL TIME
# ==================================================
def raw_stim_name(tr: pd.DataFrame, key: str) -> str | None:
    sub = sett.match_trials_for_stim(tr, key)
    return None if len(sub) == 0 else str(sub["stim"].value_counts().index[0])


def find_stim_files(raw: str):
    """(wav, not.mat) of a real stimulus name, or (None, None)."""
    if raw in sett.STIM_AUDIO_FILES:
        d = sett.STIM_AUDIO_FILES[raw]
        return Path(d["wav"]), Path(d["notmat"])
    base = sett.STIM_AUDIO_DIR
    wav = base / f"{raw}.wav"
    for nm in (f"{raw}_wav_not.mat", f"{raw}.wav.not.mat", f"{raw}.not.mat"):
        if (base / nm).exists() and wav.exists():
            return wav, base / nm
    return None, None


def load_notmat(path: Path):
    m = sio.loadmat(path, squeeze_me=True)
    labels = str(m["labels"])
    on = np.atleast_1d(m["onsets"]).astype(float) / 1000.0  # ms -> s
    off = np.atleast_1d(m["offsets"]).astype(float) / 1000.0
    return labels, on, off


def load_wav(path: Path):
    sr, y = wavfile.read(path)
    y = y.astype(float)
    return sr, (y.mean(axis=1) if y.ndim > 1 else y)


def align_wav_to_adc(wav_env, on, off, env_t, env):
    """Cross-correlate the part of the wav that contains the syllables with the ADC envelope.
    Returns (shift in s, correlation) with t_neural = t_wav + shift."""
    fs = sett.ENV_FS
    i0 = max(int(round((on.min() - sett.ALIGN_MARGIN_S) * fs)), 0)
    i1 = min(int(round((off.max() + sett.ALIGN_MARGIN_S) * fs)), len(wav_env))
    tpl = wav_env[i0:i1]
    sig = np.nan_to_num(env, nan=np.nanmin(env))
    sc = ncc_slide(tpl, sig)
    if len(sc) == 0 or not np.isfinite(sc).any():
        return np.nan, np.nan
    j = int(np.nanargmax(sc))
    return float(env_t[0] - 0.5 / fs + j / fs - i0 / fs), float(sc[j])


def syllable_ncc(wav_env, on, off, shift, env_t, env):
    """Per-syllable control: correlation of wav and ADC envelope inside each syllable."""
    fs = sett.ENV_FS
    out = np.full(len(on), np.nan)
    for k, (a, b) in enumerate(zip(on, off)):
        w0, w1 = int(round(a * fs)), int(round(b * fs))
        e0 = int(round((a + shift - (env_t[0] - 0.5 / fs)) * fs))
        e1 = e0 + (w1 - w0)
        if w0 < 0 or w1 > len(wav_env) or e0 < 0 or e1 > len(env) or w1 - w0 < 3:
            continue
        x, y = wav_env[w0:w1], env[e0:e1]
        if np.std(x) > 0 and np.std(y) > 0 and np.isfinite(y).all():
            out[k] = np.corrcoef(x, y)[0, 1]
    return out


def map_to_ref(ref_labels: str, labels: str, reverse: bool = False) -> np.ndarray:
    """For every syllable of a stimulus: index of the corresponding syllable of the reference
    stimulus (-1 = none, e.g. deleted / new). Sequence alignment of the label strings, so
    repeated labels (...kllke...kllke...) and deleted chunks are handled correctly."""
    n_ref = len(ref_labels)
    a = ref_labels[::-1] if reverse else ref_labels
    sm = difflib.SequenceMatcher(None, a, labels, autojunk=False)
    out = np.full(len(labels), -1, int)
    for blk in sm.get_matching_blocks():
        for d in range(blk.size):
            i = blk.a + d
            out[blk.b + d] = (n_ref - 1 - i) if reverse else i
    return out


def build_syllables(tr: pd.DataFrame, key: str, cache_entry):
    """Syllable table of one stimulus in neural time + wav spectrogram in neural time.
    Returns (DataFrame | None, wav_spec | None, info dict)."""
    raw = raw_stim_name(tr, key)
    info = dict(key=key, raw=raw, shift=np.nan, ncc=np.nan)
    if raw is None:
        return None, None, info
    wav, notmat = find_stim_files(raw)
    if wav is None or not notmat.exists() or not wav.exists():
        d = sett.STIM_AUDIO_DIR
        print(f"  {key}: NO wav / not.mat found for stimulus name '{raw}' -> skipped")
        print(f"    looked in: {d.resolve()}  (folder exists: {d.exists()})")
        print(
            f"    expected : {raw}.wav  +  {raw}_wav_not.mat  (or .wav.not.mat / .not.mat)"
        )
        if d.exists():
            near = sorted(
                p.name for p in d.iterdir() if raw.lower()[:6] in p.name.lower()
            )[:8]
            print(f"    files in that folder that look similar: {near or 'none'}")
        return None, None, info
    if cache_entry is None:
        print(f"  {key}: no ADC envelope -> skipped")
        return None, None, info
    labels, on, off = load_notmat(notmat)
    keep = np.array([c not in sett.IGNORE_LABELS for c in labels], bool)
    if not (len(labels) == len(on) == len(off)) or len(labels) == 0:
        print(f"  {key}: labels/onsets/offsets do not match in length -> skipped")
        return None, None, info
    sr, y = load_wav(wav)
    wav_env = envelope(y, sr)
    shift, ncc = align_wav_to_adc(
        wav_env, on, off, cache_entry["env_t"], cache_entry["env"]
    )
    info.update(shift=shift, ncc=ncc, wav=str(wav), notmat=str(notmat))
    if not np.isfinite(shift):
        print(f"  {key}: alignment failed (ADC window shorter than the stimulus?)")
        return None, None, info
    flag = "" if ncc >= sett.MIN_NCC else "   <-- LOW, check the qc figure!"
    print(
        f"  {key}: wav -> neural time shift {shift:+.3f} s, correlation {ncc:.2f}{flag}"
    )

    s_ncc = syllable_ncc(
        wav_env, on, off, shift, cache_entry["env_t"], cache_entry["env"]
    )
    df = pd.DataFrame(
        dict(
            stim=key,
            raw_stim=raw,
            syl_idx=np.arange(len(labels)),
            label=list(labels),
            wav_on_s=on,
            wav_off_s=off,
            t_on_s=on + shift,
            t_off_s=off + shift,
            ncc=s_ncc,
            used=keep,
        )
    )
    t, f, S = spec_db(y, sr, sett.WAV_SPEC_NPERSEG, sett.WAV_SPEC_NOVERLAP)
    wav_spec = dict(t=t + shift, f=f, S=S)
    info["wav_env"] = wav_env
    return df, wav_spec, info


def add_ref_index(syl: pd.DataFrame) -> pd.DataFrame:
    """BOS partner of every syllable (only used as comparison partner, never to drop a syllable):
       ref_idx = syllable index in sett.REF_STIM (-1 = BOS has no syllable with this label left)
       ref_how = "same" (the reference itself) | "sequence" | "label" | "none"
    1. sequence alignment of the label strings (handles deleted chunks, repeated labels)
    2. every syllable that is still without partner gets a free BOS syllable with the SAME LABEL
       (n-th free one in time order; reversed order for sett.REVERSED_STIMS)."""
    syl = syl.copy()
    syl["ref_idx"], syl["ref_how"] = -1, "none"
    ref = syl[(syl["stim"] == sett.REF_STIM) & syl["used"]].sort_values("t_on_s")
    ref_labels, ref_ids = "".join(ref["label"]), ref["syl_idx"].to_numpy()
    for key, g in syl.groupby("stim"):
        g = g[g["used"]].sort_values("t_on_s")
        if key == sett.REF_STIM:
            syl.loc[g.index, "ref_idx"], syl.loc[g.index, "ref_how"] = (
                g["syl_idx"],
                "same",
            )
            continue
        if not len(ref):
            continue
        rev = key in sett.REVERSED_STIMS
        m = map_to_ref(ref_labels, "".join(g["label"]), rev)
        partner = [int(ref_ids[i]) if i >= 0 else -1 for i in m]
        how = ["sequence" if p >= 0 else "none" for p in partner]
        taken = set(p for p in partner if p >= 0)
        free = {}
        for r_idx, lab in zip(ref["syl_idx"], ref["label"]):
            if r_idx not in taken:
                free.setdefault(lab, []).append(int(r_idx))
        for lab in free:
            if rev:
                free[lab] = free[lab][::-1]
        for n, (lab, p) in enumerate(zip(g["label"], partner)):
            if p < 0 and free.get(lab):
                partner[n], how[n] = free[lab].pop(0), "label"
        syl.loc[g.index, "ref_idx"], syl.loc[g.index, "ref_how"] = partner, how
    return syl


def syl_names(labels) -> list[str]:
    """Unique display names: repeated letters get a running number (k1, k2, ...)."""
    labels = list(labels)
    tot = {c: labels.count(c) for c in set(labels)}
    seen: dict[str, int] = {}
    out = []
    for c in labels:
        seen[c] = seen.get(c, 0) + 1
        out.append(f"{c}{seen[c]}" if tot[c] > 1 else c)
    return out


# ==================================================
# 4. PLOTTING HELPERS
# ==================================================
def load_syllables(rec_dir: Path, key: str | None = None) -> pd.DataFrame:
    p = Path(rec_dir) / "syl_data" / "syllables.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, keep_default_na=False, na_values=[""])
    df["label"] = df["label"].astype(str)
    df["used"] = df["used"].astype(bool)
    return df if key is None else df[df["stim"] == key]


def draw_syllable_labels(ax, syl: pd.DataFrame, xlo: float, xhi: float) -> None:
    """Bold syllable letters above a spectrogram (as in song.py)."""
    if syl is None or len(syl) == 0:
        return
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    fs = getattr(fc, "TICK_FONTSIZE", plt.rcParams["xtick.labelsize"])
    for _, r in syl[syl["used"]].iterrows():
        t0, t1 = r["t_on_s"], r["t_off_s"]
        if t1 < xlo or t0 > xhi:
            continue
        ax.text(
            0.5 * (max(t0, xlo) + min(t1, xhi)),
            1.015,
            r["label"],
            transform=trans,
            ha="center",
            va="bottom",
            fontsize=fs,
            fontweight="bold",
            color="k",
            clip_on=False,
        )
