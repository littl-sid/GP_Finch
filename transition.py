from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from IPython import embed
from collections import Counter
import matplotlib.patches as mp
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sn


def load_notmat(path):
    m = sio.loadmat(path, squeeze_me=True)
    labels = str(m["labels"])  # z.B. "iiabcabcd"
    onsets = np.atleast_1d(m["onsets"]).astype(float)  # ms
    offsets = np.atleast_1d(m["offsets"]).astype(float)  # ms
    return labels, onsets, offsets


"""
Count how often each syllable is followed by a particular other syllable
-> divide by the total number of transitions involving that syllable
-> probability of the bird moving from syllable A to syllable B
-> represented by colour and thickness of the arrows

TODO: nach chunk noch srotieren grafisch -> cdhf, tux
TODO: P Zahlen noch rein machen
TODO: die chunks nur alleine, alles außerhalb raus, sobald t werden die nächsten silben bis max x genommen -> simplified
"""

# VARIABLES
arrow_thick = True  # If arrows should have different thickness
order = False  # if it should be in song order (False -> alphabetical)

# COLOR
choc = "#472C1C"
orange = "#A74010"
rust = "#5E0A0A"
gold = "#D99B26"
blue = "#667085"
sand = "#E5C38E"

cmap = LinearSegmentedColormap.from_list(
    "purple_blue_cmap", [gold, orange, rust, choc], N=256
)  # color from 0 to 1


# --------------------
# Get Data
# --------------------
folder = Path("GP_finch/test_data/bk06pk06_corrected/BS_pre_acute/260427/")
bird = "bk06pk06"

folder = Path("GP_finch/test_data/or12wh12/")
bird = "or12wh12"

files = sorted(folder.glob("*.not.mat"))

data = {}
for f in files:
    # get data
    labels, onsets, offsets = load_notmat(f)
    if not (len(labels) == len(onsets) == len(offsets)) or len(labels) == 0:
        print("skip", f.name, "does not match in length :(")
        continue

    data[f.name] = (labels, onsets, offsets)

# All label strings (one per file), nothing removed
syls = [labels for labels, _, _ in data.values()]
print(syls)
# print(syls)

# --------------------
# Get Probabilities
# --------------------
# Count transitions, from one to the other -> norm probability
trans = Counter()
for s in syls:
    trans.update(zip(s[:-1], s[1:]))
    # s[:-1]-> without end -> all possible transitions starting points
    # s[1:] -> without first -> all possible transition targets
total_out = Counter()
for (a, b), c in trans.items():
    total_out[a] += c

# Transition matrix as dataframe -> rows = start , cols = target
syls_sorted = sorted({x for ab in trans for x in ab})
counts = pd.DataFrame(0, index=syls_sorted, columns=syls_sorted)
for (a, b), c in trans.items():
    counts.loc[a, b] = c  # c = how often after a comes b
probs = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)

print(probs)


# --------------------
# Plot default
# --------------------

# Circle
# ----------
if order:
    # Song-Order
    pos_sum, pos_n = Counter(), Counter()
    for s in syls_sorted:
        for i, c in enumerate(s):
            pos_sum[c] += i / max(len(s) - 1, 1)
            pos_n[c] += 1
    order = sorted(syls_sorted, key=lambda c: pos_sum[c] / pos_n[c])
else:
    # Alphabetical-Order
    order = sorted(syls_sorted)

ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(order), endpoint=False)
pos = {c: (np.cos(a), np.sin(a)) for c, a in zip(order, ang)}

# Plot
# ----------
# cmap = plt.cm.PRGn
fig, ax = plt.subplots(figsize=(8, 8))

for (a, b), c in trans.items():
    if arrow_thick:
        p = c / total_out[a]
        lw, col = 0.3 + 6 * p, cmap(p)
    else:
        p = c / total_out[a]
        lw, col = 2, cmap(p)

    if a == b:
        x, y = pos[a]
        ax.add_patch(
            mp.Circle(
                (1.13 * x, 1.13 * y), 0.06, fill=False, lw=lw, color=col, alpha=0.85
            )
        )
    else:
        ax.add_patch(
            mp.FancyArrowPatch(
                pos[a],
                pos[b],
                connectionstyle="arc3,rad=0.2",
                arrowstyle="-|>,head_length=0.4,head_width=0.2",
                mutation_scale=10,
                lw=lw,
                color=col,
                alpha=0.8,
                shrinkA=20,
                shrinkB=20,
                joinstyle="miter",
                capstyle="butt",
            )
        )

for c in order:
    x, y = pos[c]
    ax.scatter(x, y, s=1200, color="#FFFFFF", edgecolor="k", zorder=3)
    ax.text(x, y, c, ha="center", va="center", fontsize=16, zorder=4)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
plt.colorbar(sm, ax=ax, shrink=0.6, label="P(Transition)")
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
fig.savefig(f"GP_finch/results/transitionmatrix_{bird}.png")


# --------------------
# Plot Matrix
# --------------------
fig, ax = plt.subplots(figsize=(8, 8))

sn.heatmap(
    probs,
    annot=True,
    fmt=".2f",
    cmap=cmap,
    vmin=0,
    vmax=1,
    linewidths=0.5,
    xticklabels=True,
    yticklabels=True,
)

ax.set_xlabel("Target Syl")
ax.set_ylabel("Starting Syl")
ax.tick_params(axis="y", rotation=0)

plt.tight_layout()
fig.savefig(f"GP_finch/results/confusionmatrix_{bird}.png")


# --------------------
# Plot Chunks
# --------------------
chunks = {
    "cdhf": "C",
    "cdh": "C",
    "cd": "C",
    "c": "C",
    "tux": "T",
    "tu": "T",
    "t": "T",
}  # Platzhalter dürfen keine echten Labels sein

seqs_c = []
for s in syls:
    for chunk, sym in chunks.items():
        s = s.replace(chunk, sym)
    seqs_c.append(s)

trans = Counter()
for s in seqs_c:
    trans.update(zip(s[:-1], s[1:]))
total_out = Counter()
for (a, b), c in trans.items():
    total_out[a] += c
syls_sorted_chunks = sorted({x for ab in trans for x in ab})


# Circle
# ----------
if order:
    # Song-Order
    pos_sum, pos_n = Counter(), Counter()
    for s in syls_sorted_chunks:
        for i, c in enumerate(s):
            pos_sum[c] += i / max(len(s) - 1, 1)
            pos_n[c] += 1
    order = sorted(syls_sorted_chunks, key=lambda c: pos_sum[c] / pos_n[c])
else:
    # Alphabetical-Order
    order = sorted(syls_sorted_chunks)

ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(order), endpoint=False)
pos = {c: (np.cos(a), np.sin(a)) for c, a in zip(order, ang)}

# Plot
# ----------
# cmap = plt.cm.PRGn
fig, ax = plt.subplots(figsize=(8, 8))

for (a, b), c in trans.items():
    if arrow_thick:
        p = c / total_out[a]
        lw, col = 0.3 + 6 * p, cmap(p)
    else:
        p = c / total_out[a]
        lw, col = 2, cmap(p)

    if a == b:
        x, y = pos[a]
        ax.add_patch(
            mp.Circle(
                (1.13 * x, 1.13 * y), 0.06, fill=False, lw=lw, color=col, alpha=0.85
            )
        )
    else:
        ax.add_patch(
            mp.FancyArrowPatch(
                pos[a],
                pos[b],
                connectionstyle="arc3,rad=0.2",
                arrowstyle="-|>,head_length=0.4,head_width=0.2",
                mutation_scale=10,
                lw=lw,
                color=col,
                alpha=0.8,
                shrinkA=20,
                shrinkB=20,
                joinstyle="miter",
                capstyle="butt",
            )
        )

for c in order:
    x, y = pos[c]
    ax.scatter(x, y, s=1200, color="#FFFFFF", edgecolor="k", zorder=3)
    ax.text(x, y, c, ha="center", va="center", fontsize=16, zorder=4)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
plt.colorbar(sm, ax=ax, shrink=0.6, label="P(Transition)")
ax.set_xlim(-1.2, 1.2)
ax.set_ylim(-1.2, 1.2)
ax.set_aspect("equal")
ax.axis("off")

plt.tight_layout()
fig.savefig(f"GP_finch/results/transitionmatrix_chunks_{bird}.png")

plt.show()
