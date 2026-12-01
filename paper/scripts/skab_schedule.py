"""Labelling schedule of SKAB v0.9: read the raw data, find where the anomalous segment starts and
ends in time elapsed since the recording started, and draw the figure for the paper.

Usage (from the paper folder):
    python -I scripts/skab_schedule.py <SKAB repository folder> figures generated

Output:
    figures/skab_windows.pdf     figure of the SKAB section
    figures/skab_windows_ijphm.pdf the same figure for the IJPHM version: drawn at the full text width
                                 with 10 pt serif text, the size of the journal's body text
    generated/skab_schedule.json summary values (read by make_numbers.py)
    generated/skab_schedule_table.tex per-experiment table for the appendix
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRAIN_ROWS = 400        # first rows of each file that the leaderboard trains on (core/utils.py)
CLOCK_MARK = 600.0      # clock mark to check (seconds)
TOL = 2.0               # tolerance (seconds)

# Colours of a neutral default palette (light mode)
COL_ANOM = "#2a78d6"
COL_SPAN = "#d9d8d4"
COL_TRAIN = "#52514e"
COL_TEXT = "#0b0b0b"
COL_MUTED = "#52514e"


def load(root):
    files = sorted(
        f for f in glob.glob(os.path.join(root, "data", "*", "*.csv")) if "anomaly-free" not in f
    )
    rows = []
    for f in files:
        df = pd.read_csv(f, sep=";", index_col="datetime", parse_dates=True)
        t = (df.index - df.index[0]).total_seconds().to_numpy()
        a = df["anomaly"].to_numpy().astype(int)
        on = int(np.argmax(a == 1))
        off = len(a) - 1 - int(np.argmax(a[::-1] == 1))
        seg = int((np.diff(np.r_[0, a]) == 1).sum())
        group, name = os.path.relpath(f, os.path.join(root, "data")).split(os.sep)
        rows.append(
            dict(
                group=group,
                file=int(name.replace(".csv", "")),
                n_rows=len(a),
                span_s=float(t[-1]),
                train_end_s=float(t[TRAIN_ROWS - 1]),
                onset_row=on,
                onset_s=float(t[on]),
                end_s=float(t[off]),
                segments=seg,
                test_pos=int(a[TRAIN_ROWS:].sum()),
                test_rows=int(len(a) - TRAIN_ROWS),
            )
        )
    order = {"valve1": 0, "valve2": 1, "other": 2}
    r = pd.DataFrame(rows)
    r["g"] = r.group.map(order)
    return r.sort_values(["g", "file"]).drop(columns="g").reset_index(drop=True)


def n_sensors(root):
    f = sorted(glob.glob(os.path.join(root, "data", "valve1", "*.csv")))[0]
    cols = pd.read_csv(f, sep=";", index_col="datetime", nrows=2).columns
    return int(len([c for c in cols if c not in ("anomaly", "changepoint")]))


def summarize(r):
    end_mode = float(r.end_s.round().mode().iloc[0])
    p = r.test_pos.sum() / r.test_rows.sum()
    return dict(
        experiments=int(len(r)),
        single_segment=int((r.segments == 1).sum()),
        onset_near_mark=int((abs(r.onset_s - CLOCK_MARK) <= TOL).sum()),
        clock_mark_s=CLOCK_MARK,
        tolerance_s=TOL,
        end_mode_s=end_mode,
        end_near_mode=int((abs(r.end_s - end_mode) <= TOL).sum()),
        onset_inside_train=int((r.onset_row < TRAIN_ROWS).sum()),
        onset_inside_train_files=[f"{g}/{f}" for g, f in r.loc[r.onset_row < TRAIN_ROWS, ["group", "file"]].values],
        onset_inside_train_rows=[int(x) for x in r.loc[r.onset_row < TRAIN_ROWS, "onset_row"]],
        train_rows=TRAIN_ROWS,
        test_positive_share=float(p),
        flag_all_f1=float(2 * p / (1 + p)),
    )


def figure(r, s, path, size=(6.5, 2.3), font=8, small=7, serif=False):
    # TrueType fonts (Type 42) instead of Type 3, as publishers require
    plt.rcParams.update({"font.size": font, "font.family": "sans-serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    if serif:
        # STIX ships with matplotlib and matches the Times text of the journal template
        plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=size)
    # row positions, with a small gap between groups
    gap = 0.9
    ypos, cur, prev = [], 0.0, None
    for g in r.group.to_numpy()[::-1]:
        if prev is not None and g != prev:
            cur += gap
        ypos.append(cur)
        cur += 1.0
        prev = g
    y = np.array(ypos)[::-1]
    h = 0.62
    ax.barh(y, r.span_s, height=h, color=COL_SPAN, linewidth=0, label="recording")
    ax.barh(y, r.end_s - r.onset_s, left=r.onset_s, height=h, color=COL_ANOM, linewidth=0,
            label="labelled anomaly")
    ax.scatter(r.train_end_s, y, marker="|", s=26, color=COL_TRAIN, linewidths=1.0, zorder=3,
               label=f"end of the {TRAIN_ROWS} training rows")
    top = y.max() + 0.5
    for x in (CLOCK_MARK, s["end_mode_s"]):
        ax.plot([x, x], [-0.6, top], color=COL_TEXT, linewidth=0.7, linestyle=(0, (3, 2)), zorder=4)
        ax.text(x, top + 0.3, f"{x:.0f} s", ha="center", va="bottom", fontsize=small, color=COL_TEXT)
    for g in ["valve1", "valve2", "other"]:
        idx = y[r.group.to_numpy() == g]
        ax.text(-12, idx.mean(), g, ha="right", va="center", fontsize=small, color=COL_MUTED)
    ax.set_yticks([])
    ax.set_ylim(-0.8, top + 2.2)
    ax.set_xlim(0, float(r.span_s.max()) + 10)
    ax.set_xlabel("time since the recording started (s)", color=COL_MUTED)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=COL_MUTED, width=0.6, length=3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=small,
              handlelength=1.2, borderaxespad=0.0, columnspacing=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    plt.rcdefaults()


def table(r, path):
    lines = [
        "% Generated by scripts/skab_schedule.py; do not edit by hand",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Group & File & Rows & Recording (s) & Training ends (s) & Onset (s) & End (s) \\\\",
        "\\midrule",
    ]
    for _, x in r.iterrows():
        lines.append(
            f"{x.group} & {x.file} & {x.n_rows} & {x.span_s:.0f} & {x.train_end_s:.0f} & {x.onset_s:.0f} & {x.end_s:.0f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    root, figdir, gendir = sys.argv[1:4]
    r = load(root)
    s = summarize(r)
    s["n_sensors"] = n_sensors(root)
    figure(r, s, os.path.join(figdir, "skab_windows.pdf"))
    # IJPHM: text width of the template (two 3.38 in columns and a 0.25 in gap), 10 pt text
    figure(r, s, os.path.join(figdir, "skab_windows_ijphm.pdf"), size=(7.0, 2.8), font=10, small=10, serif=True)
    table(r, os.path.join(gendir, "skab_schedule_table.tex"))
    with open(os.path.join(gendir, "skab_schedule.json"), "w") as fh:
        json.dump(s, fh, indent=2)
    print(json.dumps(s, indent=2))
