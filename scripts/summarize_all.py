"""Collect every method's test metrics across seeds into one table.

Reads, per run directory <root>/<dataset>_seed<k>/:
  results*.json       from run_orbitgraph.py  (baselines + OGSC/WSOG/WSCC variants; one file, or one per variant)
  deep.json           from deep_baselines.py eval
  extra.json          from extra_baselines.py (HOG, tangent distance, DINOv2, cannot-link)
  temi.json           from extra_baselines.py --only temi (TEMI on DINOv2 embeddings)
  otwg/results.json   from run_experiment.py  (optional)
and, if given, --otwg-root with the stored CPU OT-WG runs (runs/multiseed).

  python scripts/summarize_all.py runs/experiments [--otwg-root runs/multiseed] > summary.md
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

RENAME = {"ogsc_writer": "wsog", "ogsc_writer_transductive": "wsog_transductive"}
M = ["acc", "nmi", "ari", "writer_leak_nmi", "writer_leak_within_class"]


def ms(v):
    v = np.array([x for x in v if x == x], float)
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--otwg-root")
    ap.add_argument("--ref", default="wsog", help="method that paired differences are taken against")
    a = ap.parse_args()
    data = defaultdict(lambda: defaultdict(dict))  # ds -> method -> seed -> metrics
    for d in sorted(glob.glob(os.path.join(a.root, "*_seed*"))):
        ds, seed = re.match(r"(.+)_seed(\d+)", os.path.basename(d)).groups()
        seed = int(seed)
        for f in sorted(glob.glob(os.path.join(d, "results*.json"))):
            r = json.load(open(f))
            for k, v in r.get("baselines", {}).items():
                data[ds][k][seed] = v
            for k, v in r.get("ogsc", {}).items():
                data[ds][RENAME.get(k, k)][seed] = v
        for name in ("deep.json", "extra.json", "temi.json"):
            f = os.path.join(d, name)
            if os.path.exists(f):
                for k, v in json.load(open(f)).items():
                    data[ds][k][seed] = v
        f = os.path.join(d, "otwg", "results.json")
        if os.path.exists(f):
            for k, v in json.load(open(f))["otwg"].items():
                data[ds]["otwg_" + k][seed] = v["test"]
    if a.otwg_root:
        for f in glob.glob(os.path.join(a.otwg_root, "*_seed*/results.json")):
            ds, seed = re.match(r"(.+)_seed(\d+)", os.path.basename(os.path.dirname(f))).groups()
            for k, v in json.load(open(f))["otwg"].items():
                data[ds]["otwg_" + k].setdefault(int(seed), v["test"])
    for ds, meth in data.items():
        print(f"## {ds}\n")
        print("| method | n seeds | " + " | ".join(M) + " |")
        print("|---|---|" + "---|" * len(M))
        order = sorted(meth, key=lambda k: -np.mean([v["acc"] for v in meth[k].values()]))
        for k in order:
            print(f"| {k} | {len(meth[k])} | " + " | ".join(ms([v.get(c, float('nan')) for v in meth[k].values()]) for c in M) + " |")
        if a.ref in meth:
            print(f"\nPaired per-seed differences, {a.ref} − method (positive = {a.ref} better). "
                  "p-values: paired t-test and Wilcoxon signed-rank on NMI.\n")
            print("| method | n | mean Δacc | mean Δnmi | wins / ties / losses (nmi) | t-test p | Wilcoxon p |")
            print("|---|---|---|---|---|---|---|")
            ref = meth[a.ref]
            for k in order:
                if k == a.ref:
                    continue
                s = sorted(set(ref) & set(meth[k]))
                if not s:
                    continue
                d = np.array([ref[i]["acc"] - meth[k][i]["acc"] for i in s])
                dn = np.array([ref[i]["nmi"] - meth[k][i]["nmi"] for i in s])
                tp = wp = float("nan")
                if len(s) > 2 and np.ptp(dn) > 0:
                    tp = stats.ttest_rel([ref[i]["nmi"] for i in s], [meth[k][i]["nmi"] for i in s]).pvalue
                    wp = stats.wilcoxon(dn).pvalue
                print(f"| {k} | {len(s)} | {d.mean():+.3f} | {dn.mean():+.3f} | {(dn > 1e-9).sum()} / {(abs(dn) <= 1e-9).sum()} / "
                      f"{(dn < -1e-9).sum()} | {tp:.3g} | {wp:.3g} |")
        print()


if __name__ == "__main__":
    main()
