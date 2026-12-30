#!/usr/bin/env python3
"""Train the learners and save the predicted deviation of every test pulse.

    python benchmarks/train.py data/beats.npz predictions --learners ridge,cal --inputs intervals,shape --protocols cv,own,transfer

cv: surgery, five folds of patients; own: finger clip and wrist, trained on the other subjects of the same dataset;
transfer: trained on all surgical patients, applied to both wearables. --rmssd-weight 0 trains the networks on timing alone.
Writes predictions/<learner>[_shape][_lam0]_<surgery|finger_clip|wrist|transfer>.npz; finished files are skipped.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from data import load
from learners import NAMES, make


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("beats")
    ap.add_argument("out", type=Path)
    ap.add_argument("--learners", default=",".join(NAMES))
    ap.add_argument("--inputs", default="intervals,shape")
    ap.add_argument("--protocols", default="cv,own,transfer")
    ap.add_argument("--rmssd-weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42, help="networks only; other values add _seed<n> to the file names")
    ap.add_argument("--save-models", type=Path, help="keep the fold models of the networks here (needed by low_rate.py)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs, t0 = load(a.beats), time.time()
    by = {s: [q for q in recs if q.set == s] for s in ("surgery", "finger clip", "wrist")}

    def run(tag, shape, name, part):
        f = a.out / f"{tag}_{part}.npz"
        if f.exists():
            return
        out = {}
        if part == "transfer":
            m = make(name, shape, a.rmssd_weight, a.seed).fit(by["surgery"], sample_seed=99)
            out = {q.name: np.float32(m.predict(q)) for q in by["finger clip"] + by["wrist"]}
        else:
            qs = by[part.replace("_", " ")]
            for k in sorted({q.fold for q in qs}):
                m = make(name, shape, a.rmssd_weight, a.seed).fit([q for q in qs if q.fold != k], sample_seed=k)
                out.update({q.name: np.float32(m.predict(q)) for q in qs if q.fold == k})
                if a.save_models and part == "surgery" and name in ("cnn", "cal"):
                    a.save_models.mkdir(parents=True, exist_ok=True)
                    m.model.save(a.save_models / f"{tag}_f{k}.pt")
        np.savez_compressed(f, **out)
        print(f"{f.stem}: {time.time() - t0:.0f} s", flush=True)

    for name in a.learners.split(","):
        for inp in a.inputs.split(","):
            lam = "" if a.rmssd_weight == 2 or name not in ("cnn", "cal") else f"_lam{a.rmssd_weight:g}"
            lam += "" if a.seed == 42 else f"_seed{a.seed}"
            for prot in a.protocols.split(","):
                for part in {"cv": ["surgery"], "own": ["finger_clip", "wrist"], "transfer": ["transfer"]}[prot]:
                    if part == "transfer" or by[part.replace("_", " ")]:
                        run(name + ("_shape" if inp == "shape" else "") + lam, inp == "shape", name, part)


if __name__ == "__main__":
    main()
