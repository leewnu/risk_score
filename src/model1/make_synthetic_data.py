"""Generate fake patients + labels in the exact format the pipeline expects, to test it end to end.
Positive episodes show a gradual deterioration (SpO2 down, pulse/RR/temp up, SBP down).

    python make_synthetic_data.py --n_patients 40 --out data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def hms(s):
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def ar1(rng, n, phi, sigma):
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, sigma)
    return x


def gen_episode(rng, minutes, positive):
    n = minutes * 60
    t = np.arange(n)
    ramp = np.zeros(n)
    if positive:
        onset = int(n * rng.uniform(0.25, 0.5))
        ramp = np.clip((t - onset) / (n - onset), 0, 1)
    spo2 = rng.normal(97, 1) - ramp * rng.uniform(4, 9) + ar1(rng, n, .95, .25)
    hr = rng.normal(75, 8) + ramp * rng.uniform(15, 35) + ar1(rng, n, .9, .9)
    if not positive and rng.random() < .3:                         # benign pulse excursion
        a = rng.integers(0, n - 200)
        hr[a:a + 150] += 15
    rr0, sbp0, temp0 = rng.normal(16, 2), rng.normal(122, 10), rng.normal(36.8, .2)
    slow = {"respiratory_rate": rr0 + ramp * rng.uniform(4, 10) + rng.normal(0, .6, n),
            "sbp": sbp0 - ramp * rng.uniform(10, 30) + rng.normal(0, 3, n),
            "temperature": temp0 + ramp * rng.uniform(.4, 1.5) + rng.normal(0, .08, n)}
    slow["dbp"] = slow["sbp"] * .63 + rng.normal(0, 2, n)
    df = pd.DataFrame({"Spo2": np.clip(np.round(spo2), 70, 100), "pulse_rate": np.round(hr)})
    for k, v in slow.items():
        df[k] = np.nan
        times = [0]
        while True:
            nxt = times[-1] + int(rng.integers(60, 300))              # spot checks every 1-5 min
            if nxt >= n:
                break
            times.append(nxt)
        df.loc[times, k] = np.round(v[times], 1)
    # 0-2 recording dropouts (rows disappear -> timestamp jumps)
    keep = np.ones(n, bool)
    for _ in range(rng.integers(0, 3)):
        a = rng.integers(60, n - 300)
        keep[a:a + rng.integers(70, 180)] = False
    df["rel_t"] = t
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_patients", type=int, default=40)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "patients").mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(a.n_patients):
        pid = f"P{i + 1:03d}"
        frames, cursor = [], int(rng.integers(0, 3600))
        for e in range(int(rng.integers(2, 4))):
            mins = int(rng.integers(25, 46))
            label = int(rng.random() < .4)
            ep = gen_episode(rng, mins, label)
            ep["timestamp"] = [hms(cursor + r) for r in ep.pop("rel_t")]
            frames.append(ep)
            labels.append({"patient_id": pid, "episode_id": f"E{e + 1}", "start": hms(cursor),
                           "end": hms(cursor + mins * 60), "label": label})
            cursor += mins * 60 + int(rng.integers(300, 900))         # idle gap between episodes
        cols = ["timestamp", "Spo2", "pulse_rate", "respiratory_rate", "sbp", "dbp", "temperature"]
        pd.concat(frames)[cols].to_csv(out / "patients" / f"{pid}.csv", index=False)
    pd.DataFrame(labels).to_csv(out / "labels.csv", index=False)
    print(f"Wrote {a.n_patients} patients to {out}/patients and {len(labels)} episode labels to {out}/labels.csv")


if __name__ == "__main__":
    main()
