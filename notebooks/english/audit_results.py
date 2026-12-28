"""Audit the supplied multilingual reports without executing any saved model.
Usage: python audit_results.py results.zip speech_emotion_run_artifacts.zip audit
"""

import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit(archive, smoke, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows, per, checks = [], [], []
    with ZipFile(archive) as z:
        with z.open("results/comparison/metrics.csv") as f:
            metrics = pd.read_csv(f)
        with z.open("results/comparison/summary.csv") as f:
            summary = pd.read_csv(f)

        def matching(table, d):
            sub = table
            for key in ["training_data", "test_data", "model", "classes", "seed"]:
                if key in table.columns:
                    sub = sub[sub[key] == d[key]]
            check(len(sub) == 1, "Missing or repeated record: " + str(d["model"]))
            return sub.iloc[0]

        for name in sorted(z.namelist()):
            if not name.endswith(".json"):
                continue
            d = json.loads(z.read(name))
            c = np.array(d["confusion_matrix"])
            labels = d["class_names"]
            n = len(labels)
            check(n == len(set(labels)) == d["classes"] and c.shape == (n, n), name)
            check(c.dtype.kind in "iu" and c.min() >= 0 and c.sum() == d["test_clips"] > 0, name)
            t = c.sum(1)
            p = c.sum(0)
            a = c.trace() / c.sum()
            observed = t > 0
            f = 2 * c.diagonal() / np.maximum(1, t + p)
            rec = c.diagonal() / np.maximum(1, t)
            supported_f1 = f[observed].mean()
            m, s = matching(metrics, d), matching(summary, d)
            meta = {k: d[k] for k in ["training_data", "test_data", "model", "seed"]}
            flags = dict(
                json_scores=abs(d["accuracy"] - a) <= 0.000051
                and abs(d["macro_f1"] - supported_f1) <= 0.000051,
                recall_supported=all(
                    abs(rec[i] - d["recall"][labels[i]]) <= 0.000051
                    for i in np.flatnonzero(observed)
                ),
                metrics_csv=abs(m.accuracy - a) <= 0.000051
                and abs(m.macro_f1 - supported_f1) <= 0.000051,
                summary_from_metrics=abs(s.accuracy - m.accuracy) <= 0.000501
                and abs(s.macro_f1 - m.macro_f1) <= 0.000501,
                seed_count=s.seeds == 1,
            )
            checks.append(dict(**meta, **flags))
            rows.append(
                dict(
                    experiment=int(s.experiment),
                    **meta,
                    output_classes=n,
                    supported_classes=int(observed.sum()),
                    missing_reference_labels="|".join(np.array(labels)[~observed]),
                    predictions_outside_support=p[~observed].sum(),
                    speakers=d["test_speakers"],
                    clips=c.sum(),
                    accuracy=a,
                    macro_f1_supported=supported_f1,
                    macro_f1_all_zero_fill=f.mean(),
                    uar_supported=rec[observed].mean(),
                    majority_accuracy=t.max() / c.sum(),
                    reported_inference_ms=d["inference_ms"],
                    source=name,
                )
            )
            for i, label in enumerate(labels):
                per.append(
                    dict(
                        **meta,
                        label=label,
                        support=t[i],
                        predicted=p[i],
                        tp=c[i, i],
                        precision=c[i, i] / p[i] if p[i] else None,
                        recall=rec[i] if t[i] else None,
                        f1_supported=f[i] if t[i] else None,
                    )
                )
    check(len(rows) == len(metrics) == len(summary), "CSV count mismatch")
    table = pd.DataFrame(rows).sort_values(["experiment", "test_data", "model"])
    table.to_csv(out / "multilingual_recomputed.csv", index=False)
    pd.DataFrame(per).to_csv(out / "multilingual_per_class.csv", index=False)
    flags = pd.DataFrame(checks)
    flags.to_csv(out / "consistency.csv", index=False)
    print(len(rows), "reports. Counts of passing checks:")
    print(flags.iloc[:, 4:].sum())
    with ZipFile(smoke) as z:
        run = json.loads(z.read("results/comparison/run_seed0.json"))
        with z.open("results/comparison/summary.csv") as f:
            df = pd.read_csv(f).set_index("model")
        pd.testing.assert_frame_equal(
            df.sort_index(), pd.DataFrame(run["metrics"]).set_index("model").sort_index()
        )
        speakers = [set(run[k + "_speakers"]) for k in ["train", "validation", "test"]]
        check(len(set.union(*speakers)) == sum(map(len, speakers)), "Speaker overlap")
        check(run["smoke_mode"] is True, "Unexpected old mode")
        df.assign(mode="legacy_smoke", labels="seven classes with 01 and 02 mapped to neutral").to_csv(
            out / "legacy_smoke.csv"
        )
        print("Original smoke CSV matches run JSON. Counts:", list(map(len, speakers)))
    return table


if __name__ == "__main__":
    audit(*sys.argv[1:])
