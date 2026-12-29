"""Recompute paired cluster contrasts and check the accompanying measurements."""
from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data"
if not __debug__:
    raise RuntimeError("Enable assertions for verification")


def table(name):
    return pd.read_csv(D / (name + ".csv"), float_precision="round_trip")


def prediction(summary, sample, n, comparisons):
    frame = table("ql_held_out_losses_" + sample)
    models = ["scalar", "motifs", "genome", "fused", "unsup"]
    assert len(frame) == n and not frame.duplicated(["lang", "cluster"]).any()
    x = frame[models].to_numpy()
    assert np.isfinite(x).all() and x.min() >= 0
    folds = summary["folds"]
    assert len(folds) == n
    assert sorted((f["lang"], f["cluster"]) for f in folds) == sorted(zip(frame.lang, frame.cluster))
    assert all(f["drift"] == 0 for f in folds)
    assert sum(f["held_out"] for f in folds) == (354 if n == 154 else 940)
    cv = summary["cv"]
    for row in cv:
        keys = summary["fit_indices"][row["tag"]]
        assert len(keys) == row["codebook_uses"] and len(set(keys)) == row["distinct_fits"]
        assert row["probability_drift"] == row["split_violations"] == 0
        assert row["labels_changed"] == row["rows"]
    fits = sum(row["distinct_fits"] for row in cv)
    assert fits == (675 if n == 154 else 3079)
    assert summary["seed"] == 20261229
    # Each multinomial row gives the multiplicities of one resample of n clusters.
    rng = np.random.default_rng(summary["seed"])
    boot = rng.multinomial(n, np.ones(n) / n, size=10000) @ x / n
    for left, right, expected in comparisons:
        i, j = models.index(left), models.index(right)
        ci = np.quantile(boot[:, i] - boot[:, j], [.025, .975])
        observed = np.r_[(x[:, i] - x[:, j]).mean(), ci]
        np.testing.assert_array_equal(np.round(observed, 3), expected)
        print(f"{left} minus {right} = {observed[0]:+.3f} nats [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"Paired bootstrap passed for {n} clusters, 10000 draws. Recorded drift 0.0, {fits} distinct fits.")


def main():
    from reproduce_ql_v1_1 import refit
    refit()
    s = json.loads((D / "ql_unsupervised_and_motifs_literary.json").read_bytes())
    net = pd.DataFrame(s["divergence"]).set_index("K").loc[[24, 39, 48]]
    np.testing.assert_allclose(net.E4 - net.E3, net.delta)
    np.testing.assert_array_equal(np.round(net.delta * 1000, 3), [.467, .983, .535])
    assert (net.lo > 0).all()
    metrics = table("work_metrics").drop_duplicates("id").set_index("id")
    en = pd.DataFrame(s["english"]).set_index("id").join(metrics[["year", "author", "era"]])
    assert len(en) == 275 and en.author.nunique() == 106
    for key, target in [("en39_PC1", 105.50), ("mean_MS", 123.68)]:
        a, b = [en[en.era == era].groupby("author")[key].mean() for era in ("E3", "E4")]
        both = a.index.intersection(b.index)
        assert len(both) == 13
        within = (b[both] - a[both]).sum() * (.5 / len(a) + .5 / len(b))
        share = 1 - within / (b.mean() - a.mean())
        assert round(100 * share, 2) == target
    slope = np.polyfit(en.year / 100, en.mean_MS, 1)[0]
    assert round(slope, 3) == -.422
    zh = pd.DataFrame(s["chinese"]).set_index("id").join(table("ql_chinese_progression").set_index("id")[["era", "author"]])
    completion = zh[zh.era == "ZH2"].groupby("author")[["zh39", "S_spectrum"]].mean().mean()
    np.testing.assert_array_equal(np.round(100 * completion, 2), [11.13, 21.60])
    for k, g in pd.DataFrame(s["chapter_controls"]).groupby("K"):
        focal = g[g.id == "pg24264"].iloc[0]
        controls = g[g.id != focal.id]
        assert focal.source == 80 and len(controls) == 26
        assert round(100 * (controls.value <= focal.value).mean(), 1) == 73.1
    bridge = pd.DataFrame(s["ruler_bridge"])
    assert len(bridge) == 13
    assert round(bridge.ruler_switch_artifact_jsd.mean() / bridge.true_pan_chronic_jsd.mean(), 2) == 13.66
    print("Price turnover 105.50% and 123.68%, completion 11.13% and 21.60%, S-motif slope -0.422")
    print("Chapter 80 at 73.1st percentile, ruler-switch distortion 13.66x")
    prediction(s, "literary", 154, [
        ("scalar", "unsup", [.186, .066, .307]),
        ("motifs", "genome", [.236, .153, .316]),
    ])


if __name__ == "__main__":
    main()
