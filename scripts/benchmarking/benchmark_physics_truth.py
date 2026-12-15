#!/usr/bin/env python3
"""MLPF physics check against GROUND TRUTH: benchmark_physics.py with generator jets as reference.

Same options, model runs and graphs as benchmark_physics.py (which compares every variant with the
FP32 reference). Here fp32_efficient is one of the compared variants and the reference is a jet
collection stored in the dataset:
  --truth genjets     generator jets (default)
  --truth targetjets  jets clustered from the model's training targets
Two pages are added: jet matching (efficiency, unmatched fraction) and particle classification.

Predictions are shared with benchmark_physics.py through <outdir>/physics/data/<variant>.npz, so after
that script has run, --plot-only makes the truth comparison without a GPU.
Outputs: <outdir>/physics/physics_<truth>.pdf and <outdir>/physics/summary_<truth>.json, the latter with
differences to fp32_efficient and their uncertainties from a bootstrap over events (the same resampled
events for every variant, so the shared event-to-event fluctuations cancel).

Example:
  python scripts/benchmarking/benchmark_physics_truth.py --checkpoint model.pt --model-kwargs config.pkl \\
      --dataset colliderml_ttbar_pu200_pf/3:1.1.0 --data-dir /path/to/tfds --split test \\
      --variants flash_attention_2_fp16 flash_attention_2_bf16_model --batch-size 4 --num-events 512
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

import benchmark_physics as P

N_BOOTSTRAP_EVENTS = 500
HARD_PT = 40.0  # GeV. With pileup the 3 GeV collection is dominated by soft jets that match poorly.
CLASS_NAMES = ["none", "ch. had.", "neut. had.", "photon", "electron", "muon"]  # [0, 211, 130, 22, 11, 13]


def load_truth(settings, kind: str):
    """Truth jets and target classes of the events the saved predictions were made on."""
    import tensorflow_datasets as tfds

    import benchmark_worker as W
    config, _, _ = W.load_config_and_state(settings)
    fingerprint = W.event_fingerprint(W.load_events(settings, config.input_dim, config))
    source = tfds.builder(settings["dataset"], data_dir=settings["data_dir"]).as_data_source(
        split=settings["split"])
    jets, classes = [], np.zeros(len(CLASS_NAMES), dtype=np.int64)
    sin2cos2, elementwise = [], []
    for i in range(settings["num_events"]):
        ev = source[i]
        j = np.asarray(ev[kind], dtype=np.float64).reshape(-1, np.asarray(ev[kind]).shape[-1] or 4)[:, :4]
        if not np.isfinite(j).all():
            raise ValueError(f"Event {i}: non-finite {kind}")
        jets.append(j)
        y = np.asarray(ev["ytarget_particles"] if "ytarget_particles" in ev else ev["ytarget"])
        elementwise.append(y[:, 0].astype(np.int64) if "ytarget" in ev else None)
        y = y[y[:, 0] != 0]
        classes += np.bincount(y[:, 0].astype(np.int64), minlength=len(CLASS_NAMES))
        sin2cos2.append(y[:, 4] ** 2 + y[:, 5] ** 2)
    norm = np.concatenate(sin2cos2)
    bad = float((np.abs(norm - 1) > 0.01).mean())
    if bad:
        print(f"WARNING: {bad:.1%} of the target particles have sin_phi^2 + cos_phi^2 != 1: this dataset's "
              "targets have no valid phi. A model trained on them cannot reproduce generator-jet phi, so "
              "matching to genjets is not meaningful.", flush=True)
    flat = np.concatenate(jets)
    return ({"pt": flat[:, 0], "eta": flat[:, 1], "phi": flat[:, 2], "energy": flat[:, 3],
             "counts": np.array([len(j) for j in jets], dtype=np.int64)}, classes, fingerprint, bad,
            None if any(e is None for e in elementwise) else elementwise)


def add_class_accuracy(summary, r, variants, truth):
    """Per-element accuracy against the target class, with the paired per-event error vs FP32.

    Only for elementwise models: a set model's slots have no fixed target."""
    counts = r["colls"][P.REFERENCE]["counts"]
    if truth is None or [len(t) for t in truth] != counts.tolist():
        return
    target = np.concatenate(truth)
    event = np.repeat(np.arange(len(counts)), counts)

    def correct(v):
        return (r["colls"][v]["cls_id"].astype(np.int64) == target).astype(float)
    base = correct(P.REFERENCE)
    for v in variants:
        d = np.bincount(event, correct(v) - base, len(counts)) / counts
        summary[v]["class_accuracy"] = {"value": float(correct(v).mean()), "minus_fp32": float(d.mean()),
                                        "minus_fp32_error": float(d.std(ddof=1) / np.sqrt(len(d)))}
        print(f"{v:>42}: class accuracy vs target {correct(v).mean():.4f}, minus FP32 "
              f"{d.mean():+.5f} +- {d.std(ddof=1) / np.sqrt(len(d)):.5f}", flush=True)


def _per_event(values, counts):
    return np.split(values, np.cumsum(counts)[:-1])


def summarize(r, variants):
    """Metrics per variant, and differences to FP32 from an event bootstrap."""
    ref = r["reference"]
    n_ref = r["flat"][ref]["counts"]
    hard_ref = np.array([(x > HARD_PT).sum() for x in _per_event(r["flat"][ref]["pt"], n_ref)])
    hard = {v: [x > HARD_PT for x in _per_event(r["vs_ref"][v]["ref_pt"], r["vs_ref"][v]["matches_per_event"])]
            for v in variants}
    ratios = {v: _per_event(r["vs_ref"][v]["ratio"], r["vs_ref"][v]["matches_per_event"]) for v in variants}

    def metrics(v, idx):
        x = np.concatenate([ratios[v][i] for i in idx])
        matched = r["vs_ref"][v]["matches_per_event"][idx].sum()
        p25, p50, p75 = np.percentile(x, [25, 50, 75]) if len(x) else (np.nan,) * 3
        h = np.concatenate([ratios[v][i][hard[v][i]] for i in idx])
        h25, h50, h75 = np.percentile(h, [25, 50, 75]) if len(h) else (np.nan,) * 3
        return np.array([matched / max(n_ref[idx].sum(), 1),
                         1 - matched / max(r["flat"][v]["counts"][idx].sum(), 1), p50, (p75 - p25) / p50,
                         len(h) / max(hard_ref[idx].sum(), 1), h50, (h75 - h25) / h50])

    names = ["matched_fraction", "unmatched_jet_fraction", "response_median", "response_iqr_over_median",
             "hard_matched_fraction", "hard_response_median", "hard_response_iqr_over_median"]
    everything = np.arange(len(n_ref))
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(n_ref), len(n_ref)) for _ in range(N_BOOTSTRAP_EVENTS)]
    base = np.array([metrics(P.REFERENCE, b) for b in boots])
    cls = {v: r["colls"][v]["cls_id"].astype(np.int64) for v in variants}
    fp32 = cls[P.REFERENCE]
    out = {}
    for v in variants:
        value = metrics(v, everything)
        sample = base if v == P.REFERENCE else np.array([metrics(v, b) for b in boots])
        either = (cls[v] != 0) | (fp32 != 0)
        out[v] = {
            "jets": int(len(r["flat"][v]["pt"])), "non_finite_particles": r["dropped"][v],
            **{n: {"value": float(value[i]), "error": float(sample[:, i].std()),
                   "minus_fp32": float(value[i] - metrics(P.REFERENCE, everything)[i]),
                   "minus_fp32_error": float((sample - base)[:, i].std())} for i, n in enumerate(names)},
            "particles_per_class": np.bincount(cls[v], minlength=len(CLASS_NAMES)).tolist(),
            # Same input element / decoder slot, where either model predicts a particle. For set
            # models low precision can reorder the slots, so this UNDERSTATES their agreement.
            "class_agreement_with_fp32": float((cls[v] == fp32)[either].mean()),
        }
    return out


def truth_pages(variants, summary, target_classes):
    def draw(r, pdf, style, title):
        import matplotlib.pyplot as plt
        from mlpf.plotting.plot_utils import GENJET_BINS_PT_DATASET
        ref = r["reference"]
        edges = np.asarray(GENJET_BINS_PT_DATASET[r["ds_name"]], dtype=float)
        centers = np.sqrt(np.maximum(edges[:-1], 1e-3) * edges[1:])

        # (e) jet matching
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
        for v in variants:
            m = r["vs_ref"][v]
            for ax, total_pt, matched_pt, invert in ((axes[0], r["flat"][ref]["pt"], m["ref_pt"], False),
                                                     (axes[1], r["flat"][v]["pt"], m["cand_pt"], True)):
                total, matched = np.histogram(total_pt, edges)[0], np.histogram(matched_pt, edges)[0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = np.where(total > 0, matched / total, np.nan)
                    err = np.sqrt(np.clip(f * (1 - f), 0, None) / total)
                ax.errorbar(centers, 1 - f if invert else f, yerr=err, marker="o", capsize=2, **style(v))
        axes[0].set(xlabel=f"{ref} jet $p_T$ [GeV]", ylabel=f"Fraction of {ref} jets matched", ylim=(0, 1.05))
        axes[1].set(xlabel="Reconstructed jet $p_T$ [GeV]", ylabel=f"Fraction of jets without a {ref} match",
                    ylim=(0, 1.05))
        for ax in axes:
            ax.set_xscale("log")
        axes[0].legend(fontsize=11)
        fig.suptitle(f"Jet matching (error bars: binomial)  |  {title}", fontsize=14)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # (f) particle classification
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), width_ratios=[2, 1])
        width = 0.8 / len(variants)
        for i, v in enumerate(variants):
            counts = np.array(summary[v]["particles_per_class"], dtype=float)[1:]
            axes[0].bar(np.arange(len(counts)) + (i - (len(variants) - 1) / 2) * width,
                        counts / np.maximum(target_classes[1:], 1), width, color=style(v)["color"],
                        label=style(v)["label"])
            axes[1].barh(i, 1 - summary[v]["class_agreement_with_fp32"], color=style(v)["color"])
        axes[0].axhline(1, color="black", lw=0.8, ls="--")
        axes[0].set_xticks(range(len(CLASS_NAMES) - 1), CLASS_NAMES[1:])
        axes[0].set(ylabel="Predicted / target particles")
        axes[0].legend(fontsize=11)
        axes[1].set_yticks(range(len(variants)), [style(v)["label"] for v in variants], fontsize=11)
        axes[1].set(xlabel=f"Fraction of particles classified differently from {P.REFERENCE}")
        fig.suptitle(f"Particle classification  |  {title}", fontsize=14)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    return draw


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--truth", choices=["genjets", "targetjets"], default="genjets")
    truth_args, rest = own.parse_known_args()
    sys.argv[1:] = rest
    args = P.parse_args()  # fp32_efficient is always first
    ds = P.colliderml_dataset(args.dataset)
    root = args.outdir.resolve() / "physics"
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    settings = P.make_settings(args)
    if not args.plot_only:
        P.run_all(args, settings, data_dir)
    if args.skip_plots:
        return
    kind = truth_args.truth
    jets, target_classes, fingerprint, bad_phi, element_classes = load_truth(settings, kind)
    report = P.compute_jets(args.variants, data_dir, ds, reference=kind, reference_jets=jets)
    if report["ref_meta"]["dataset_fingerprint_sha256"] != fingerprint:
        raise RuntimeError("Saved predictions were made on different events than the truth")
    summary = summarize(report, args.variants)
    add_class_accuracy(summary, report, args.variants, element_classes)
    for name, m in summary.items():
        print(f"{name:>34}: jets={m['jets']} matched={m['matched_fraction']['value']:.4f} "
              f"unmatched={m['unmatched_jet_fraction']['value']:.4f} median={m['response_median']['value']:.4f} "
              f"IQR/med={m['response_iqr_over_median']['value']:.4f} "
              f"| truth pT>{HARD_PT:g}: matched={m['hard_matched_fraction']['value']:.4f} "
              f"median={m['hard_response_median']['value']:.4f} "
              f"IQR/med={m['hard_response_iqr_over_median']['value']:.4f} | "
              f"class agreement={m['class_agreement_with_fp32']:.5f}  (vs {kind})", flush=True)
    meta = report["ref_meta"]
    (root / f"summary_{kind}.json").write_text(json.dumps({
        "reference": kind, "reference_jets": int(len(report["flat"][kind]["pt"])), "dataset": meta["dataset"],
        "split": meta["split"], "events": meta["num_events"], "jet_pt_cut": report["ptcut"], "match_dr": report["dr"],
        "hard_jet_pt_cut": HARD_PT,
        "target_fraction_without_valid_phi": bad_phi, "target_particles_per_class": target_classes.tolist(),
        "variants": summary}, indent=1))
    P.plot_report(report, args.variants, root / f"physics_{kind}.pdf",
                  extra_pages=truth_pages(args.variants, summary, target_classes))


if __name__ == "__main__":
    main()
