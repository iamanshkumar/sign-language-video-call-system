"""E4 (OFFLINE): spatial landmark augmentation vs its reference E2, by the improvement rule (protocol §3).

  PYTHONPATH=src .venv/bin/python scripts/e4_01_compare.py --out reports/e4/comparison

Reference E2: hands_pose_w30_bilstm_e100_augtemp_upperpose[_s1.._s4]. E4: the same with the spatial augmentation
(asl.sequences.spatial_augment) after the unchanged temporal one: hands_pose_w30_bilstm_e100_augtemp_spatial_upperpose[_s..].
Validation only; no test inference. Checks each E4 config.json equals its E2 config apart from `train_augmentation`.
Reports (reports/e4/README.md, written before training):
- §3 rule: mean validation macro-F1 change >= +0.02 over 5 paired seeds, >= 4/5 seeds better, no class F1 = 0;
  paired class-stratified bootstrap 95 % intervals; validation accuracy change;
- mean +- SD over seeds; train accuracy and train - val gap; E2 seed 1 vs E4 seed 1 (the exported candidate);
- per-class precision / recall / F1 (seed means), breadth of change, regressions among E2's strong classes;
- weak classes and named confusion pairs; summed confusion matrices; top confusions;
- robustness drops on validation (E0 perturbations + the E4 magnitudes), webcam development replay set (paired).
--out must be new or empty.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e0_common import EXP, GROUPS, PERTURBATIONS, SEEDS, boot_indices, ci, load_run, logits, macro_f1  # noqa: E402
from e1_01_compare import sign_test  # noqa: E402

from asl.config import PROJECT_ROOT  # noqa: E402
from asl.landmarks.layout import assemble_features, pose_landmark_columns  # noqa: E402
from asl.sequences.resample import resample_interval  # noqa: E402
from asl.sequences.spatial_augment import apply_spatial  # noqa: E402

REPLAY = PROJECT_ROOT / "reports" / "e0" / "webcam_replay_set"
E2_WEBCAM = PROJECT_ROOT / "reports" / "e2" / "comparison"
DROP = pose_landmark_columns(GROUPS, range(23, 33))
WEAK = ["copy", "hour", "minute", "impossible", "who", "history", "three"]
PAIRS = [("hour", "minute"), ("copy", "subtract"), ("strong", "director"), ("environment", "diamond"),
         ("print", "nurse"), ("religion", "brother")]
SPATIAL = {"rot-5": (-5.0, 1.0), "rot+5": (5.0, 1.0), "hand0.9": (0.0, 0.9), "hand1.1": (0.0, 1.1),
           "rot+5_hand1.1": (5.0, 1.1)}


def dirs(suffix: str) -> dict[int, Path]:
    base = f"hands_pose_w30_bilstm_e100_augtemp{suffix}"
    return {s: EXP / (base if s == 42 else f"{base}_s{s}") for s in SEEDS}


def keep(X: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.delete(X, DROP, axis=-1))


def prf(y, p):
    return precision_recall_fscore_support(y, p, labels=range(100), zero_division=0)[:3]


def spatial_inputs(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    arrays = PROJECT_ROOT / "data" / "landmarks" / "dev100_hp" / "arrays"
    X = {p: [] for p in SPATIAL}
    for r in rows.itertuples():
        with np.load(arrays / r.array_file) as z:
            a = {k: z[k][r.active_start_frame:r.active_end_frame + 1] for k in GROUPS + ["flags", "pose_vis"]}
        for p, (deg, sc) in SPATIAL.items():
            b = apply_spatial(a, np.deg2rad(deg), sc)
            X[p].append(assemble_features(resample_interval(b, GROUPS, 0, len(b["flags"]) - 1, 30), GROUPS))
    return {p: keep(np.stack(v)) for p, v in X.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    out = PROJECT_ROOT / ap.parse_args().out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    ref, e4 = dirs("_upperpose"), dirs("_spatial_upperpose")
    checks, seed_rows, preds = [], [], {}
    for s in SEEDS:
        cr, ce = (json.loads((d[s] / "config.json").read_text()) for d in (ref, e4))
        diff = {k for k in set(cr["step4"]) | set(ce["step4"]) if cr["step4"].get(k) != ce["step4"].get(k)}
        me = json.loads((e4[s] / "metadata.json").read_text())
        checks.append(dict(seed=s, spec_equal=cr["spec"] == ce["spec"], config_diff=sorted(diff),
                           config_diff_only_augmentation=diff == {"train_augmentation"},
                           temporal_part_equal=ce["step4"]["train_augmentation"]["temporal"] == cr["step4"]["train_augmentation"],
                           feature_dim=me["feature_dim"], dropped_columns_match=me.get("dropped_feature_columns") == DROP,
                           test_evaluated=me.get("test_evaluated"),
                           no_test_files=not any(p.name.endswith(("_test.csv", "_test.json", "_test.npz")) for p in e4[s].iterdir()),
                           augmentation_counts=json.dumps(me.get("train_augmentation_counts"))))
        for name, d in (("e2", ref[s]), ("e4", e4[s])):
            preds[(name, s)] = pd.read_csv(d / "predictions_val.csv").sort_values("sample_id", ignore_index=True)
            mv, mt = (json.loads((d / f"metrics_{x}.json").read_text()) for x in ("val", "train"))
            md = json.loads((d / "metadata.json").read_text())
            seed_rows.append(dict(model=name, seed=s, val_macro_f1=mv["macro_f1"], val_accuracy=mv["accuracy"],
                                  train_accuracy=mt["accuracy"], train_minus_val_acc=mt["accuracy"] - mv["accuracy"],
                                  best_epoch=md.get("best_epoch"), epochs=md.get("epochs"),
                                  train_seconds=md.get("train_seconds")))
    S = pd.DataFrame(seed_rows)
    y = preds[("e2", 42)].y_true.to_numpy()
    assert all(p.sample_id.equals(preds[("e2", 42)].sample_id) for p in preds.values())
    words = preds[("e2", 42)].drop_duplicates("y_true").set_index("y_true").word.sort_index().reindex(range(100)).to_numpy()
    w2i = {w: i for i, w in enumerate(words)}

    # ---- §3 rule, paired seeds
    bidx = boot_indices(len(y), strata=y)
    G, bf, ba = [], [], []
    for s in SEEDS:
        pr, pe = preds[("e2", s)].y_pred.to_numpy(), preds[("e4", s)].y_pred.to_numpy()
        f = np.array([macro_f1(y[i], pe[i]) - macro_f1(y[i], pr[i]) for i in bidx])
        a = np.array([(pe[i] == y[i]).mean() - (pr[i] == y[i]).mean() for i in bidx])
        bf.append(f)
        ba.append(a)
        G.append(dict(seed=s, e2_f1=macro_f1(y, pr), e4_f1=macro_f1(y, pe), f1_change=macro_f1(y, pe) - macro_f1(y, pr),
                      f1_ci_lo=ci(f)[0], f1_ci_hi=ci(f)[1], e2_acc=(pr == y).mean(), e4_acc=(pe == y).mean(),
                      acc_change=(pe == y).mean() - (pr == y).mean(), acc_ci_lo=ci(a)[0], acc_ci_hi=ci(a)[1],
                      e4_only_correct=int(((pe == y) & (pr != y)).sum()), e2_only_correct=int(((pr == y) & (pe != y)).sum())))
    G = pd.DataFrame(G)

    # ---- per class (seed means of P, R, F1)
    P = {m: np.mean([prf(y, preds[(m, s)].y_pred.to_numpy()) for s in SEEDS], axis=0) for m in ("e2", "e4")}
    PC = pd.DataFrame({"word": words, "support": np.bincount(y, minlength=100),
                       **{f"{m}_{k}": P[m][i] for m in ("e2", "e4") for i, k in enumerate(("precision", "recall", "f1"))}})
    PC["f1_diff"] = PC.e4_f1 - PC.e2_f1
    # per-class F1 change in each seed: how consistent is a class's change across seeds
    seedwise = np.stack([prf(y, preds[("e4", s)].y_pred.to_numpy())[2] - prf(y, preds[("e2", s)].y_pred.to_numpy())[2]
                         for s in SEEDS])
    PC["seeds_better"] = (seedwise > 0).sum(0)
    PC["seeds_worse"] = (seedwise < 0).sum(0)
    strong = PC.e2_f1 >= 0.8
    breadth = {"classes_better": int((PC.f1_diff > 0).sum()), "classes_worse": int((PC.f1_diff < 0).sum()),
               "classes_unchanged": int((PC.f1_diff == 0).sum()),
               "classes_better_by_0.05": int((PC.f1_diff >= 0.05).sum()), "classes_worse_by_0.05": int((PC.f1_diff <= -0.05).sum()),
               "median_class_change": float(PC.f1_diff.median()),
               "share_of_total_gain_from_top5_classes": float(PC.f1_diff.nlargest(5).sum() / PC.f1_diff.sum()) if PC.f1_diff.sum() > 0 else None,
               "strong_classes_e2_f1_ge_0.8": int(strong.sum()),
               "strong_class_regressions_ge_0.10": PC.loc[strong & (PC.f1_diff <= -0.10), ["word", "e2_f1", "e4_f1"]].round(3).to_dict("records"),
               "strong_classes_mean_change": float(PC.loc[strong, "f1_diff"].mean())}
    zero = PC.loc[PC.e4_f1 == 0, "word"].tolist()
    better = int((G.f1_change > 0).sum())
    mean_change, mci = float(G.f1_change.mean()), ci(np.mean(bf, axis=0))
    rule = {"mean_f1_change": mean_change, "mean_f1_change_ci": mci,
            "mean_acc_change": float(G.acc_change.mean()), "mean_acc_change_ci": ci(np.mean(ba, axis=0)),
            "seeds_better": better, "sign_test_p": sign_test(better, 5), "classes_with_zero_f1_e4": zero,
            "rule_mean_ge_0.02": bool(mean_change >= 0.02), "rule_ge_4_of_5": bool(better >= 4), "rule_no_zero_class": not zero,
            "accuracy_comparable_ge_-0.005": bool(G.acc_change.mean() >= -0.005)}
    rule["improvement_rule_met"] = bool(rule["rule_mean_ge_0.02"] and rule["rule_ge_4_of_5"] and rule["rule_no_zero_class"])

    # ---- weak classes, named pairs, confusion matrices
    W = PC.set_index("word").loc[WEAK, ["support", "e2_precision", "e4_precision", "e2_recall", "e4_recall", "e2_f1", "e4_f1",
                                        "f1_diff", "seeds_better", "seeds_worse"]].reset_index()
    pair_rows = []
    for a, b in PAIRS:
        r = {"pair": f"{a}->{b}", "val_support_of_true": int((y == w2i[a]).sum())}
        for m in ("e2", "e4"):
            r[f"{m}_errors_5seeds"] = int(sum(((preds[(m, s)].word == a) & (preds[(m, s)].pred_word == b)).sum() for s in SEEDS))
            r[f"{m}_s1_errors"] = int(((preds[(m, 1)].word == a) & (preds[(m, 1)].pred_word == b)).sum())
        pair_rows.append(r)
    PR = pd.DataFrame(pair_rows)
    CM = {m: sum(confusion_matrix(y, preds[(m, s)].y_pred.to_numpy(), labels=range(100)) for s in SEEDS) for m in ("e2", "e4")}
    top = []
    for m in ("e2", "e4"):
        off = CM[m].copy()
        np.fill_diagonal(off, 0)
        for k in np.argsort(-off, axis=None)[:15]:
            i, j = divmod(int(k), 100)
            top.append(dict(model=m, true=words[i], pred=words[j], count_5seeds=int(off[i, j]),
                            other_model_count=int(CM["e4" if m == "e2" else "e2"][i, j])))
    TC = pd.DataFrame(top)
    off2, off4 = CM["e2"] - np.diag(np.diag(CM["e2"])), CM["e4"] - np.diag(np.diag(CM["e4"]))
    confusion_summary = {"errors_5seeds": {"e2": int(off2.sum()), "e4": int(off4.sum())},
                         "distinct_confused_pairs": {"e2": int((off2 > 0).sum()), "e4": int((off4 > 0).sum())},
                         "pairs_with_ge_3_errors": {"e2": int((off2 >= 3).sum()), "e4": int((off4 >= 3).sum())}}

    # ---- E2 s1 vs E4 s1 (the exported candidate's seed)
    p2, p4 = preds[("e2", 1)].y_pred.to_numpy(), preds[("e4", 1)].y_pred.to_numpy()
    f2, f4 = prf(y, p2)[2], prf(y, p4)[2]
    s1 = {"e2_s1": {"acc": float((p2 == y).mean()), "macro_f1": macro_f1(y, p2)},
          "e4_s1": {"acc": float((p4 == y).mean()), "macro_f1": macro_f1(y, p4)},
          "classes_better": int((f4 > f2).sum()), "classes_worse": int((f4 < f2).sum()),
          "e4_best_seed_by_val_f1": int(G.loc[G.e4_f1.idxmax(), "seed"]), "e4_best_seed_val_f1": float(G.e4_f1.max())}

    # ---- robustness (validation; E0 perturbations + E4 magnitudes)
    import e0_03_robustness as rob  # noqa: E402
    rows, X = rob.val_inputs()
    assert rows.sample_id.equals(preds[("e2", 42)].sample_id)
    XS = spatial_inputs(rows)
    RB = []
    for name, dd in (("e2", ref), ("e4", e4)):
        for s, d in dd.items():
            model, _ = load_run(d)
            pc_ = logits(model, keep(X["clean"])).argmax(1)
            if not (pc_ == preds[(name, s)].y_pred.to_numpy()).all():
                raise RuntimeError(f"{name} seed {s}: clean validation inputs do not reproduce the saved predictions")
            inputs = {**{p: keep(X[p]) for p in PERTURBATIONS if p != "clean"}, **XS}
            for p, xp in inputs.items():
                pp = logits(model, xp).argmax(1)
                RB.append(dict(model=name, seed=s, perturbation=p, d_accuracy=(pp == y).mean() - (pc_ == y).mean(),
                               changed=(pp != pc_).mean()))
    RB = pd.DataFrame(RB).pivot_table(index="perturbation", columns="model", values=["d_accuracy", "changed"], aggfunc="mean")
    RB.columns = [f"{a}_{b}" for a, b in RB.columns]
    RB = RB.reset_index()

    # ---- webcam development replay set (paired with E2's saved predictions)
    man = pd.read_csv(REPLAY / "manifest.csv")
    Xw = keep(np.load(REPLAY / "features.npz")["X"])
    classes = json.loads((PROJECT_ROOT / "models/candidates/hands_pose_w30_bilstm_e100_s3/class_mapping.json").read_text())["index_to_class"]
    core = (man.core & man.excluded.isna()).to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    WR = []
    for s, d in e4.items():
        model, _ = load_run(d)
        topk = np.argsort(-logits(model, Xw), axis=1)[:, :5]
        pe = np.array([classes[str(topk[r, 0])] if r >= 0 else None for r in man.feature_row], dtype=object)
        t5 = np.array([(r >= 0) and (e in [classes[str(k)] for k in topk[r]]) for r, e in zip(man.feature_row, man.expected)])
        ce = pe == man.expected.to_numpy()
        pd.DataFrame({"session": man.session, "attempt": man.attempt, "expected": man.expected, "core": core,
                      "predicted": pe, "correct": ce, "top5": t5}).to_csv(out / f"webcam_predictions_e4_s{s}.csv", index=False)
        r2 = pd.read_csv(E2_WEBCAM / f"webcam_predictions_e2_s{s}.csv")
        cr, t5r = r2.correct.to_numpy().astype(bool), r2.top5.to_numpy().astype(bool)
        b, c = int((ce & ~cr)[core].sum()), int((cr & ~ce)[core].sum())
        WR.append(dict(seed=s, core_attempts=int(core.sum()), e2_top1=cr[core].mean(), e4_top1=ce[core].mean(),
                       e2_top5=t5r[core].mean(), e4_top5=t5[core].mean(), e4_only=b, e2_only=c, exact_mcnemar_p=sign_test(b, b + c)))
    WR = pd.DataFrame(WR)

    pd.DataFrame(checks).to_csv(out / "config_checks.csv", index=False)
    S.to_csv(out / "per_seed.csv", index=False)
    G.to_csv(out / "val_change_paired.csv", index=False)
    PC.to_csv(out / "per_class_val.csv", index=False)
    W.to_csv(out / "weak_classes.csv", index=False)
    PR.to_csv(out / "confusion_pairs.csv", index=False)
    TC.to_csv(out / "top_confusions.csv", index=False)
    np.savez_compressed(out / "confusion_val_5seeds.npz", e2=CM["e2"], e4=CM["e4"], labels=words)
    RB.to_csv(out / "robustness.csv", index=False)
    WR.to_csv(out / "webcam_replay_paired.csv", index=False)
    agg = S.groupby("model")[["val_macro_f1", "val_accuracy", "train_accuracy", "train_minus_val_acc", "best_epoch"]].agg(["mean", "std"])
    summary = {"rule": rule, "breadth": breadth, "confusions": confusion_summary, "seed1": s1,
               "configs_ok": bool(all(c["spec_equal"] and c["config_diff_only_augmentation"] and c["temporal_part_equal"]
                                      and c["dropped_columns_match"] and c["feature_dim"] == 221
                                      and c["test_evaluated"] is False and c["no_test_files"] for c in checks)),
               "mean_sd": {f"{a}_{b}": v for (a, b), v in agg.to_dict().items()},
               "webcam_core_top1_mean": {"e2": float(WR.e2_top1.mean()), "e4": float(WR.e4_top1.mean())},
               "webcam_core_top5_mean": {"e2": float(WR.e2_top5.mean()), "e4": float(WR.e4_top5.mean())},
               "note": "validation and webcam development set only; test not evaluated"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    pd.set_option("display.width", 250)
    print(json.dumps(summary, indent=1, default=float))
    for t in (agg.round(4), G.round(4), W.round(3), PR, TC, RB.round(4), WR.round(4)):
        print(t.to_string())
    print(f"saved to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
