"""Train and evaluate the hybrid quality model.

    python -m iq.train --dataset data/dataset.json --out models --reports reports

Steps
  1. Load the synthetic feature dataset (split by source image).
  2. Tune per-issue decision thresholds on out-of-fold predictions (GroupKFold by source image)
     to maximise F1 - the test sets are never used for any tuning decision.
  3. Fit the final model on all training samples.
  4. Evaluate on the held-out Kodak images and the out-of-domain scikit-image photos.
  5. Compute permutation feature importance (used for explanations) and write reports.
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from . import ISSUE_TYPES
from .degradations import severity_from_intensity
from .model import LABEL_ACCEPTABLE, LABEL_DEFECTIVE, LABEL_DEGRADED, QualityModel

MODEL_VERSION = "1.0.0"


def load_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    rows = data["rows"]
    X = np.array([r["features"] for r in rows], dtype=np.float64)
    Y = np.array([[r["intensities"][k] for k in ISSUE_TYPES] for r in rows], dtype=np.float64)
    S = np.array([r["score"] for r in rows], dtype=np.float64)
    split = np.array([r["split"] for r in rows])
    source = np.array([r["source"] for r in rows])
    kinds = [r.get("kinds", {}) for r in rows]
    return {"X": X, "Y": Y, "S": S, "split": split, "source": source, "kinds": kinds,
            "feature_names": data["feature_names"]}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def tune_thresholds(X: np.ndarray, Y: np.ndarray, groups: np.ndarray, seed: int) -> dict[str, float]:
    """Out-of-fold probability -> best F1 threshold per issue (folds grouped by source image)."""
    gkf = GroupKFold(n_splits=3)
    thresholds: dict[str, float] = {}
    for j, issue in enumerate(ISSUE_TYPES):
        y = (Y[:, j] > 0).astype(int)
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            clf = CalibratedClassifierCV(
                HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                               min_samples_leaf=10, l2_regularization=0.5, random_state=seed + j),
                method="sigmoid", cv=5, ensemble=True)
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        best_t, best_f1 = 0.5, -1.0
        for t in np.arange(0.2, 0.81, 0.025):
            f1 = f1_score(y, (oof >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_t, best_f1 = float(round(t, 3)), f1
        thresholds[issue] = best_t
        print(f"  threshold[{issue}] = {best_t:.3f} (OOF F1 {best_f1:.3f})", flush=True)
    return thresholds


def evaluate_split(model: QualityModel, X: np.ndarray, Y: np.ndarray, S: np.ndarray, source: np.ndarray, name: str,
                   kinds: list[dict[str, str]] | None = None) -> dict[str, Any]:
    n = len(X)
    probs = np.zeros((n, len(ISSUE_TYPES)))
    sev = np.zeros((n, len(ISSUE_TYPES)))
    for j, issue in enumerate(ISSUE_TYPES):
        clf = model.classifiers[issue]
        probs[:, j] = np.mean([c.predict_proba(X)[:, 1] for c in clf.calibrated_classifiers_], axis=0)
        sev[:, j] = np.clip(model.severity_regressors[issue].predict(X), 0, 1)
    scores = np.clip(model.score_regressor.predict(X), 0, 100)

    per_issue: dict[str, Any] = {}
    for j, issue in enumerate(ISSUE_TYPES):
        y = (Y[:, j] > 0).astype(int)
        p = probs[:, j]
        pred = (p >= model.thresholds[issue]).astype(int)
        by_sev: dict[str, Any] = {}
        for bucket in ("low", "medium", "high"):
            m = np.array([severity_from_intensity(v) == bucket for v in Y[:, j]]) & (y == 1)
            if m.any():
                by_sev[bucket] = {"n": int(m.sum()), "recall": float(pred[m].mean())}
        by_kind: dict[str, Any] = {}
        if kinds is not None:
            for kind in sorted({k.get(issue, "") for k in kinds if k.get(issue)}):
                m = np.array([k.get(issue) == kind for k in kinds]) & (y == 1)
                if m.any():
                    by_kind[kind] = {"n": int(m.sum()), "recall": float(pred[m].mean())}
        pos = y == 1
        sev_mae = float(mean_absolute_error(Y[pos, j], sev[pos, j])) if pos.any() else None
        sev_bucket_acc = float(np.mean([severity_from_intensity(a) == severity_from_intensity(b)
                                        for a, b in zip(Y[pos, j], sev[pos, j])])) if pos.any() else None
        per_issue[issue] = {
            "n_positive": int(y.sum()),
            "n_negative": int((1 - y).sum()),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < n else None,
            "average_precision": float(average_precision_score(y, p)) if y.sum() > 0 else None,
            "brier": float(brier_score_loss(y, p)),
            "ece": expected_calibration_error(y, p),
            "recall_by_severity": by_sev,
            "recall_by_kind": by_kind,
            "severity_mae": sev_mae,
            "severity_bucket_accuracy": sev_bucket_acc,
            "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        }

    # overall label agreement: target label from ground-truth score + gt issues
    def gt_label(score: float, intens: np.ndarray) -> str:
        severe_defect = any(intens[k] >= 0.7 for k, t in enumerate(ISSUE_TYPES) if t in ("corruption", "visual_defect"))
        if severe_defect or score < 40:
            return LABEL_DEFECTIVE
        if score < 70 or intens.max() >= 0.7:
            return LABEL_DEGRADED
        return LABEL_ACCEPTABLE

    labels = [LABEL_ACCEPTABLE, LABEL_DEGRADED, LABEL_DEFECTIVE]
    y_lab = [gt_label(S[i], Y[i]) for i in range(n)]
    pred_lab = []
    for i in range(n):
        x = X[i]
        pred = model.predict_from_vector(x)
        pred_lab.append(pred.quality_label)
    cm = confusion_matrix(y_lab, pred_lab, labels=labels)
    label_acc = float(np.mean(np.array(y_lab) == np.array(pred_lab)))
    exact = np.all((probs >= np.array([model.thresholds[k] for k in ISSUE_TYPES])) == (Y > 0), axis=1)

    # failure cases: largest score errors and confident misclassifications
    err = np.abs(scores - S)
    worst = np.argsort(-err)[:12]
    failures: list[dict[str, Any]] = []
    for i in worst:
        failures.append({
            "source": str(source[i]),
            "true_score": round(float(S[i]), 1),
            "pred_score": round(float(scores[i]), 1),
            "true_issues": {k: round(float(Y[i, j]), 2) for j, k in enumerate(ISSUE_TYPES) if Y[i, j] > 0},
            "pred_issues": {k: round(float(probs[i, j]), 2) for j, k in enumerate(ISSUE_TYPES) if probs[i, j] >= model.thresholds[k]},
        })
    return {
        "name": name,
        "n_samples": n,
        "per_issue": per_issue,
        "macro_f1": float(np.mean([v["f1"] for v in per_issue.values()])),
        "macro_roc_auc": float(np.mean([v["roc_auc"] for v in per_issue.values() if v["roc_auc"] is not None])),
        "exact_match_ratio": float(exact.mean()),
        "score_mae": float(mean_absolute_error(S, scores)),
        "score_rmse": float(np.sqrt(np.mean((S - scores) ** 2))),
        "score_pearson_r": float(np.corrcoef(S, scores)[0, 1]),
        "label_accuracy": label_acc,
        "label_confusion": {"labels": labels, "matrix": cm.tolist()},
        "failure_cases": failures,
    }


def compute_relevance(model: QualityModel, X: np.ndarray, Y: np.ndarray) -> dict[str, dict[str, float]]:
    """|Spearman rho| between each feature and each issue's intensity on the training set."""
    from scipy.stats import spearmanr

    out: dict[str, dict[str, float]] = {}
    for j, issue in enumerate(ISSUE_TYPES):
        rel: dict[str, float] = {}
        for i, name in enumerate(model.feature_names):
            rho = spearmanr(X[:, i], Y[:, j]).correlation
            rel[name] = float(abs(rho)) if np.isfinite(rho) else 0.0
        out[issue] = rel
    return out


def compute_importance(model: QualityModel, X: np.ndarray, Y: np.ndarray, seed: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for j, issue in enumerate(ISSUE_TYPES):
        y = (Y[:, j] > 0).astype(int)
        r = permutation_importance(model.classifiers[issue], X, y, scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=1)
        out[issue] = {name: float(v) for name, v in zip(model.feature_names, r.importances_mean)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--out", default="models")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--version", default=MODEL_VERSION)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    ds = load_dataset(Path(args.dataset))
    if ds["feature_names"] != list(QualityModel().feature_names):
        raise SystemExit("dataset feature set differs from current feature extractor; rebuild the dataset")
    tr = ds["split"] == "train"
    te = ds["split"] == "test"
    ood = ds["split"] == "test_ood"
    X, Y, S = ds["X"], ds["Y"], ds["S"]
    print(f"train {tr.sum()} | test {te.sum()} | test_ood {ood.sum()} | features {X.shape[1]}")

    print("tuning thresholds on out-of-fold predictions...", flush=True)
    thresholds = tune_thresholds(X[tr], Y[tr], ds["source"][tr], args.seed)

    print("fitting final model...", flush=True)
    model = QualityModel()
    model.fit(X[tr], Y[tr], S[tr], version=args.version, seed=args.seed)
    model.thresholds = thresholds
    model.training_info = {
        "dataset": str(args.dataset),
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "n_test_ood": int(ood.sum()),
        "train_sources": sorted(set(ds["source"][tr].tolist())),
        "test_sources": sorted(set(ds["source"][te].tolist())),
        "test_ood_sources": sorted(set(ds["source"][ood].tolist())),
        "positive_rate_train": {k: float((Y[tr, j] > 0).mean()) for j, k in enumerate(ISSUE_TYPES)},
        "seed": args.seed,
    }

    print("computing permutation importance...", flush=True)
    model.feature_importance = compute_importance(model, X[te], Y[te], args.seed)
    model.feature_relevance = compute_relevance(model, X[tr], Y[tr])

    print("evaluating...", flush=True)
    results = {
        "test": evaluate_split(model, X[te], Y[te], S[te], ds["source"][te], "heldout_images",
                               [k for k, m in zip(ds["kinds"], te) if m]),
        "test_ood": evaluate_split(model, X[ood], Y[ood], S[ood], ds["source"][ood], "skimage_out_of_domain",
                                   [k for k, m in zip(ds["kinds"], ood) if m]),
    }
    model.metrics = {
        k: {kk: v[kk] for kk in ("n_samples", "macro_f1", "macro_roc_auc", "exact_match_ratio", "score_mae",
                                 "score_rmse", "score_pearson_r", "label_accuracy", "per_issue", "label_confusion")}
        for k, v in results.items()
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir / "quality_model.joblib"))
    (out_dir / "model_card.json").write_text(json.dumps(model.card(), indent=2))
    rep = Path(args.reports)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "metrics.json").write_text(json.dumps(results, indent=2))
    write_markdown_report(rep / "EVALUATION.md", model, results)

    for k, v in results.items():
        print(f"[{k}] macro-F1 {v['macro_f1']:.3f} | macro-AUC {v['macro_roc_auc']:.3f} | score MAE {v['score_mae']:.2f} "
              f"| label acc {v['label_accuracy']:.3f} | exact-match {v['exact_match_ratio']:.3f}")
        for issue, m in v["per_issue"].items():
            print(f"    {issue:14s} P {m['precision']:.2f} R {m['recall']:.2f} F1 {m['f1']:.2f} AUC {m['roc_auc']:.3f} ECE {m['ece']:.3f}")
    print(f"done in {time.time() - t0:.1f}s -> {out_dir / 'quality_model.joblib'}")


def write_markdown_report(path: Path, model: QualityModel, results: dict[str, Any]) -> None:
    lines = [f"# Evaluation report - model {model.version}", "", f"Trained at {model.trained_at} (UTC).", ""]
    lines += ["Thresholds were tuned on out-of-fold predictions of the training images only; both test sets are unseen.", ""]
    for r in results.values():
        lines += [f"## {r['name']} ({r['n_samples']} samples)", "",
                  f"* Macro F1: **{r['macro_f1']:.3f}**, macro ROC-AUC: **{r['macro_roc_auc']:.3f}**, exact-match (all 7 flags): {r['exact_match_ratio']:.3f}",
                  f"* Quality score MAE: **{r['score_mae']:.2f}**, RMSE {r['score_rmse']:.2f}, Pearson r {r['score_pearson_r']:.3f}",
                  f"* Quality label accuracy (ACCEPTABLE / DEGRADED / DEFECTIVE): **{r['label_accuracy']:.3f}**", "",
                  "| issue | n+ | precision | recall | F1 | ROC-AUC | AP | Brier | ECE | recall low/med/high | severity MAE |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for issue, m in r["per_issue"].items():
            rb = m["recall_by_severity"]
            rec = "/".join(f"{rb[b]['recall']:.2f}" if b in rb else "-" for b in ("low", "medium", "high"))
            lines.append(f"| {issue} | {m['n_positive']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                         f"{m['roc_auc']:.3f} | {m['average_precision']:.3f} | {m['brier']:.3f} | {m['ece']:.3f} | {rec} | "
                         f"{m['severity_mae']:.3f} |")
        cm = r["label_confusion"]
        lines += ["", "Label confusion matrix (rows = truth, cols = prediction; order " + ", ".join(cm["labels"]) + "):", ""]
        lines += ["| | " + " | ".join(cm["labels"]) + " |", "|---|" + "---|" * len(cm["labels"])]
        for lab, row in zip(cm["labels"], cm["matrix"]):
            lines.append(f"| {lab} | " + " | ".join(str(v) for v in row) + " |")
        kind_lines = []
        for issue, m in r["per_issue"].items():
            if m.get("recall_by_kind"):
                kind_lines.append(f"* **{issue}**: " + ", ".join(f"{k} {v['recall']:.2f} (n={v['n']})" for k, v in m["recall_by_kind"].items()))
        if kind_lines:
            lines += ["", "Recall per degradation sub-kind:", ""] + kind_lines
        lines += ["", "Largest score errors (failure cases):", ""]
        for fc in r["failure_cases"][:8]:
            lines.append(f"* `{fc['source']}` true {fc['true_score']} / pred {fc['pred_score']} - true issues {fc['true_issues']} - predicted {fc['pred_issues']}")
        lines.append("")
    lines += ["## Top features per issue (permutation importance, ROC-AUC drop on held-out Kodak)", ""]
    for issue, imp in model.feature_importance.items():
        top = sorted(imp.items(), key=lambda kv: -kv[1])[:6]
        lines.append(f"* **{issue}**: " + ", ".join(f"{k} ({v:.3f})" for k, v in top))
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
