import argparse
import json
from csv import DictReader
from vectorizer import Vectorizer
from logistic_regression import LogisticRegression
import json
from sklearn.metrics import roc_auc_score
import numpy as np
import random
import os
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, auc
)

def add_main_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--plco_data_path",
        default="/Users/aaronyan/Desktop/cph100a/coding/CPH100_25_release/project1/proj1_data/lung_prsn.csv",
        help="Location of PLCO csv",
    )

    parser.add_argument(
        "--learning_rate",
        default=1e-3,
        type=float,
        help="Learning rate to use for SGD",
    )

    parser.add_argument(
        "--regularization_lambda",
        default=0.0001,
        type=float,
        help="Weight to use for L2 regularization",
    )

    parser.add_argument(
        "--batch_size",
        default=64,
        type=int,
        help="Batch_size to use for SGD"
    )

    parser.add_argument(
        "--num_epochs",
        default=500,
        type=int,
        help="number of epochs to use for training"
    )

    parser.add_argument(
        "--results_path",
        default="/Users/aaronyan/Desktop/cph100a/coding/CPH100_25_release/project1/proj1_data/hyper_tune.json",
        help="Where to save results"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="/Users/aaronyan/Desktop/cph100a/coding/CPH100_25_release/project1/proj1_data",
        help="If set, write run artifacts/metrics into this directory"
    )

    parser.add_argument(
        "--project_root",
        type=str,
        default=str(Path(__file__).resolve().parent),  # folder of dispatcher.py
        help="Directory to run training from (where main.py and code live)"
    )

    parser.add_argument(
        "--entrypoint",
        type=str,
        default="main.py",
        help="Training entrypoint script path (relative to --project_root or absolute)"
    )

    return parser
import numpy as np
from sklearn.metrics import roc_curve

def _safe_div(a, b):
    return a / b if b else float('nan')

def _confusion_from_binary(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp, fp, tn, fn

def _is_blank_level(v):
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def _metrics_from_binary(y_true, y_pred):
    tp, fp, tn, fn = _confusion_from_binary(y_true, y_pred)
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "PPV": _safe_div(tp, tp + fp),
        "NPV": _safe_div(tn, tn + fn),
        "prevalence": _safe_div(tp + fn, tp + fp + tn + fn),
    }

def eval_nlst_baseline(y_true, y_nlst_with_nans):
    mask = ~np.isnan(y_nlst_with_nans)
    y_true_m = np.asarray(y_true)[mask].astype(int)
    y_nlst_m = np.asarray(y_nlst_with_nans)[mask].astype(int)
    res = _metrics_from_binary(y_true_m, y_nlst_m)
    res["n"] = int(mask.sum())
    return res

def find_threshold_to_match_specificity(y_true, y_score, target_specificity):
    # ROC gives fpr, tpr at many thresholds
    fpr, tpr, thr = roc_curve(y_true.astype(int), y_score.astype(float))
    spec = 1.0 - fpr
    idx = int(np.nanargmin(np.abs(spec - target_specificity)))
    return float(thr[idx]), float(tpr[idx]), float(spec[idx])

def choose_threshold_youden_on_validation(y_val, s_val):
    # Choose once on the validation set: argmax (sensitivity + specificity - 1)
    fpr, tpr, thr = roc_curve(y_val.astype(int), s_val.astype(float))
    J = tpr - fpr
    i = int(np.argmax(J))
    return float(thr[i]), float(tpr[i]), float(1 - fpr[i])

def subgroup_metrics_at_threshold(y_true, y_score, threshold, groups_dict, out_csv=None):
    """
    Compute metrics at a fixed threshold for each level of each subgroup,
    skipping rows with blank/None/NaN subgroup values.
    """
    import csv, os
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score, dtype=float) >= float(threshold)).astype(int)

    rows = []
    for gname, gvals in groups_dict.items():
        gvals = np.asarray(gvals, dtype=object)

        # keep only non-blank subgroup entries
        keep = np.array([not _is_blank_level(v) for v in gvals], dtype=bool)
        if not keep.any():
            continue

        gv = gvals[keep]; yt = y_true[keep]; yp = y_pred[keep]

        for lv in np.unique(gv):
            m = (gv == lv)
            if m.sum() == 0:
                continue
            tp, fp, tn, fn = _confusion_from_binary(yt[m], yp[m])
            def sd(a,b): return a / b if b else float('nan')
            rows.append([
                gname, str(lv), int(m.sum()),
                sd(tp+fn, tp+fp+tn+fn),            # prevalence
                sd(tp, tp+fn),                     # sensitivity
                sd(tn, tn+fp),                     # specificity
                sd(tp, tp+fp),                     # PPV
            ])

    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group","level","n","prevalence","sensitivity","specificity","PPV"])
            w.writerows(rows)
        print(f"Wrote subgroup metrics to {out_csv}")

    return rows



def _compute_nlst_operating_point(y_true, y_nlst):
    """
    Given ground truth y_true (0/1) and NLST decisions y_nlst (0/1),
    return ROC and PR coordinates for the single NLST operating point.
    """
    y_true = np.asarray(y_true).astype(int)
    y_nlst = np.asarray(y_nlst).astype(int)

    tp = np.sum((y_nlst == 1) & (y_true == 1))
    fp = np.sum((y_nlst == 1) & (y_true == 0))
    fn = np.sum((y_nlst == 0) & (y_true == 1))
    tn = np.sum((y_nlst == 0) & (y_true == 0))

    p = tp + fn  # positives
    n = fp + tn  # negatives

    tpr = tp / p if p > 0 else float("nan")         # recall
    fpr = fp / n if n > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tpr
    return {"TPR": tpr, "FPR": fpr, "precision": precision, "recall": recall}


def _plot_roc_pr_curves(y_true, y_score, y_nlst, out_dir=None, fname_prefix="best_model"):
    """
    y_true: full-length 0/1 array (test set)
    y_score: full-length predicted probabilities
    y_nlst: full-length array; may contain NaNs for missing NLST flags
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_nlst = np.asarray(y_nlst, dtype=float)   # allow NaNs

    # --- Sanity
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(f"len(y_true)={y_true.size} != len(y_score)={y_score.size}")
    if y_nlst.shape[0] != y_true.shape[0]:
        print("Warning: len(y_nlst) != len(y_true); skipping NLST marker.")
        y_nlst = None  # will skip marker

    # --- ROC/PR on the full test set
    from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    import matplotlib.pyplot as plt
    fig1, ax1 = plt.subplots()
    ax1.plot(fpr, tpr, label=f"Model (AUC = {roc_auc:.3f})")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("ROC Curve (Test)")

    fig2, ax2 = plt.subplots()
    ax2.plot(recall, precision, label=f"Model (AP = {ap:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision–Recall Curve (Test)")

    # --- NLST operating point computed on rows where NLST is available
    if y_nlst is not None:
        mask = ~np.isnan(y_nlst)
        if mask.any():
            y_nlst_int = y_nlst[mask].astype(int)
            # need both classes present in NLST decisions
            if np.unique(y_nlst_int).size >= 2:
                nlst_pt = _compute_nlst_operating_point(y_true[mask], y_nlst_int)
                ax1.scatter([nlst_pt["FPR"]], [nlst_pt["TPR"]], s=80, label="NLST operating point")
                ax2.scatter([nlst_pt["recall"]], [nlst_pt["precision"]], s=80, label="NLST operating point")
            else:
                print("Skipping NLST marker: only one NLST class present in available rows.")
        else:
            print("Skipping NLST marker: no valid NLST flags.")

    for ax in (ax1, ax2):
        ax.legend()
        ax.figure.tight_layout()

    if out_dir:
        import os
        os.makedirs(out_dir, exist_ok=True)
        p1 = os.path.join(out_dir, f"{fname_prefix}_roc.png")
        p2 = os.path.join(out_dir, f"{fname_prefix}_pr.png")
        fig1.savefig(p1, dpi=160)
        fig2.savefig(p2, dpi=160)
        plt.close(fig1); plt.close(fig2)
        print(f"Saved ROC to {p1}")
        print(f"Saved PR  to {p2}")
    else:
        plt.show()

from sklearn.metrics import roc_curve

def threshold_at_min_sensitivity(y_val, s_val, min_sens=0.90):
    """
    Choose the highest-specificity threshold whose TPR >= min_sens
    (computed on VALIDATION set). Returns (threshold, sens, spec).
    """
    y_val = np.asarray(y_val).astype(int)
    s_val = np.asarray(s_val).astype(float)
    fpr, tpr, thr = roc_curve(y_val, s_val)      # thresholds align with fpr/tpr
    ok = tpr >= float(min_sens)
    if not np.any(ok):
        # fallback: best TPR achievable (usually means min_sens is too strict)
        i = int(np.argmax(tpr))
        return float(thr[i]), float(tpr[i]), float(1 - fpr[i])

    idxs = np.where(ok)[0]
    # among feasible points pick the one with MIN fpr (=> MAX specificity)
    best = idxs[np.argmin(fpr[idxs])]
    return float(thr[best]), float(tpr[best]), float(1 - fpr[best])

def binarize_at_threshold(scores, tau):
    scores = np.asarray(scores, dtype=float)
    return (scores >= float(tau)).astype(int)

def confusion_and_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred==1)&(y_true==1)).sum())
    fp = int(((y_pred==1)&(y_true==0)).sum())
    tn = int(((y_pred==0)&(y_true==0)).sum())
    fn = int(((y_pred==0)&(y_true==1)).sum())
    def sd(a,b): return a / b if b else float('nan')
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "sensitivity": sd(tp, tp+fn),           # TPR / recall
        "specificity": sd(tn, tn+fp),           # TNR
        "PPV": sd(tp, tp+fp),                   # precision
        "NPV": sd(tn, tn+fn),
        "prevalence": sd(tp+fn, tp+fp+tn+fn),
    }



def _subgroup_auc_report(y_true, y_score, groups_dict, out_dir=None, fname="subgroup_auc.csv"):
    """
    Compute AUC by subgroup for each grouping variable in groups_dict.
    Skips rows where the group value is blank/whitespace, None, or NaN.
    """
    import csv, os
    rows = []
    summary = {}

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    def _is_blank(v):
        if v is None:
            return True
        # float NaN
        try:
            if isinstance(v, float) and np.isnan(v):
                return True
        except Exception:
            pass
        # strings: empty or whitespace or common "missing" tokens
        if isinstance(v, str):
            s = v.strip()
            if s == "" or s.lower() in {"na", "n/a", "null", "none"}:
                return True
        return False

    for gname, gvals in groups_dict.items():
        gvals = np.asarray(gvals, dtype=object)

        # keep only non-blank entries for this group
        keep = np.array([not _is_blank(v) for v in gvals], dtype=bool)
        if not keep.any():
            summary[gname] = float("nan")
            continue

        gv = gvals[keep]
        yt = y_true[keep]
        ys = y_score[keep]

        levels = np.unique(gv)
        aucs = {}
        for lv in levels:
            m = (gv == lv)
            n = int(m.sum())
            pos = int(yt[m].sum())
            neg = n - pos
            if n == 0 or pos == 0 or neg == 0:
                auc_val = float("nan")
            else:
                auc_val = roc_auc_score(yt[m], ys[m])
            aucs[lv] = auc_val
            rows.append([gname, str(lv), n, (pos / n if n > 0 else float("nan")), auc_val])

        # max pairwise AUC difference (ignore NaNs)
        finite = [v for v in aucs.values() if np.isfinite(v)]
        if len(finite) >= 2:
            diffs = []
            levs = list(aucs.keys())
            for i in range(len(levs)):
                for j in range(i + 1, len(levs)):
                    vi, vj = aucs[levs[i]], aucs[levs[j]]
                    if np.isfinite(vi) and np.isfinite(vj):
                        diffs.append(abs(vi - vj))
            summary[gname] = max(diffs) if diffs else float("nan")
        else:
            summary[gname] = float("nan")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, fname)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "level", "n", "pos_rate", "auc"])
            w.writerows(rows)
        print(f"Wrote subgroup AUC table to {csv_path}")

    return summary



def load_data(args: argparse.Namespace) -> tuple[list, list, list]:
    '''
    Load PLCO data from csv file and split into train validation and testing sets.
    '''
    reader = DictReader(open(args.plco_data_path,"r"))
    rows = [r for r in reader]
    NUM_TRAIN, NUM_VAL = 100000, 25000
    random.seed(0)
    random.shuffle(rows)
    train, val, test = rows[:NUM_TRAIN], rows[NUM_TRAIN:NUM_TRAIN+NUM_VAL], rows[NUM_TRAIN+NUM_VAL:]

    print(f"Data split: {len(train)} train, {len(val)} val, {len(test)} test samples")
    return train, val, test

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser = add_main_args(parser)
    args = parser.parse_args()
    return args

def main(args: argparse.Namespace) -> dict:
    print(args)
    print("Loading data from {}".format(args.plco_data_path))
    train, val, test = load_data(args)

    # TODO: Define feature configuration for your model
    # Example configurations:
    # For age-only model: feature_config = {"numerical": ["age"]}
    # For full model: feature_config = {
    #     "numerical": ["age", "pack_years"],  # Features to normalize
    #     "categorical": ["sex", "race7"],     # Features for one-hot encoding
    #     "ordinal": ["educat"]                # Features for integer encoding
    # }
    feature_config = {"numerical": ["age", "bmi_curr", "pack_years"],
                      "categorical": ["sex", "lung_fh", "bronchit_f", "race7", "cig_stat"],
                      "ordinal": ["educat"]}

    print("Initializing vectorizer and extracting features")
    # TODO: Implement a vectorizer to convert the questionnaire features into a feature vector
    plco_vectorizer = Vectorizer(feature_config)

    # TODO: Fit the vectorizer on the training data (i.e. compute means for normalization, etc)
    plco_vectorizer.fit(train)

    # TODO: Featurize the training, validation and testing data
    train_X = plco_vectorizer.transform(train)
    val_X = plco_vectorizer.transform(val)
    test_X = plco_vectorizer.transform(test)

    train_Y = np.array([int(r["lung_cancer"]) for r in train])
    val_Y = np.array([int(r["lung_cancer"]) for r in val])
    test_Y = np.array([int(r["lung_cancer"]) for r in test])

    print("Training model")

    # TODO: Initialize and train a logistic regression model
    model = LogisticRegression(
        num_epochs=args.num_epochs, 
        learning_rate=args.learning_rate, 
        batch_size=args.batch_size, 
        regularization_lambda=args.regularization_lambda, 
        verbose=True
    )

    # after you build train_X, train_Y, val_X, val_Y and create the model:
    model.fit(train_X, train_Y, val_data=(val_X, val_Y))  # val_data optional but recommended

    # now you have per-epoch curves:
    epochs = model.history_["epoch"]
    train_loss = model.history_["train_loss"]
    val_loss = model.history_["val_loss"]

    # example plot
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (9, 6),
        "figure.dpi": 150,

        # base font size (scales most things)
        "font.size": 18,

        # fine-grained control
        "axes.titlesize": 22,
        "axes.labelsize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 18,
        "legend.title_fontsize": 18,
    })
        
    plt.plot(epochs, train_loss, label="Train")
    if any(v is not None for v in val_loss):
        plt.plot(epochs, [v if v is not None else np.nan for v in val_loss], label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Validation Loss"); plt.legend(); plt.tight_layout()
    plt.show()

    print("Evaluating model")

    pred_train_Y = model.predict_proba(train_X)
    pred_val_Y = model.predict_proba(val_X)

    results = {
        "train_auc": roc_auc_score(train_Y, pred_train_Y),
        "val_auc": roc_auc_score(val_Y, pred_val_Y)
    }

    print(results)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)                    # <— add this
        metrics_path = os.path.join(args.output_dir, "metrics.json")
        with open(metrics_path, "w") as f:                             # <— this now succeeds
            json.dump(results, f, indent=2)
        print(f"Wrote metrics to {metrics_path}")

    # keep your existing results_path write (optional)
    print("Saving results to {}".format(args.results_path))
    json.dump(results, open(args.results_path, "w"), indent=True, sort_keys=True)

    # Print AUC on validation set. Note, you always want to use validation set to tune your model.
    print(f"Validation AUC: {results['val_auc']}")

    # --- helper: robust parse of 0/1/yes/no/true/false/blank to {0,1,NaN}
    def _parse_bool01(v):
        if v is None:
            return np.nan
        s = str(v).strip().lower()
        if s == "":
            return np.nan
        if s in ("1", "true", "t", "yes", "y"):
            return 1.0
        if s in ("0", "false", "f", "no", "n"):
            return 0.0
        # try numeric like "1.0"
        try:
            f = float(s)
            if f in (0.0, 1.0):
                return f
        except Exception:
            pass
        return np.nan


    # ===== Test-set evaluation (best model) =====
    print("\nEvaluating on TEST set")
    pred_test_Y = model.predict_proba(test_X)
    test_auc = roc_auc_score(test_Y, pred_test_Y)
    print(f"Test AUC: {test_auc:.4f}")

    # NLST operating point prep
    if all(("nlst_flag" in r) for r in test):
        # Build raw NLST array with NaNs for blanks/unrecognized values
        y_nlst_raw = np.array([_parse_bool01(r.get("nlst_flag")) for r in test], dtype=float)

        # Report how many are missing
        n_missing = int(np.isnan(y_nlst_raw).sum())
        print(f"NLST flags on TEST: {y_nlst_raw.size - n_missing} valid, {n_missing} missing")

        # For plotting the NLST operating point, require valid flags and both classes present
        mask_nlst = ~np.isnan(y_nlst_raw)
        if mask_nlst.sum() > 0 and len(np.unique(y_nlst_raw[mask_nlst])) >= 2:
            y_nlst = y_nlst_raw[mask_nlst].astype(int)
            _plot_roc_pr_curves(
                y_true=test_Y[mask_nlst],
                y_score=pred_test_Y[mask_nlst],
                y_nlst=y_nlst,
                out_dir=args.output_dir,
                fname_prefix="best_model"
            )
        else:
            print("Skipping NLST operating-point marker: NLST flags missing or single-class in test subset.")

    else:
        raise KeyError("Column 'nlst_flag' not found in test rows. Ensure your CSV has it.")

    # Plots: ROC + PR with NLST operating point
    y_nlst_raw = np.array([_parse_bool01(r.get("nlst_flag")) for r in test], dtype=float)
    _plot_roc_pr_curves(
        y_true=test_Y,
        y_score=pred_test_Y,
        y_nlst=y_nlst_raw,          # full length with NaNs
        out_dir=args.output_dir,
        fname_prefix="best_model"
    )


    # Subgroup AUCs
    groups = {
        "sex":      np.array([r.get("sex") for r in test]),
        "race7":    np.array([r.get("race7") for r in test]),
        "educat":   np.array([r.get("educat") for r in test]),
        "cig_stat": np.array([r.get("cig_stat") for r in test]),
        "nlst_flag": y_nlst_raw,  # keep NaNs; subgroup code will ignore them
    }
    subg_summary = _subgroup_auc_report(
        y_true=test_Y, y_score=pred_test_Y, groups_dict=groups,
        out_dir=args.output_dir, fname="subgroup_auc.csv"
    )


    print("\nMax AUC difference by subgroup (ignoring NaNs):")
    for g, diff in subg_summary.items():
        print(f"  {g:10s} : {diff:.3f}" if np.isfinite(diff) else f"  {g:10s} : NA (insufficient class variety)")



    # y_nlst_raw is your float vector with NaNs for missing; build it like you did before
    nlst_baseline = eval_nlst_baseline(test_Y, y_nlst_raw)
    print("NLST baseline on TEST:", {k: v for k, v in nlst_baseline.items()
                                    if k in ("n","sensitivity","specificity","PPV")})
    
    mask_nlst = ~np.isnan(y_nlst_raw)
    target_spec = nlst_baseline["specificity"]  # computed on same subset

    thr_match, sens_match, spec_match = find_threshold_to_match_specificity(
        y_true=test_Y[mask_nlst],
        y_score=pred_test_Y[mask_nlst],
        target_specificity=target_spec,
    )
    print(f"Matched specificity {spec_match:.3f} -> model sensitivity {sens_match:.3f} at threshold {thr_match:.4f}")


    groups = {
        "sex":      np.array([r.get("sex") for r in test]),
        "race7":    np.array([r.get("race7") for r in test]),
        "educat":   np.array([r.get("educat") for r in test]),
        "cig_stat": np.array([r.get("cig_stat") for r in test]),
        "nlst_flag": y_nlst_raw,   # keep NaNs; subgroup function drops them
    }
    subgroup_csv = None
    if args.output_dir:
        subgroup_csv = os.path.join(args.output_dir, "subgroup_metrics_at_threshold.csv")

    # 1) Choose τ on VALIDATION (don’t peek at test here)
    val_scores = model.predict_proba(val_X)
    tau, sens_val, spec_val = threshold_at_min_sensitivity(val_Y, val_scores, min_sens=0.90)
    print(f"Chosen τ (VAL): {tau:.4f}  sens={sens_val:.3f}  spec={spec_val:.3f}")

    # 2) Apply τ to TEST and report metrics
    test_scores = model.predict_proba(test_X)
    y_pred_test = binarize_at_threshold(test_scores, tau)
    mets_test = confusion_and_metrics(test_Y, y_pred_test)
    print({k: mets_test[k] for k in ("sensitivity","specificity","PPV","NPV","prevalence")})


    rows = subgroup_metrics_at_threshold(
        y_true=test_Y,
        y_score=pred_test_Y,
        threshold=tau,                # the threshold you selected on VAL
        groups_dict=groups,
        out_csv=subgroup_csv
    )
    print(f"Wrote subgroup metrics to: {subgroup_csv}" if subgroup_csv else "Subgroup metrics computed.")


    print("Done")

    return results


if __name__ == '__main__':
    __spec__ = None
    args = parse_args()
    main(args)