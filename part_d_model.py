"""Part D: churn model, leakage check, model comparison, imbalance handling and a threshold chosen in rupees.

Run after part_b_reconcile.py:  python part_d_model.py
Reads outputs/subscriber_features.csv in file order (subscriber_id); every random choice uses 42.
"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAK_COLS = ["retention_offer_declined", "cancellation_reason"]

# Fixed economics (INR)
CONTACT_COST_INR = 500
RETENTION_RATE = 0.35
VALUE_RETAINED_INR = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]       # 0.10, 0.15, ..., 0.70


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")              # file order, never re-sorted
    df["tickets_90d"] = df["tickets_90d"].fillna(0)                   # empty count = no ticket
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def net_value(tp, fp, cost=CONTACT_COST_INR):
    return tp * RETENTION_RATE * VALUE_RETAINED_INR - (tp + fp) * cost


# ------------------------------------------------------------------ Task 1
def split_and_baseline(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    lazy = np.zeros(len(y_te), dtype=int)
    info = {"train_rows": len(X_tr), "test_rows": len(X_te), "train_churners": int(y_tr.sum()),
            "test_churners": int(y_te.sum()), "lazy_accuracy": round(accuracy_score(y_te, lazy), 4),
            "lazy_recall": recall_score(y_te, lazy, zero_division=0)}
    return (X_tr, X_te, y_tr, y_te), info


# ------------------------------------------------------------------ Task 2
def leakage(df, X, y, split):
    scan = df[NUMERIC].copy()
    scan["avg_resolution_hours"] = scan["avg_resolution_hours"].fillna(scan["avg_resolution_hours"].median())
    scan["retention_offer_declined"] = df["retention_offer_declined"]
    scan["cancellation_reason"] = (df["cancellation_reason"] != "").astype(int)
    rows = []
    for c in scan.columns:
        a = roc_auc_score(y, scan[c])
        auc = max(a, 1 - a)
        rows.append((c, round(auc, 4), auc >= 0.90))
    scan_df = pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])

    X_tr, X_te, y_tr, y_te = split
    X_leak = X.copy()
    X_leak["retention_offer_declined"] = scan["retention_offer_declined"]
    X_leak["cancellation_reason"] = scan["cancellation_reason"]
    comp = []
    for variant, data in [("clean", X), ("with_leaks", X_leak)]:
        m = pipeline(lr()).fit(data.loc[X_tr.index], y_tr)
        auc = roc_auc_score(y_te, m.predict_proba(data.loc[X_te.index])[:, 1])
        coefs = pd.Series(np.abs(m[-1].coef_[0]), index=data.columns)
        top = coefs.idxmax()
        comp.append((variant, round(auc, 4), round(coefs[top], 4), round(coefs.drop(top).median(), 4)))
    comp_df = pd.DataFrame(comp, columns=["variant", "test_auc", "largest_abs_coefficient",
                                          "median_abs_other_coefficients"])
    return scan_df, comp_df


# ------------------------------------------------------------------ Task 3
def model_zoo():
    zoo = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        zoo["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    zoo["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    zoo["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    zoo["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    zoo["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        zoo["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        zoo["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                            random_state=SEED)
    return zoo


def compare_models(X_tr, y_tr):
    rows = []
    for name, model in model_zoo().items():
        r = cross_validate(pipeline(model), X_tr, y_tr, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append({"model": name, "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_m, "cv_auc_std": auc_s, "cv_auc_low": auc_m - 2 * auc_s,
                     "cv_auc_high": auc_m + 2 * auc_s, "cv_accuracy_mean": r["test_accuracy"].mean(),
                     "train_accuracy_mean": r["train_accuracy"].mean(), "fit_seconds_mean": r["fit_time"].mean()})
        print("  %-18s auc %.3f f1 %.3f" % (name, auc_m, rows[-1]["cv_f1_mean"]))
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ Task 4
def scores(y_true, prob, cut=0.5):
    pred = (prob >= cut).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, prob)}


def imbalance(X_tr, X_te, y_tr, y_te):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_tr)   # training rows only
    A_tr, A_te = prep.transform(X_tr), prep.transform(X_te)
    rows = []
    m = lr().fit(A_tr, y_tr)
    rows.append({"strategy": "none", **scores(y_te, m.predict_proba(A_te)[:, 1])})
    m = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(A_tr, y_tr)
    rows.append({"strategy": "class_weight_balanced", **scores(y_te, m.predict_proba(A_te)[:, 1])})
    A_sm, y_sm = SMOTE(random_state=SEED).fit_resample(A_tr, y_tr)                    # never the test rows
    m = lr().fit(A_sm, y_sm)
    rows.append({"strategy": "smote", **scores(y_te, m.predict_proba(A_te)[:, 1])})
    return pd.DataFrame(rows).round(4), len(y_sm), int(y_sm.sum())


# ------------------------------------------------------------------ Task 5
def threshold_table(y_te, prob, cost=CONTACT_COST_INR):
    rows = []
    for t in THRESHOLDS:
        pred = prob >= t
        tp = int((pred & (y_te == 1)).sum())
        fp = int((pred & (y_te == 0)).sum())
        fn = int((~pred & (y_te == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp, cost), 2)})
    return pd.DataFrame(rows)


def choose_threshold(table):
    best = table.loc[table["net_value_inr"].idxmax()]                      # idxmax: first (lowest) on a tie
    f1_best = table.loc[table["f1"].idxmax()]
    return {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
            "f1_optimal_threshold": float(f1_best["threshold"]),
            "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}


# ------------------------------------------------------------------ Task 6
def band(p, T):
    return "High" if p >= T else "Medium" if p >= T / 2 else "Low"


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load()
    split, info = split_and_baseline(X, y)
    X_tr, X_te, y_tr, y_te = split

    scan, comp = leakage(df, X, y, split)
    scan.to_csv("outputs/leakage_scan.csv", index=False)
    comp.to_csv("outputs/leakage_model_comparison.csv", index=False)

    print("cross-validating 16 models ...")
    compare_models(X_tr, y_tr).to_csv("outputs/model_comparison.csv", index=False)

    imb, n_sm, n_sm_churn = imbalance(X_tr, X_te, y_tr, y_te)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    info["smote_train_rows"], info["smote_train_churners"] = n_sm, n_sm_churn
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    model = pipeline(lr()).fit(X_tr, y_tr)
    prob_te = model.predict_proba(X_te)[:, 1]
    table = threshold_table(y_te, prob_te)
    table.to_csv("outputs/threshold_table.csv", index=False)
    chosen = choose_threshold(table)
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)
    # sensitivity for README D-4: the same 13 thresholds with the contact cost doubled to INR 1,000
    doubled = threshold_table(y_te, prob_te, cost=2 * CONTACT_COST_INR)
    doubled[["threshold", "tp", "fp", "net_value_inr"]].to_csv("outputs/threshold_table_cost_doubled.csv", index=False)

    coefs = pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0].round(4)})
    coefs.to_csv("outputs/lr_coefficients.csv", index=False)

    T = chosen["threshold"]
    oof = cross_val_predict(pipeline(lr()), X, y, cv=cv(), method="predict_proba")[:, 1].round(4)
    out = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof})
    out["risk_band"] = out["churn_probability"].map(lambda p: band(p, T))
    out.to_csv("outputs/churn_scores.csv", index=False)
    bands = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": round(roc_auc_score(y, oof), 4), "threshold": T,
               "rows_per_band": {b: int((out["risk_band"] == b).sum()) for b in bands},
               "churn_rate_per_band": {b: round(float(y[out["risk_band"] == b].mean()), 4) for b in bands}}
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({**info, **chosen, **summary}, indent=2))


if __name__ == "__main__":
    main()
