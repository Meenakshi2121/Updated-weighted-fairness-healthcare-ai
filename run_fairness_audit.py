import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
TEST_SIZE = 0.30
MAIN_THRESHOLD = 0.50
AUDIT_GROUPS = ["AfricanAmerican", "Caucasian"]


def weighted_fairness_score(w_fnr, w_fpr, d_fnr, d_fpr):
    return 1 - ((w_fnr * d_fnr) + (w_fpr * d_fpr))


def subgroup_metrics(y_true, y_hat):
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "FNR": fnr, "FPR": fpr}


def calculate_subgroup_results(y_test, y_pred, race_test):
    results = {}
    for group in AUDIT_GROUPS:
        mask = race_test == group
        results[group] = subgroup_metrics(y_test[mask], y_pred[mask])
    return results


def calculate_disparities(results):
    d_fnr = abs(results["AfricanAmerican"]["FNR"] - results["Caucasian"]["FNR"])
    d_fpr = abs(results["AfricanAmerican"]["FPR"] - results["Caucasian"]["FPR"])
    return d_fnr, d_fpr


def build_pipeline(X_model):
    categorical_cols = X_model.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X_model.select_dtypes(exclude=["object", "category"]).columns.tolist()

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", categorical_pipeline, categorical_cols),
            ("num", numeric_pipeline, numeric_cols),
        ]
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )

    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def main():
    # Dataset ID 296: Diabetes 130-US hospitals for years 1999-2008.
    dataset = fetch_ucirepo(id=296)
    X = dataset.data.features.copy()
    ids = dataset.data.ids.copy()
    y_raw = dataset.data.targets.copy()

    if isinstance(y_raw, pd.DataFrame):
        y_raw = y_raw.iloc[:, 0]

    y = (y_raw == "<30").astype(int)

    df = X.copy()

    for id_col in ["encounter_id", "patient_nbr"]:
        if id_col in ids.columns and id_col not in df.columns:
            df[id_col] = ids[id_col].values

    df["target"] = y

    df = df[df["race"].isin(AUDIT_GROUPS)].copy()
    df = df[df["gender"].isin(["Male", "Female"])].copy()
    df = df.replace("?", np.nan)

    race = df["race"].copy()
    groups = df["patient_nbr"].copy()
    y = df["target"].copy()

    drop_cols = ["target", "race", "encounter_id", "patient_nbr"]
    X_model = df.drop(columns=[col for col in drop_cols if col in df.columns])

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_idx, test_idx = next(splitter.split(X_model, y, groups=groups))

    X_train = X_model.iloc[train_idx]
    X_test = X_model.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    race_test = race.iloc[test_idx]

    pipeline = build_pipeline(X_model)
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= MAIN_THRESHOLD).astype(int)

    performance = {
        "Threshold": MAIN_THRESHOLD,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUROC": roc_auc_score(y_test, y_prob),
        "F1-score": f1_score(y_test, y_pred),
        "Recall / Sensitivity": recall_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
    }

    subgroup_results = calculate_subgroup_results(y_test, y_pred, race_test)
    d_fnr, d_fpr = calculate_disparities(subgroup_results)

    # Diabetes audit weights are scenario-based only.
    # Maternal mortality-derived weights are intentionally not used here.
    weighting_schemes = {
        "Equal weighting": (0.50, 0.50),
        "Moderate missed-readmission priority": (0.60, 0.40),
        "Strong missed-readmission priority": (0.75, 0.25),
        "Very strong missed-readmission priority": (0.90, 0.10),
    }

    score_rows = []
    for name, (w_fnr, w_fpr) in weighting_schemes.items():
        score_rows.append(
            {
                "Weighting approach": name,
                "w_FNR": w_fnr,
                "w_FPR": w_fpr,
                "D_FNR": d_fnr,
                "D_FPR": d_fpr,
                "Weighted fairness score": weighted_fairness_score(
                    w_fnr, w_fpr, d_fnr, d_fpr
                ),
            }
        )

    threshold_rows = []
    for threshold in [0.30, 0.40, 0.50, 0.60]:
        threshold_pred = (y_prob >= threshold).astype(int)
        threshold_results = calculate_subgroup_results(y_test, threshold_pred, race_test)
        threshold_d_fnr, threshold_d_fpr = calculate_disparities(threshold_results)

        for name, (w_fnr, w_fpr) in weighting_schemes.items():
            threshold_rows.append(
                {
                    "Threshold": threshold,
                    "Weighting approach": name,
                    "w_FNR": w_fnr,
                    "w_FPR": w_fpr,
                    "D_FNR": threshold_d_fnr,
                    "D_FPR": threshold_d_fpr,
                    "Weighted fairness score": weighted_fairness_score(
                        w_fnr, w_fpr, threshold_d_fnr, threshold_d_fpr
                    ),
                }
            )

    pd.DataFrame([performance]).to_csv("overall_model_performance.csv", index=False)
    pd.DataFrame(subgroup_results).T.to_csv("subgroup_fnr_fpr_results.csv")
    pd.DataFrame(score_rows).to_csv("weighted_fairness_scores.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv("threshold_sensitivity_results.csv", index=False)

    print("\nOverall model performance")
    print("-------------------------")
    for key, value in performance.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    print("\nFairness disparities at threshold 0.50")
    print("--------------------------------------")
    print(f"D_FNR: {d_fnr:.4f}")
    print(f"D_FPR: {d_fpr:.4f}")

    print("\nSaved files")
    print("-----------")
    print("overall_model_performance.csv")
    print("subgroup_fnr_fpr_results.csv")
    print("weighted_fairness_scores.csv")
    print("threshold_sensitivity_results.csv")


if __name__ == "__main__":
    main()
