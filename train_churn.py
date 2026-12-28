from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(csv_path: str | None = None) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)

    # Synthetic fallback dataset matching the expected schema
    rng = np.random.default_rng(42)
    n = 1000
    tenure = rng.integers(1, 72, size=n)
    monthly_charge = np.round(rng.uniform(20.0, 120.0, size=n), 2)
    plan = rng.choice(["basic", "standard", "pro"], size=n, p=[0.4, 0.4, 0.2])
    region = rng.choice(["north", "south", "east", "west"], size=n)

    # Higher churn probability for short tenure and higher charges
    logit = -1.2 - 0.03 * tenure + 0.015 * monthly_charge + (plan == "basic") * 0.4
    prob = 1 / (1 + np.exp(-logit))
    churned = (rng.uniform(0, 1, size=n) < prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charge": monthly_charge,
            "plan": plan,
            "region": region,
            "churned": churned,
        }
    )


def main(csv_path: str | None = None, model_out: str = "churn_model.joblib") -> None:
    df = load_data(csv_path)

    num_cols = ["tenure_months", "monthly_charge"]
    cat_cols = ["plan", "region"]
    target_col = "churned"

    # Ensure target is binary 0/1 if it comes in as booleans or strings
    if df[target_col].dtype == bool:
        df[target_col] = df[target_col].astype(int)
    elif df[target_col].dtype == object:
        df[target_col] = df[target_col].str.lower().map({"yes": 1, "true": 1, "1": 1, "no": 0, "false": 0, "0": 0})

    df = df.dropna(subset=[target_col])

    X = df[num_cols + cat_cols]
    y = df[target_col]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Imputers inside pipelines prevent NaNs from crashing training or inference
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    pre = ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline([("pre", pre), ("model", model)])

    params = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [6, 12, None],
    }

    grid = GridSearchCV(
        pipe,
        params,
        scoring="f1",
        cv=5,
        n_jobs=-1,
    )

    grid.fit(X_tr, y_tr)

    print("Best params:", grid.best_params_)
    print("Best CV F1:", round(grid.best_score_, 4))

    y_pred = grid.predict(X_te)
    y_proba = grid.predict_proba(X_te)[:, 1]

    print("\nTest set classification report:")
    print(classification_report(y_te, y_pred))
    print("Test ROC-AUC:", round(roc_auc_score(y_te, y_proba), 4))

    # grid.best_estimator_ is already refit on the full X_tr with the best params
    joblib.dump(grid.best_estimator_, model_out)
    print(f"\nSaved fitted pipeline to {model_out}")


if __name__ == "__main__":
    # Replace None with "path/to/your_churn_data.csv" to use real data
    main(csv_path=None)