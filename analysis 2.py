"""All the data work: loading, prediction, and analysing uploaded files."""
import os

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
LABELS = ["class", "fraud", "isfraud", "is_fraud", "label"]

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")


def predict(data):
    """Fraud probability from our Random Forest."""
    X = data[FEATURES].astype(float)
    X[["Time", "Amount"]] = scaler.transform(X[["Time", "Amount"]])
    return model.predict_proba(X)[:, 1]


def load_transactions():
    """Full test set if creditcard.csv is in the folder, otherwise 200 demo rows."""
    if os.path.exists("creditcard.csv"):
        df = pd.read_csv("creditcard.csv")
        # Same split and seed as the notebook, so these rows were not used in training
        _, data = train_test_split(df, test_size=0.2, stratify=df["Class"], random_state=42)
        data = data.reset_index(drop=True)
    else:
        data = pd.read_csv("demo_transactions.csv")
    data["Probability"] = predict(data)
    return data


def read_file(file):
    """Read a CSV or Excel file."""
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file)
    return pd.read_csv(file, sep=None, engine="python") if file.size < 5_000_000 else pd.read_csv(file)


def match_format(data):
    """Return the data with our column names if it has Time, V1-V28 and Amount, else None."""
    names = {str(c).strip().lower(): c for c in data.columns}
    if not all(f.lower() in names for f in FEATURES):
        return None
    out = data[[names[f.lower()] for f in FEATURES]].copy()
    out.columns = FEATURES
    out = out.apply(pd.to_numeric, errors="coerce")
    if "class" in names:
        out["Class"] = data[names["class"]]
    return out.dropna(subset=FEATURES)


def find_label(data):
    """Find a 0/1 fraud column, if the file has one."""
    for c in data.columns:
        if str(c).strip().lower() in LABELS and data[c].isin([0, 1]).all():
            return c
    return None


def to_numbers(data):
    """Turn each useful column into numbers. IDs and names are skipped."""
    out = pd.DataFrame(index=data.index)
    label = find_label(data)
    for c in data.columns:
        s, name = data[c], str(c)
        if c == label or s.nunique() < 2:
            continue
        if pd.api.types.is_bool_dtype(s):
            out[name] = s.astype(int)
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[name + " (hour)"] = s.dt.hour
        elif pd.api.types.is_numeric_dtype(s):
            is_id = name.lower().endswith("id") or (pd.api.types.is_integer_dtype(s) and s.is_unique)
            if not is_id:
                out[name] = s
        else:
            text = s.astype(str).str.replace(r"(?i)rs\.?|pkr|usd|[$€£,\s]", "", regex=True)
            number = pd.to_numeric(text, errors="coerce")
            if number.notna().mean() > 0.8:                      # "Rs 1,500" -> 1500
                if not name.lower().endswith("id"):
                    out[name] = number
                continue
            date = pd.to_datetime(s, errors="coerce", format="mixed")
            if date.notna().mean() > 0.8:                        # date -> hour of the day
                out[name + " (hour)"] = date.dt.hour
            elif s.nunique() <= max(20, len(s) * 0.05):          # city, type -> how common it is
                out[name] = s.map(s.value_counts(normalize=True))
    out = out.fillna(out.median())
    return out.loc[:, out.nunique() > 1]


def find_unusual(numbers, share):
    """Isolation Forest: flag the most unusual rows and say which column stands out."""
    forest = IsolationForest(n_estimators=200, random_state=42).fit(numbers)
    score = pd.Series(-forest.score_samples(numbers), index=numbers.index)
    count = max(1, round(len(numbers) * share))
    flagged = score.rank(method="first", ascending=False) <= count
    distance = (numbers - numbers.median()).abs() / numbers.std()
    return score, flagged, distance.idxmax(axis=1)
