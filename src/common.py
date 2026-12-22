"""Shared data loading and feature building for the flight delay models."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED = "data/clean/flights_completed.parquet"


def load_completed():
    df = pd.read_parquet(PROCESSED)
    # One completed flight has no arrival time / delay label; drop it.
    df = df.dropna(subset=["ARR_DEL15"]).reset_index(drop=True)
    df["DAY_OF_YEAR"] = pd.to_datetime(
        dict(year=df["YEAR"], month=df["MONTH"], day=df["DAY_OF_MONTH"])
    ).dt.dayofyear.astype("int16")
    df["IS_WEEKEND"] = (df["DAY_OF_WEEK"] >= 6).astype("int8")
    return df


def add_cyclic(df):
    df = df.copy()
    df["HOUR_SIN"] = np.sin(2 * np.pi * df["DEP_HOUR"] / 24).astype("float32")
    df["HOUR_COS"] = np.cos(2 * np.pi * df["DEP_HOUR"] / 24).astype("float32")
    return df


def split(df, test_size=0.2, seed=42):
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed,
        stratify=df["ARR_DEL15"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def make_tree_matrix(train, test):
    """Integer-coded categoricals + numeric features for tree models.

    Categories come from the training set only. Unseen values become -1.
    """
    cats = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
    num = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "DAY_OF_YEAR",
           "IS_WEEKEND", "DEP_HOUR", "DISTANCE"]

    def build(df, maps=None):
        x = df[num].astype("float32").copy()
        if maps is None:
            maps = {}
            for c in cats:
                values = sorted(df[c].astype(str).unique())
                maps[c] = {"values": values, "codes": {v: i for i, v in enumerate(values)}}
        for c in cats:
            x[c] = df[c].astype(str).map(maps[c]["codes"]).fillna(-1).astype("int32")
            x[c] = x[c].where(x[c] >= 0, np.nan)
        return x, maps

    X_tr, maps = build(train)
    X_te, _ = build(test, maps)
    cat_cols = cats
    return X_tr, X_te, cat_cols, maps


def make_onehot_matrices(train, test):
    """Sparse one-hot design matrix for the linear model."""
    from scipy import sparse
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
    num = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "DAY_OF_YEAR",
           "IS_WEEKEND", "DEP_HOUR", "HOUR_SIN", "HOUR_COS", "DISTANCE"]
    tr = add_cyclic(train)
    te = add_cyclic(test)

    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.002,
                        sparse_output=True)
    C_tr = ohe.fit_transform(tr[cats].astype(str))
    C_te = ohe.transform(te[cats].astype(str))
    sc = StandardScaler()
    N_tr = sc.fit_transform(tr[num].astype("float32"))
    N_te = sc.transform(te[num].astype("float32"))
    X_tr = sparse.hstack([C_tr, sparse.csr_matrix(N_tr)]).tocsr()
    X_te = sparse.hstack([C_te, sparse.csr_matrix(N_te)]).tocsr()
    names = list(ohe.get_feature_names_out(cats)) + num
    return X_tr, X_te, names


def make_numeric_matrix(train, test):
    """Dense numeric matrix (codes for categoricals); used for SMOTE experiments."""
    cats = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
    num = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "DAY_OF_YEAR",
           "IS_WEEKEND", "DEP_HOUR", "DISTANCE"]
    maps = {}
    for c in cats:
        values = sorted(train[c].astype(str).unique())
        maps[c] = {v: i for i, v in enumerate(values)}

    def build(df):
        x = df[num].astype("float32").copy()
        for c in cats:
            x[c] = df[c].astype(str).map(maps[c]).fillna(-1).astype("float32")
        return x

    X_tr = build(train)
    X_te = build(test)
    cat_idx = [X_tr.columns.get_loc(c) for c in cats]
    return X_tr, X_te, cat_idx
