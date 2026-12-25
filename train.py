"""Predict freight rates.  Usage: python train.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
STATIC = ["log_distance", "inv_distance", "distance", "weight", "weight_missing",
          "reefer", "flatbed", *COORDS]
TIME = ["market_index", "market_day", "quarter_pos", "trend"]
OUTLIER_LIMIT = 0.25  # bad rows are far above this, normal rows far below


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def features(df):
    x = pd.DataFrame(index=df.index)
    x["log_distance"] = np.log(df["distance"])
    x["inv_distance"] = 1 / df["distance"]
    x["distance"] = df["distance"] / 1000
    weight = df["weight"].abs()  # minus sign looks like an entry mistake
    x["weight"] = weight.fillna(31400) / 10000
    x["weight_missing"] = weight.isna().astype(float)
    x["reefer"] = (df["equipment"] == "Reefer").astype(float)
    x["flatbed"] = (df["equipment"] == "Flatbed").astype(float)
    for c in COORDS:  # lat/lon so new cities still work
        x[c] = df[c] / 10
    daily = df.groupby("date")["market_index"].transform("median")
    x["market_index"] = df["market_index"].fillna(daily)
    x["market_day"] = daily
    quarter_start = df["date"].dt.to_period("Q").dt.start_time
    x["quarter_pos"] = (df["date"] - quarter_start).dt.days / 91
    x["trend"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    return x


def log_rpm(df):
    return np.log(df["posted_rate"] / df["distance"])


def is_clean(x, y):
    # Huber is not pulled around by bad prices
    robust = make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))
    robust.fit(x, y)
    return np.abs(y - robust.predict(x)) < OUTLIER_LIMIT


def fit(train):
    x, y = features(train), log_rpm(train)
    keep = is_clean(x, y)
    x, y = x[keep], y[keep]
    linear = Ridge(alpha=1.0).fit(x[STATIC + TIME], y)
    trees = HistGradientBoostingRegressor(
        learning_rate=0.03, max_iter=400, max_leaf_nodes=15,
        min_samples_leaf=100, random_state=0, early_stopping=False)
    trees.fit(x[STATIC], y - linear.predict(x[STATIC + TIME]))
    return linear, trees


def predict(model, df):
    linear, trees = model
    x = features(df)
    rpm = np.exp(linear.predict(x[STATIC + TIME]) + trees.predict(x[STATIC]))
    return rpm * df["distance"].to_numpy()


def metrics(actual, pred):
    ape = np.abs(pred - actual) / actual
    return {"MAE": np.abs(pred - actual).mean(), "MAPE": 100 * ape.mean(),
            "MedAPE": 100 * np.median(ape)}


def validate(data):
    # always train on earlier months and test on the next two
    month = data["date"].dt.month
    rows = []
    for end in (4, 6, 8):
        train, test = data[month <= end], data[month.between(end + 1, end + 2)]
        actual = test["posted_rate"].to_numpy()
        # baseline: median rate per mile by equipment
        base = train.assign(r=train.posted_rate / train.distance)
        base = test.equipment.map(base.groupby("equipment").r.median())
        for name, pred in (("baseline", (base * test.distance).to_numpy()),
                           ("model", predict(fit(train), test))):
            rows.append({"train": f"months 1-{end}",
                         "test": f"months {end + 1}-{end + 2}",
                         "model": name, **metrics(actual, pred)})
    # cities never seen in training (the final set has 8 new ones)
    cities = np.array(sorted(set(data.pickup)))
    held = np.random.default_rng(0).choice(cities, 8, replace=False)
    touches = data.pickup.isin(held) | data.delivery.isin(held)
    train, test = data[(month <= 8) & ~touches], data[(month > 8) & touches]
    rows.append({"train": "months 1-8, 8 cities removed",
                 "test": "months 9-10, those cities", "model": "model",
                 **metrics(test.posted_rate.to_numpy(), predict(fit(train), test))})
    return pd.DataFrame(rows).round(2)


def december_inputs(dec, train, final):
    # chart file has no lat/lon or market_index, so add them
    full = dec.copy()
    for side in ("pickup", "delivery"):
        cols = [side, f"{side}_lat", f"{side}_lon"]
        lookup = train[cols].drop_duplicates(side)
        full = full.merge(lookup, on=side, how="left")
    market = final.groupby("date")["market_index"].median()
    full["market_index"] = full["date"].map(market)
    return full


def main():
    train, final = load("train_test.csv"), load("validation.csv")

    results = validate(train)
    print(results.to_string(index=False))
    results.to_csv("validation_results.csv", index=False)

    model = fit(train)
    out = pd.read_csv(DATA / "validation_predictions_template.csv")
    preds = pd.Series(predict(model, final), index=final["load_id"])
    out["predicted_rate"] = out["load_id"].map(preds).round(2)
    out.to_csv("validation_predictions.csv", index=False)

    dec = load("december_chart_inputs.csv")
    dec["predicted_rate"] = predict(model, december_inputs(dec, train, final)).round(2)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False,
               date_format="%Y-%m-%d")


if __name__ == "__main__":
    main()
