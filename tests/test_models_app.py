"""Checks on model building, decision rules and the web API.

The API tests need the outputs of  python -m src.run_all --skip-clean  and are skipped otherwise.
"""
import json

import numpy as np
import pytest

from src import config as C
from src.experiments import bayes_threshold, expected_cost
from src.models import build, candidates, training_data


def test_bayes_threshold():
    assert bayes_threshold(1) == pytest.approx(0.5)
    assert bayes_threshold(3) == pytest.approx(0.25)
    assert bayes_threshold(9) == pytest.approx(0.1)


def test_expected_cost_counts_misses_at_ratio():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])      # one hit, one miss, one false alarm, one clear
    assert expected_cost(y, p, 0.5, ratio=3) == pytest.approx((1 + 3) / 4)


def test_training_data_has_no_test_rows():
    train, X = training_data()
    assert set(train["split"]) == {"train"}
    assert len(X) == 1389 and list(X.columns) == C.FEATURES


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_every_candidate_fits_and_predicts(task):
    train, X = training_data()
    y = train[C.TARGET] if task == "regression" else train["at_risk"]
    sample = X.sample(300, random_state=0)
    for name in candidates(task):
        pipe = build(task, name).fit(sample, y.loc[sample.index])
        assert np.isfinite(pipe.predict(X.head(5))).all(), name


def test_feature_subset_pipeline_uses_only_those_columns():
    train, X = training_data()
    pipe = build("regression", "Ridge", features=C.FEATURE_GROUPS["admissions"]).fit(X, train[C.TARGET])
    assert set(pipe.named_steps["prep"].feature_names_in_) == set(C.FEATURES)
    used = {c for name, _, cols in pipe.named_steps["prep"].transformers_ if name != "remainder"
            for c in cols}
    assert used == set(C.FEATURE_GROUPS["admissions"])


# ------------------------------------------------------------------ web API
needs_models = pytest.mark.skipif(not (C.ROOT / "models" / "regressor.joblib").exists()
                                  or not (C.RESULTS / "predictions.csv").exists(),
                                  reason="run python -m src.run_all --skip-clean first")


@pytest.fixture(scope="module")
def client():
    from app.server import create_app
    return create_app().test_client()


@needs_models
def test_final_config_threshold_matches_cost_ratio():
    cfg = json.loads((C.RESULTS / "final_config.json").read_text())
    assert cfg["threshold"] == pytest.approx(1 / (1 + cfg["cost_ratio"]))


@needs_models
def test_api_meta_and_colleges(client):
    meta = client.get("/api/meta").get_json()
    assert len(meta["features"]) == len(C.FEATURES)
    colleges = client.get("/api/colleges").get_json()
    assert len(colleges) == 1805
    main = [c for c in colleges if c["source"] != "outside cohort"]
    assert all(0 <= c["p_at_risk"] <= 1 for c in main)
    assert {c["source"] for c in main} == {"cross-validated", "test set"}


@needs_models
def test_api_college_profile(client):
    unitid = client.get("/api/colleges").get_json()[0]["id"]
    d = client.get(f"/api/college/{unitid}").get_json()
    assert d["college"]["id"] == unitid
    assert len(d["drivers"]) == len(C.FEATURES) and len(d["similar"]) == 6
    assert client.get("/api/college/1").status_code == 404


@needs_models
def test_api_predict_handles_missing_and_bad_input(client):
    r = client.post("/api/predict", json={"features": {}}).get_json()   # every input missing
    assert 0 < r["pred_retention"] < 1.2 and 0 <= r["p_at_risk"] <= 1
    r2 = client.post("/api/predict", json={"features": {"SAT_AVG": "abc", "REGION": 99}})
    assert r2.status_code == 200
    assert client.post("/api/predict", json={"nope": 1}).status_code == 400


@needs_models
def test_higher_sat_predicts_higher_retention(client):
    meta = client.get("/api/meta").get_json()
    base = {f["name"]: f["median"] for f in meta["features"]}
    low = client.post("/api/predict", json={"features": {**base, "SAT_AVG": 950}}).get_json()
    high = client.post("/api/predict", json={"features": {**base, "SAT_AVG": 1400}}).get_json()
    assert high["pred_retention"] > low["pred_retention"]
