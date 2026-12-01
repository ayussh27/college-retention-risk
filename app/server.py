"""Retention Risk web app.

Run from the project root (after python -m src.run_all):
    python -m app.server            # then open http://127.0.0.1:5000

The page talks to a small JSON API:
    GET  /api/meta               feature descriptions, ranges, defaults, cohort summary
    GET  /api/colleges           every college with its honest prediction (light rows)
    GET  /api/college/<unitid>   one college: features, prediction, drivers, similar colleges
    POST /api/predict            {"features": {...}} -> predicted retention, risk, drivers
    GET  /api/results            model comparison, experiments E1-E5, test-set results
"""
import json
import math
import os
import sys

os.environ.setdefault("PYTHONWARNINGS", "ignore")
import warnings  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from flask import Flask, abort, jsonify, render_template, request  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from app.meta import FEATURE_META, LOCALE_LABELS, REGION_LABELS  # noqa: E402
from src import config as C  # noqa: E402
from src.features import load_cohort, make_preprocessor  # noqa: E402

warnings.filterwarnings("ignore")
R = C.RESULTS


def clean(obj):
    """Make numpy/pandas values JSON-safe (NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def records(df: pd.DataFrame) -> list:
    return clean(df.to_dict(orient="records"))


class Store:
    """Everything the API serves, loaded once at start-up."""

    def __init__(self):
        missing = [p for p in (R / "predictions.csv", C.ROOT / "models" / "regressor.joblib")
                   if not p.exists()]
        if missing:
            sys.exit("Missing model outputs. Run  python -m src.run_all --skip-clean  first.\n"
                     + "\n".join(f"  {p}" for p in missing))
        self.config = json.loads((R / "final_config.json").read_text())
        self.reg = joblib.load(C.ROOT / "models" / "regressor.joblib")
        self.clf = joblib.load(C.ROOT / "models" / "classifier.joblib")

        df = load_cohort(include_extreme=True)
        preds = pd.read_csv(R / "predictions.csv")
        self.df = df.merge(preds, on="UNITID", how="left").set_index("UNITID", drop=False)
        train = df[df["split"] == "train"]
        self.train = train

        # Baseline used for "what moves this prediction": a typical training college.
        self.baseline = {}
        for f in C.FEATURES:
            if f in C.CATEGORICAL or f == "HBCU":
                self.baseline[f] = float(train[f].mode().iloc[0])
            else:
                self.baseline[f] = float(train[f].median())

        # Similar colleges: nearest neighbours in the scaled feature space (no demographics).
        self.nn_features = [f for f in C.FEATURES if f not in C.SENSITIVE]
        main = self.df[self.df["split"] != "excluded_extreme"]
        self.nn_prep = make_preprocessor(self.nn_features, scale=True).fit(train[self.nn_features])
        self.nn_ids = main.index.to_numpy()
        self.nn = NearestNeighbors(n_neighbors=7).fit(self.nn_prep.transform(main[self.nn_features]))

        self.version = int(max(p.stat().st_mtime for p in (C.ROOT / "app" / "static").iterdir()))
        self.results = self._results()
        self.meta = self._meta()

    # ------------------------------------------------------------- model helpers
    def frame(self, features: dict) -> pd.DataFrame:
        row = {}
        for f in C.FEATURES:
            v = features.get(f)
            try:
                row[f] = float(v) if v is not None and v != "" else np.nan
            except (TypeError, ValueError):
                row[f] = np.nan
        return pd.DataFrame([row], columns=C.FEATURES)

    def explain(self, x: pd.DataFrame) -> dict:
        """Prediction plus how much each feature moves it compared with a typical college."""
        rows = [x]
        for f in C.FEATURES:
            alt = x.copy()
            alt[f] = self.baseline[f]
            rows.append(alt)
        batch = pd.concat(rows, ignore_index=True)
        pred = self.reg.predict(batch)
        prob = self.clf.predict_proba(batch)[:, 1]
        drivers = []
        for j, f in enumerate(C.FEATURES, start=1):
            drivers.append({"feature": f, "label": FEATURE_META[f]["label"],
                            "group": FEATURE_META[f]["group"],
                            "value": x[f].iloc[0], "baseline": self.baseline[f],
                            "effect": pred[0] - pred[j], "risk_effect": prob[0] - prob[j]})
        drivers.sort(key=lambda d: abs(d["effect"]), reverse=True)
        return {"pred_retention": float(pred[0]), "p_at_risk": float(prob[0]),
                "flag": bool(prob[0] > self.config["threshold"]), "drivers": drivers}

    def similar(self, unitid: int) -> list:
        row = self.df.loc[[unitid], self.nn_features]
        _, idx = self.nn.kneighbors(self.nn_prep.transform(row))
        ids = [i for i in self.nn_ids[idx[0]] if i != unitid][:6]
        return self.light(self.df.loc[ids])

    def light(self, df: pd.DataFrame) -> list:
        out = df[["UNITID", "INSTNM", "CITY", "STABBR", "CONTROL", "UGDS", C.TARGET, "at_risk",
                  "split", "pred_retention", "p_at_risk", "source"]].rename(
            columns={C.TARGET: "retention", "INSTNM": "name", "CITY": "city", "STABBR": "state",
                     "CONTROL": "control", "UGDS": "undergrads", "UNITID": "id"})
        return records(out)

    # ------------------------------------------------------------- static bundles
    def _meta(self) -> dict:
        main = self.df[self.df["split"] != "excluded_extreme"]
        feats = []
        for f in C.FEATURES:
            m = dict(FEATURE_META[f])
            s = self.train[f].dropna()
            m.update(name=f, median=self.baseline[f],
                     p01=float(s.quantile(0.01)), p99=float(s.quantile(0.99)),
                     missing_share=float(self.train[f].isna().mean()))
            feats.append(m)
        hist, edges = np.histogram(main[C.TARGET], bins=40, range=(0.2, 1.0))
        return clean({
            "features": feats,
            "groups": {g: cols for g, cols in C.FEATURE_GROUPS.items()},
            "control_labels": C.CONTROL_LABELS, "region_labels": REGION_LABELS,
            "locale_labels": LOCALE_LABELS,
            "config": self.config,
            "summary": {"n_colleges": len(main), "n_train": int((main.split == "train").sum()),
                        "n_test": int((main.split == "test").sum()),
                        "mean_retention": main[C.TARGET].mean(),
                        "median_retention": main[C.TARGET].median(),
                        "hist": {"counts": hist.tolist(), "edges": edges.tolist()}},
            "states": sorted(main["STABBR"].dropna().unique().tolist()),
        })

    def _results(self) -> dict:
        def csv(name):
            p = R / name
            return records(pd.read_csv(p)) if p.exists() else []
        out = {k: csv(f"{k}.csv") for k in (
            "baselines", "model_comparison", "e1_ablation", "e2_sensitive", "e2_groups", "e3_costs",
            "e3_reliability", "e4_robustness", "e5_errors", "e5_importance", "test_final")}
        pd_path = R / "partial_dependence.json"
        out["partial_dependence"] = json.loads(pd_path.read_text()) if pd_path.exists() else {}
        best = json.loads((R / "best_params.json").read_text())
        out["chosen"] = {t: best[t]["chosen"] for t in ("regression", "classification")}
        # Cross-validated scores for the decision lab (training colleges only).
        tr = self.df[self.df["source"] == "cross-validated"]
        out["decision_lab"] = {"p": tr["p_at_risk"].round(4).tolist(), "y": tr["at_risk"].astype(int).tolist()}
        return clean(out)


def create_app(store: Store | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    st = store or Store()

    @app.get("/")
    def index():
        return render_template("index.html", v=st.version)

    @app.get("/api/meta")
    def meta():
        return jsonify(st.meta)

    @app.get("/api/colleges")
    def colleges():
        return jsonify(st.light(st.df))

    @app.get("/api/college/<int:unitid>")
    def college(unitid):
        if unitid not in st.df.index:
            abort(404, description="No college with that ID in the cohort.")
        row = st.df.loc[unitid]
        x = st.df.loc[[unitid], C.FEATURES].reset_index(drop=True)
        live = st.explain(x)
        info = st.light(st.df.loc[[unitid]])[0]
        info.update(region=REGION_LABELS.get(int(row["REGION"]), "") if pd.notna(row["REGION"]) else "",
                    locale=LOCALE_LABELS.get(int(row["LOCALE_TYPE"]), "") if pd.notna(row["LOCALE_TYPE"]) else "",
                    hbcu=bool(row["HBCU"] == 1))
        return jsonify(clean({"college": info, "features": {f: row[f] for f in C.FEATURES},
                              "drivers": live["drivers"], "model_now": {
                                  "pred_retention": live["pred_retention"], "p_at_risk": live["p_at_risk"]},
                              "similar": st.similar(unitid)}))

    @app.post("/api/predict")
    def predict():
        body = request.get_json(silent=True) or {}
        feats = body.get("features")
        if not isinstance(feats, dict):
            abort(400, description='Send JSON like {"features": {"SAT_AVG": 1200, ...}}.')
        return jsonify(clean(st.explain(st.frame(feats))))

    @app.get("/api/results")
    def results():
        return jsonify(st.results)

    @app.errorhandler(400)
    @app.errorhandler(404)
    def err(e):
        return jsonify({"error": e.description}), e.code

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Retention Risk is running at http://127.0.0.1:{port}")
    create_app().run(host="127.0.0.1", port=port, debug=False)
