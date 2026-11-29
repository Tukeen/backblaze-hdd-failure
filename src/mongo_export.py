"""
Krok 6: warstwa wyników w MongoDB.

Spark ocenia ryzyko awarii ostatnich odczytów każdego dysku zapisanym lasem
losowym, a wynik trafia do MongoDB jako dokumenty: jeden dokument = jeden dysk.
Dokument łączy profil dysku (model, wiek, ostatnie wartości SMART), bieżące
ryzyko, historię ryzyka z ostatnich dni (osadzona tablica) i informację,
czy dysk faktycznie uległ awarii. To naturalny model dokumentowy: wszystko,
czego operator potrzebuje o jednym dysku, czyta się jednym odczytem.

Kolekcje:
  drives  profile dysków (_id = numer seryjny)
  runs    metadane przebiegu: parametry, metryki modeli z kroku train

Po załadowaniu krok zakłada indeksy i wykonuje zapytania demonstracyjne
(find + sort po indeksie, agregacje $group, $bucket, operacje na tablicach),
zapisując wyniki do reports/tables/mongo_*.csv i mongo_queries.json.

Uwaga metodologiczna: ocenione są wszystkie dyski, także ze zbioru
treningowego. To "raport operacyjny", nie ewaluacja - zapytanie o skuteczność
alarmów (Q3) jest liczone tylko na zbiorze testowym.

MONGO_URI wskazuje serwer. Brak połączenia = ostrzeżenie i pominięcie kroku,
żeby pipeline działał też tam, gdzie MongoDB nie jest dostępne.
"""
import datetime as dt
import json
import time

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import config
from .spark_utils import get_spark, save_json, save_table

SMART_IDS = [5, 187, 188, 197, 198, 199, 12, 192, 193, 241]
DELTA_IDS = config.COUNTER_IDS


# --------------------------------------------------------------------------
# Połączenie
# --------------------------------------------------------------------------
def connect():
    """Zwraca bazę lub None, jeśli serwer jest niedostępny."""
    if config.MONGO_URI == "mongomock://":        # tylko testy bez serwera
        import mongomock
        return mongomock.MongoClient()[config.MONGO_DB]
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError
    client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
    except PyMongoError as e:
        print(f"[mongo] UWAGA: brak połączenia z {config.MONGO_URI} ({type(e).__name__}). "
              "Krok pominięty. Uruchom MongoDB (np. docker compose up -d mongo) i powtórz: "
              "python run_pipeline.py --steps mongo")
        return None
    return client[config.MONGO_DB]


# --------------------------------------------------------------------------
# Spark: ocena ryzyka i budowa profili
# --------------------------------------------------------------------------
def load_threshold() -> float:
    metrics = json.loads((config.TABLES_DIR / "metrics.json").read_text())
    return float(metrics[config.MONGO_SCORER]["threshold"])


def build_profiles(spark, threshold: float):
    model = PipelineModel.load(str(config.MODELS_DIR / config.MONGO_SCORER))
    scored = (model.transform(spark.read.parquet(str(config.SCORING_DIR)))
                   .withColumn("score", vector_to_array("probability")[1]))

    latest_cols = ["date", "score", "model", "split", "fail_date", "capacity_tb",
                   "age_years", "temperature_c"] + \
                  [f"smart_{i}_raw" for i in SMART_IDS] + \
                  [f"smart_{i}_raw_delta{config.LAG_DAYS}" for i in DELTA_IDS]
    return (scored.groupBy("serial_number")
                  .agg(F.max_by(F.struct(*latest_cols), F.col("date")).alias("last"),
                       F.sort_array(F.collect_list(F.struct("date", "score"))).alias("history"),
                       F.sum((F.col("score") >= threshold).cast("int")).alias("alarm_days")))


def to_datetime(d):
    return None if d is None else dt.datetime(d.year, d.month, d.day)


def to_document(row, threshold: float) -> dict:
    last = row["last"]
    score = float(last["score"])
    return {
        "_id": row["serial_number"],
        "model": last["model"],
        "capacity_tb": round(float(last["capacity_tb"]), 1),
        "split": last["split"],
        "as_of": to_datetime(last["date"]),
        "age_years": round(float(last["age_years"]), 2),
        "temperature_c": None if last["temperature_c"] is None else round(float(last["temperature_c"]), 1),
        "smart": {str(i): float(last[f"smart_{i}_raw"]) for i in SMART_IDS},
        f"smart_delta{config.LAG_DAYS}": {str(i): float(last[f"smart_{i}_raw_delta{config.LAG_DAYS}"])
                                          for i in DELTA_IDS},
        "risk": {"score": round(score, 4), "alarm": score >= threshold,
                 "max_score": round(max(float(h["score"]) for h in row["history"]), 4),
                 "alarm_days": int(row["alarm_days"]), "threshold": threshold,
                 "scorer": config.MONGO_SCORER},
        "history": [{"date": to_datetime(h["date"]), "score": round(float(h["score"]), 4)}
                    for h in row["history"]],
        "failure": {"failed": last["fail_date"] is not None,
                    "date": to_datetime(last["fail_date"])},
    }


# --------------------------------------------------------------------------
# MongoDB: zapis, indeksy, zapytania
# --------------------------------------------------------------------------
def load(db, profiles, threshold: float) -> int:
    db.drives.drop()                       # idempotentnie: każdy przebieg od zera
    batch, n = [], 0
    for row in profiles.toLocalIterator():
        batch.append(to_document(row, threshold))
        if len(batch) >= config.MONGO_BATCH:
            db.drives.insert_many(batch, ordered=False)
            n += len(batch)
            batch = []
    if batch:
        db.drives.insert_many(batch, ordered=False)
        n += len(batch)

    metrics = json.loads((config.TABLES_DIR / "metrics.json").read_text())
    db.runs.insert_one({"created_at": dt.datetime.now(dt.timezone.utc), "quarters": config.QUARTERS,
                        "horizon_days": config.HORIZON_DAYS, "scorer": config.MONGO_SCORER,
                        "threshold": threshold, "drives_loaded": n, "metrics": metrics})
    return n


def create_indexes(db) -> list[str]:
    return [
        db.drives.create_index([("risk.score", -1)], name="risk_score_desc"),
        db.drives.create_index([("model", 1), ("risk.alarm", 1)], name="model_alarm"),
        db.drives.create_index([("split", 1), ("failure.failed", 1)], name="split_failed"),
    ]


def run_queries(db) -> dict:
    out = {}

    # Q1: 10 zdrowych dysków o najwyższym ryzyku - kandydaci do wymiany.
    #     find + sort po indeksie risk_score_desc.
    q1_filter = {"failure.failed": False}
    q1 = list(db.drives.find(q1_filter, {"model": 1, "age_years": 1, "risk.score": 1,
                                          "risk.alarm_days": 1, "smart.5": 1, "smart.197": 1})
                       .sort("risk.score", -1).limit(10))
    out["q1_top_risk_healthy"] = q1
    try:
        plan = db.drives.find(q1_filter).sort("risk.score", -1).limit(10).explain()
        stages = json.dumps(plan.get("queryPlanner", {}).get("winningPlan", {}), default=str)
        out["q1_uses_index"] = "risk_score_desc" in stages
    except Exception:                      # mongomock nie obsługuje explain()
        out["q1_uses_index"] = None

    # Q2: profil każdego modelu: liczba dysków, alarmy, średnie ryzyko, awarie.
    out["q2_by_model"] = list(db.drives.aggregate([
        {"$group": {"_id": "$model",
                    "drives": {"$sum": 1},
                    "alarms": {"$sum": {"$cond": ["$risk.alarm", 1, 0]}},
                    "avg_risk": {"$avg": "$risk.score"},
                    "failed": {"$sum": {"$cond": ["$failure.failed", 1, 0]}}}},
        {"$sort": {"alarms": -1}},
    ]))

    # Q3: skuteczność alarmu na poziomie dysku, tylko zbiór testowy.
    out["q3_test_alarm_vs_failure"] = list(db.drives.aggregate([
        {"$match": {"split": "test"}},
        {"$group": {"_id": {"failed": "$failure.failed", "alarm_in_history": {"$gt": ["$risk.alarm_days", 0]}},
                    "drives": {"$sum": 1}}},
        {"$sort": {"_id.failed": -1, "_id.alarm_in_history": -1}},
    ]))

    # Q4: dyski, których ryzyko wzrosło najbardziej w oknie historii
    #     (operacje na osadzonej tablicy: pierwszy vs ostatni element).
    out["q4_rising_risk"] = list(db.drives.aggregate([
        {"$match": {"failure.failed": False}},
        {"$project": {"model": 1,
                      "first": {"$arrayElemAt": ["$history.score", 0]},
                      "last": {"$arrayElemAt": ["$history.score", -1]}}},
        {"$project": {"model": 1, "first": 1, "last": 1, "rise": {"$subtract": ["$last", "$first"]}}},
        {"$match": {"rise": {"$gt": 0.2}}},
        {"$sort": {"rise": -1}},
        {"$limit": 10},
    ]))

    # Q5: rozkład bieżącego ryzyka w przedziałach ($bucket).
    out["q5_risk_buckets"] = list(db.drives.aggregate([
        {"$bucket": {"groupBy": "$risk.score", "boundaries": [0, 0.05, 0.25, 0.5, 0.75, 1.0001],
                     "default": "inne", "output": {"drives": {"$sum": 1},
                                                   "failed": {"$sum": {"$cond": ["$failure.failed", 1, 0]}}}}},
    ]))
    return out


def save_results(res: dict) -> None:
    def flat(docs):
        rows = []
        for d in docs:
            r = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    r.update({f"{k}.{kk}": vv for kk, vv in v.items()})
                else:
                    r[k] = v
            rows.append(r)
        return pd.DataFrame(rows)

    for key in ("q1_top_risk_healthy", "q2_by_model", "q3_test_alarm_vs_failure",
                "q4_rising_risk", "q5_risk_buckets"):
        pdf = flat(res[key])
        save_table(pdf, f"mongo_{key}.csv")
        print(f"\n[mongo] {key}:\n" + (pdf.to_string(index=False) if not pdf.empty else "  (brak wyników)"))
    save_json({"q1_uses_index": res["q1_uses_index"]}, "mongo_queries.json")


def main() -> None:
    config.ensure_dirs()
    db = connect()
    if db is None:
        return
    t0 = time.time()
    threshold = load_threshold()
    spark = get_spark("hdd-mongo")
    n = load(db, build_profiles(spark, threshold), threshold)
    spark.stop()
    t_load = time.time() - t0

    indexes = create_indexes(db)
    res = run_queries(db)
    stats = {"drives_loaded": n, "load_seconds": round(t_load, 1), "indexes": indexes,
             "threshold": threshold, "history_days": config.MONGO_HISTORY_DAYS}
    try:                                   # rozmiar kolekcji ($collStats, MongoDB 6.2+)
        s = next(db.drives.aggregate([{"$collStats": {"storageStats": {}}}]))["storageStats"]
        stats.update({"data_mb": round(s.get("size", 0) / 1e6, 1),
                      "storage_mb": round(s.get("storageSize", 0) / 1e6, 1),
                      "index_mb": round(s.get("totalIndexSize", 0) / 1e6, 1),
                      "avg_doc_bytes": s.get("avgObjSize")})
    except Exception:                      # mongomock nie obsługuje $collStats
        pass
    print(f"[mongo] załadowano {n} dokumentów do {config.MONGO_DB}.drives w {t_load:.0f}s; indeksy: {indexes}")
    save_json(stats, "mongo_summary.json")
    save_results(res)


if __name__ == "__main__":
    main()
