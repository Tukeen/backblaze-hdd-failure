"""
Krok 5: dwie metody ML w Spark MLlib i ich porównanie (sekcje 4.4-4.5).

  Model 1: regresja logistyczna (log1p + standaryzacja) - interpretowalny baseline.
           Wariant kontrolny na surowych cechach pokazuje efekt transformacji log1p.
  Model 2: las losowy (Random Forest) - nieliniowości i interakcje cech.

Procedura:
  1. Zbiór treningowy: wszystkie pozytywy + losowa próbka negatywów
     (NEG_POS_RATIO negatywów na 1 pozytyw). Walidacja i test NIE są
     próbkowane, więc metryki odzwierciedlają rzeczywistą proporcję klas.
  2. Mała siatka hiperparametrów, wybór wg PR-AUC na zbiorze walidacyjnym.
  3. Próg decyzyjny wybrany na walidacji (maksymalne F1).
  4. Ocena na teście: PR-AUC, ROC-AUC, precision/recall/F1, macierz pomyłek
     oraz metryki na poziomie dysku (czy dysk, który padł, dostał alarm
     w ostatnich HORIZON_DAYS dniach; ile zdrowych dysków dostało fałszywy alarm).

Dlaczego nie accuracy: pozytywy to ułamek procenta wierszy, więc model
"nic nigdy nie padnie" miałby accuracy > 99.9%.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (OneHotEncoder, SQLTransformer, StandardScaler,
                                StringIndexer, VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import config
from .features import numeric_feature_columns
from .spark_utils import get_spark, save_figure, save_json, save_table


# --------------------------------------------------------------------------
# Budowa pipeline'ów
# --------------------------------------------------------------------------
def log1p_columns() -> list[str]:
    """Cechy licznikowe (SMART) o skośnych rozkładach - kandydaci do log(1 + x)."""
    return [c for c in numeric_feature_columns() if c.startswith("smart_")]


def preprocessing_stages(scale: bool, log1p: bool):
    stages, inputs = [], numeric_feature_columns()
    if log1p:
        # log(1 + x) w ramach pipeline'u: ta sama transformacja na train/val/test
        # i zapisana razem z modelem. greatest(.., 0) chroni przed ujemnymi wartościami.
        cols = log1p_columns()
        exprs = ", ".join(f"log1p(greatest({c}, 0.0)) AS {c}_log1p" for c in cols)
        stages.append(SQLTransformer(statement=f"SELECT *, {exprs} FROM __THIS__"))
        inputs = [f"{c}_log1p" if c in cols else c for c in inputs]
    stages += [
        StringIndexer(inputCol="model", outputCol="model_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["model_idx"], outputCols=["model_ohe"]),
        VectorAssembler(inputCols=inputs + ["model_ohe"],
                        outputCol="features_raw" if scale else "features"),
    ]
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features",
                                     withMean=True, withStd=True))
    return stages


def make_pipeline(family: str, params: dict, log1p: bool = False) -> Pipeline:
    if family == "lr":
        clf = LogisticRegression(labelCol="label", featuresCol="features",
                                 maxIter=100, **params)
        return Pipeline(stages=preprocessing_stages(scale=True, log1p=log1p) + [clf])
    clf = RandomForestClassifier(labelCol="label", featuresCol="features",
                                 seed=config.SEED, subsamplingRate=0.8,
                                 featureSubsetStrategy="sqrt", maxMemoryInMB=512,
                                 **params)
    return Pipeline(stages=preprocessing_stages(scale=False, log1p=False) + [clf])


def model_specs() -> list[dict]:
    """Warianty do porównania: (nazwa, rodzina modelu, siatka, czy log1p)."""
    specs = [{"name": "logistic_regression", "family": "lr", "grid": config.LR_GRID,
              "log1p": config.LR_LOG1P,
              "title": "Regresja logistyczna" + (" (log1p)" if config.LR_LOG1P else "")}]
    if config.LR_LOG1P and config.LR_COMPARE_RAW:
        specs.append({"name": "logistic_regression_raw", "family": "lr", "grid": config.LR_GRID,
                      "log1p": False, "title": "Regresja logistyczna (surowe cechy)"})
    specs.append({"name": "random_forest", "family": "rf", "grid": config.RF_GRID,
                  "log1p": False, "title": "Random Forest"})
    return specs


# --------------------------------------------------------------------------
# Metryki (liczone w Sparku, skalowalne)
# --------------------------------------------------------------------------
def with_score(pred):
    return pred.withColumn("score", vector_to_array("probability")[1])


def pr_curve(scored) -> pd.DataFrame:
    """
    Krzywa precision-recall z histogramu wyników (PR_BINS przedziałów).
    Spark liczy tylko liczności w przedziałach, reszta to kumulacja w pandas.
    """
    nb = config.PR_BINS
    hist = (scored.withColumn("bin", F.least(F.floor(F.col("score") * nb), F.lit(nb - 1)))
                  .groupBy("bin")
                  .agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
                  .toPandas().sort_values("bin", ascending=False))
    hist["tp"] = hist["pos"].cumsum()
    hist["fp"] = (hist["n"] - hist["pos"]).cumsum()
    total_pos = hist["pos"].sum()
    hist["threshold"] = hist["bin"] / nb
    hist["precision"] = hist["tp"] / (hist["tp"] + hist["fp"])
    hist["recall"] = hist["tp"] / max(total_pos, 1)
    hist["f1"] = (2 * hist["precision"] * hist["recall"]
                  / (hist["precision"] + hist["recall"])).fillna(0)
    return hist[["threshold", "tp", "fp", "precision", "recall", "f1"]].reset_index(drop=True)


def best_threshold(curve: pd.DataFrame) -> float:
    return float(curve.loc[curve["f1"].idxmax(), "threshold"])


def evaluate(scored, threshold: float) -> dict:
    ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score")
    pr_auc = ev.setMetricName("areaUnderPR").evaluate(scored)
    roc_auc = ev.setMetricName("areaUnderROC").evaluate(scored)

    alarm = (F.col("score") >= threshold).cast("int")
    cm = (scored.withColumn("alarm", alarm)
                .agg(F.sum(F.col("alarm") * F.col("label")).alias("tp"),
                     F.sum(F.col("alarm") * (1 - F.col("label"))).alias("fp"),
                     F.sum((1 - F.col("alarm")) * F.col("label")).alias("fn"),
                     F.sum((1 - F.col("alarm")) * (1 - F.col("label"))).alias("tn"))
                .first().asDict())
    tp, fp, fn, tn = (int(cm[k] or 0) for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # Poziom dysku: czy dysk dostał choć jeden alarm (dla padniętych: w oknie HORIZON).
    drives = (scored.withColumn("alarm", alarm)
                    .groupBy("serial_number")
                    .agg(F.max("label").alias("failed"),
                         F.max(F.when(F.col("label") == 1, F.col("alarm"))).alias("alarm_before_fail"),
                         F.max("alarm").alias("any_alarm"))
                    .agg(F.sum("failed").alias("failed_drives"),
                         F.sum(F.when(F.col("failed") == 1, F.col("alarm_before_fail"))).alias("caught"),
                         F.sum(1 - F.col("failed")).alias("healthy_drives"),
                         F.sum(F.when(F.col("failed") == 0, F.col("any_alarm"))).alias("false_alarm_drives"))
                    .first().asDict())
    failed_drives = int(drives["failed_drives"] or 0)
    healthy = int(drives["healthy_drives"] or 0)
    return {
        "pr_auc": round(pr_auc, 4), "roc_auc": round(roc_auc, 4),
        "threshold": threshold,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "drive_recall": round((drives["caught"] or 0) / failed_drives, 4) if failed_drives else None,
        "drive_false_alarm_rate": round((drives["false_alarm_drives"] or 0) / healthy, 4) if healthy else None,
        "failed_drives": failed_drives, "healthy_drives": healthy,
    }


# --------------------------------------------------------------------------
# Interpretacja
# --------------------------------------------------------------------------
def feature_names(transformed_df) -> list[str]:
    # StandardScaler gubi nazwy cech w metadanych - bierzemy je z wejścia scalera
    col = "features_raw" if "features_raw" in transformed_df.columns else "features"
    attrs = transformed_df.schema[col].metadata["ml_attr"]["attrs"]
    flat = sorted((a for group in attrs.values() for a in group), key=lambda a: a["idx"])
    return [a["name"] for a in flat]


def importance_table(family: str, fitted, transformed_df) -> pd.DataFrame:
    names = feature_names(transformed_df)
    clf = fitted.stages[-1]
    if family == "lr":
        values = clf.coefficients.toArray()   # cechy wystandaryzowane -> porównywalne
        col = "coefficient"
    else:
        values = clf.featureImportances.toArray()
        col = "importance"
    pdf = pd.DataFrame({"feature": names, col: values})
    return pdf.reindex(pdf[col].abs().sort_values(ascending=False).index).reset_index(drop=True)


def plot_importance(pdf: pd.DataFrame, kind: str, title: str) -> None:
    col = pdf.columns[1]
    top = pdf.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    # dla regresji: czerwony = zwiększa ryzyko awarii, niebieski = zmniejsza
    colors = (["#d1495b" if v > 0 else "#3b6ea8" for v in top[col]]
              if col == "coefficient" else "#3b6ea8")
    ax.barh(top["feature"], top[col], color=colors)
    ax.set_title(title)
    ax.set_xlabel(col)
    save_figure(fig, f"importance_{kind}.png")
    plt.close(fig)


# --------------------------------------------------------------------------
def main() -> None:
    config.ensure_dirs()
    spark = get_spark("hdd-train")
    feats = spark.read.parquet(str(config.FEATURES_DIR))

    train_full = feats.filter(F.col("split") == "train")
    pos = train_full.filter("label = 1").count()
    neg = train_full.filter("label = 0").count()
    frac = min(1.0, config.NEG_POS_RATIO * pos / max(neg, 1))
    train = (train_full.filter("label = 1")
             .unionByName(train_full.filter("label = 0").sample(fraction=frac, seed=config.SEED))
             .cache())
    val = feats.filter(F.col("split") == "val").cache()
    test = feats.filter(F.col("split") == "test").cache()
    print(f"[train] train: {pos} pozytywów, {neg} negatywów -> próbka negatywów {frac:.4f}; "
          f"train po próbkowaniu: {train.count()} wierszy")

    results, curves = {}, {}
    for spec in model_specs():
        kind = spec["name"]
        best = None
        for params in spec["grid"]:
            t0 = time.time()
            fitted = make_pipeline(spec["family"], params, spec["log1p"]).fit(train)
            val_scored = with_score(fitted.transform(val))
            pr_auc = BinaryClassificationEvaluator(
                labelCol="label", rawPredictionCol="score",
                metricName="areaUnderPR").evaluate(val_scored)
            print(f"  {kind} {params}: val PR-AUC={pr_auc:.4f} ({time.time() - t0:.0f}s)")
            if best is None or pr_auc > best[0]:
                best = (pr_auc, params, fitted, val_scored)

        _, params, fitted, val_scored = best
        threshold = best_threshold(pr_curve(val_scored))
        test_pred = fitted.transform(test)
        test_scored = with_score(test_pred).cache()
        metrics = evaluate(test_scored, threshold)
        metrics["best_params"] = params
        results[kind] = metrics
        curves[kind] = pr_curve(test_scored)
        print(f"[train] {kind} TEST: " + ", ".join(f"{k}={v}" for k, v in metrics.items()))

        imp = importance_table(spec["family"], fitted, test_pred)
        save_table(imp, f"importance_{kind}.csv")
        plot_importance(imp, kind, (f"Współczynniki - {spec['title']} (cechy standaryzowane)"
                                    if spec["family"] == "lr"
                                    else "Ważność cech - Random Forest"))
        fitted.write().overwrite().save(str(config.MODELS_DIR / kind))
        test_scored.unpersist()

    # --- porównanie modeli ----------------------------------------------------
    save_json(results, "metrics.json")
    cmp = pd.DataFrame(results).T.drop(columns=["best_params"]).reset_index(names="model")
    save_table(cmp, "model_comparison.csv")
    print("\n" + cmp.to_string(index=False))

    prevalence = test.agg(F.avg("label")).first()[0]
    fig, ax = plt.subplots(figsize=(7, 5))
    for kind, curve in curves.items():
        ax.plot(curve["recall"], curve["precision"],
                label=f"{kind} (PR-AUC={results[kind]['pr_auc']:.3f})")
    ax.axhline(prevalence, ls="--", c="grey", label=f"losowy klasyfikator ({prevalence:.4%})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(f"Krzywa precision-recall (test), horyzont {config.HORIZON_DAYS} dni")
    ax.legend()
    save_figure(fig, "06_pr_curve.png")
    plt.close(fig)
    spark.stop()


if __name__ == "__main__":
    main()