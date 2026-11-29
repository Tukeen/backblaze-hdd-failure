"""
Krok 4: analiza opisowa i wizualizacje (sekcja 4.3 raportu).

Zasada przy dużych danych: wszystkie agregacje liczy Spark, a do pandas
trafiają tylko małe wyniki (dziesiątki-setki wierszy) potrzebne do wykresów.

Wyniki:
  tables/afr_by_model.csv          AFR (roczny wskaźnik awarii) per model
  tables/feature_stats_by_label.csv statystyki opisowe cech wg etykiety
  figures/01_daily_fleet.png       liczba dysków i awarii w czasie
  figures/02_afr_by_model.png      AFR dla najliczniejszych modeli
  figures/03_smart_nonzero.png     udział dni z niezerowym licznikiem SMART
  figures/04_afr_by_age.png        AFR wg wieku dysku ("krzywa wannowa")
  figures/05_days_to_failure.png   jak rośnie SMART 5/197 przed awarią
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from . import config
from .features import numeric_feature_columns
from .spark_utils import get_spark, save_figure, save_table

AFR = lambda failures, drive_days: 100.0 * failures / (drive_days / 365.0)  # noqa: E731


def fleet_over_time(df):
    pdf = (df.groupBy("date")
             .agg(F.count("*").alias("drives"), F.sum("failure").alias("failures"))
             .orderBy("date").toPandas())
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(pdf["date"], pdf["drives"], color="#3b6ea8")
    ax1.set_ylabel("aktywne dyski")
    ax2 = ax1.twinx()
    ax2.bar(pdf["date"], pdf["failures"], color="#d1495b", alpha=0.5)
    ax2.set_ylabel("awarie dziennie")
    ax1.set_title("Flota dysków i dzienne awarie")
    save_figure(fig, "01_daily_fleet.png")
    plt.close(fig)


def afr_by_model(df):
    pdf = (df.groupBy("model")
             .agg(F.countDistinct("serial_number").alias("drives"),
                  F.count("*").alias("drive_days"),
                  F.sum("failure").alias("failures"),
                  F.round(F.avg("capacity_bytes") / 1e12, 1).alias("capacity_tb"))
             .filter(F.col("drive_days") > 10_000)   # to samo kryterium co raporty Backblaze
             .toPandas())
    pdf["afr_pct"] = AFR(pdf["failures"], pdf["drive_days"]).round(2)
    pdf = pdf.sort_values("drives", ascending=False)
    save_table(pdf, "afr_by_model.csv")

    top = pdf.head(15).sort_values("afr_pct")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["model"], top["afr_pct"], color="#3b6ea8")
    ax.set_xlabel("AFR [%]")
    ax.set_title("Roczny wskaźnik awarii (AFR) - 15 najliczniejszych modeli")
    save_figure(fig, "02_afr_by_model.png")
    plt.close(fig)

    total = pdf[["drive_days", "failures"]].sum()
    print(f"[eda] AFR całej floty (modele >10k drive-days): "
          f"{AFR(total['failures'], total['drive_days']):.2f}%")


def feature_stats(feats):
    cols = numeric_feature_columns()
    rows = []
    for label in (0, 1):
        part = feats.filter(F.col("label") == label)
        aggs = []
        for c in cols:
            aggs += [F.avg(c).alias(f"{c}|mean"), F.stddev(c).alias(f"{c}|std"),
                     F.expr(f"percentile_approx({c}, 0.5)").alias(f"{c}|median"),
                     F.max(c).alias(f"{c}|max")]
        r = part.agg(*aggs).first().asDict()
        for c in cols:
            rows.append({"feature": c, "label": label,
                         **{s: r[f"{c}|{s}"] for s in ("mean", "std", "median", "max")}})
    import pandas as pd
    pdf = pd.DataFrame(rows)
    save_table(pdf, "feature_stats_by_label.csv")


def smart_nonzero(feats):
    """Jaki % dni ma niezerowy licznik błędów - dyski zdrowe vs przed awarią."""
    exprs = [F.avg((F.col(f"smart_{i}_raw") > 0).cast("double")).alias(f"SMART {i}")
             for i in config.COUNTER_IDS]
    pdf = feats.groupBy("label").agg(*exprs).orderBy("label").toPandas().set_index("label")
    pdf = (100 * pdf).T
    pdf.columns = ["zdrowy (label=0)", f"awaria w ≤{config.HORIZON_DAYS} dni (label=1)"]
    save_table(pdf.reset_index(names="attribute"), "smart_nonzero_share.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    pdf.plot.bar(ax=ax, color=["#3b6ea8", "#d1495b"], rot=0)
    ax.set_ylabel("% dni z wartością > 0")
    ax.set_title("Liczniki błędów SMART: dyski zdrowe vs przed awarią")
    save_figure(fig, "03_smart_nonzero.png")
    plt.close(fig)


def afr_by_age(feats):
    pdf = (feats.withColumn("age_bucket", F.floor("age_years").cast("int"))
                .groupBy("age_bucket")
                .agg(F.count("*").alias("drive_days"),
                     F.sum((F.col("days_to_failure") == 0).cast("int")).alias("failures"))
                .filter(F.col("drive_days") > 1000)
                .orderBy("age_bucket").toPandas())
    pdf["afr_pct"] = AFR(pdf["failures"], pdf["drive_days"]).round(2)
    save_table(pdf, "afr_by_age.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(pdf["age_bucket"].astype(str), pdf["afr_pct"], color="#3b6ea8")
    ax.set_xlabel("wiek dysku [lata, z SMART 9 - godziny pracy]")
    ax.set_ylabel("AFR [%]")
    ax.set_title("AFR wg wieku dysku (wybrane modele)")
    save_figure(fig, "04_afr_by_age.png")
    plt.close(fig)


def smart_before_failure(feats):
    """Średnia wartość liczników w kolejnych dniach przed awarią."""
    pdf = (feats.filter(F.col("days_to_failure").between(0, 60))
                .groupBy("days_to_failure")
                .agg(*[F.avg(f"smart_{i}_raw").alias(f"SMART {i}") for i in (5, 187, 197)])
                .orderBy("days_to_failure").toPandas())
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in pdf.columns[1:]:
        ax.plot(pdf["days_to_failure"], pdf[c], label=c)
    ax.invert_xaxis()
    ax.set_yscale("symlog")
    ax.axvline(config.HORIZON_DAYS, ls="--", c="grey")
    ax.set_xlabel("dni do awarii")
    ax.set_ylabel("średnia wartość raw (skala symlog)")
    ax.set_title("Narastanie błędów SMART przed awarią")
    ax.legend()
    save_figure(fig, "05_days_to_failure.png")
    plt.close(fig)


def main() -> None:
    config.ensure_dirs()
    spark = get_spark("hdd-eda")
    df = spark.read.parquet(str(config.PARQUET_DIR)).select(
        "date", "serial_number", "model", "capacity_bytes", "failure")
    df.cache()
    fleet_over_time(df)
    afr_by_model(df)
    df.unpersist()

    feats = spark.read.parquet(str(config.FEATURES_DIR))
    feats.cache()
    feature_stats(feats)
    smart_nonzero(feats)
    afr_by_age(feats)
    smart_before_failure(feats)
    spark.stop()


if __name__ == "__main__":
    main()
