"""
Krok 3: przygotowanie zbioru do uczenia maszynowego.

1. Wybór modeli dysków: TOP_N najliczniejszych modeli HDD z co najmniej
   MIN_FAILURES awariami. Wartości SMART są specyficzne dla producenta,
   więc mieszanie wszystkich ~100 modeli tylko by zaszumiło dane.
2. Etykieta: will_fail = 1, jeśli dysk ulegnie awarii w ciągu HORIZON_DAYS
   dni od daty obserwacji (w Backblaze failure=1 jest tylko w ostatnim dniu).
3. Cenzurowanie: ostatnie HORIZON_DAYS dni okresu bez awarii usuwamy, bo nie
   wiemy, czy dysk nie padnie zaraz po końcu danych (etykieta niepewna).
4. Cechy: surowe liczniki SMART, ich przyrost w oknie LAG_DAYS (funkcja okna
   per dysk), wiek dysku, temperatura, pojemność, model (kategoria).
5. Podział train/val/test po hashu numeru seryjnego: wszystkie dni danego
   dysku trafiają do jednego zbioru (brak wycieku danych między zbiorami).
6. Osobno zapisywane są ostatnie odczyty każdego dysku (bez cenzurowania)
   do oceny ryzyka i eksportu do MongoDB (krok `mongo`).
"""
from pyspark.sql import Window, functions as F

from . import config
from .spark_utils import get_spark, save_json, save_table


def raw(i: int) -> str:
    return f"smart_{i}_raw"


def numeric_feature_columns() -> list[str]:
    """Nazwy cech numerycznych używanych przez modele (bez 'model')."""
    cols = [raw(i) for i in config.COUNTER_IDS]
    cols += [f"{raw(i)}_delta{config.LAG_DAYS}" for i in config.COUNTER_IDS]
    cols += ["age_years", "temperature_c", "capacity_tb", "smart_12_raw",
             "smart_192_raw", "smart_193_raw", "smart_241_raw"]
    return cols


def select_models(df):
    """TOP_N modeli HDD wg liczby dysków, z minimalną liczbą awarii."""
    stats = (df.filter(~F.upper("model").contains("SSD"))
               .groupBy("model")
               .agg(F.countDistinct("serial_number").alias("drives"),
                    F.count("*").alias("drive_days"),
                    F.sum("failure").alias("failures"))
               .filter(F.col("failures") >= config.MIN_FAILURES)
               .orderBy(F.desc("drives"))
               .limit(config.TOP_N_MODELS)
               .toPandas())
    if stats.empty:
        raise SystemExit("Żaden model nie spełnia kryterium MIN_FAILURES - zmniejsz próg w config.py")
    return stats


def main() -> None:
    spark = get_spark("hdd-features")
    df = spark.read.parquet(str(config.PARQUET_DIR))

    models = select_models(df)
    print("[features] wybrane modele:\n" + models.to_string(index=False))
    save_table(models, "selected_models.csv")

    df = df.filter(F.col("model").isin(list(models["model"])))

    # --- data awarii per dysk -------------------------------------------------
    fail_dates = (df.filter(F.col("failure") == 1)
                    .groupBy("serial_number")
                    .agg(F.min("date").alias("fail_date")))
    df = (df.join(fail_dates, "serial_number", "left")
            # sporadycznie dysk "wraca" po awarii w danych - odcinamy takie dni
            .filter(F.col("fail_date").isNull() | (F.col("date") <= F.col("fail_date"))))

    # --- cechy z funkcją okna (przed cenzurowaniem, na pełnej historii) --------
    w = Window.partitionBy("serial_number").orderBy("date")
    for i in config.COUNTER_IDS:
        c = raw(i)
        df = df.withColumn(c, F.coalesce(F.col(c), F.lit(0.0)))
        df = df.withColumn(
            f"{c}_delta{config.LAG_DAYS}",
            F.greatest(F.col(c) - F.coalesce(F.lag(c, config.LAG_DAYS).over(w),
                                             F.first(c).over(w)), F.lit(0.0)))

    # temperatura: braki uzupełniamy średnią dla modelu (mała tabela -> broadcast join)
    temp_avg = df.groupBy("model").agg(F.avg(raw(194)).alias("_temp_avg"))
    df = (df.join(F.broadcast(temp_avg), "model", "left")
            .withColumn("temperature_c", F.coalesce(F.col(raw(194)), F.col("_temp_avg")))
            .withColumn("age_years", F.coalesce(F.col(raw(9)), F.lit(0.0)) / (24 * 365.25))
            .withColumn("capacity_tb", F.col("capacity_bytes") / 1e12))
    for c in ("smart_12_raw", "smart_192_raw", "smart_193_raw", "smart_241_raw"):
        df = df.withColumn(c, F.coalesce(F.col(c), F.lit(0.0)))

    # --- etykieta ---------------------------------------------------------------
    max_date = df.agg(F.max("date")).first()[0]
    cutoff = F.date_sub(F.lit(max_date), config.HORIZON_DAYS)
    labeled = (df.withColumn("days_to_failure", F.datediff("fail_date", "date"))
                 .withColumn("label", (F.col("days_to_failure").isNotNull()
                                       & (F.col("days_to_failure") < config.HORIZON_DAYS)).cast("int")))

    # --- podział po dysku ------------------------------------------------------
    bucket = F.pmod(F.xxhash64("serial_number"), F.lit(100))
    split = (F.when(bucket < config.TRAIN_BUCKETS[1], "train")
              .when(bucket < config.VAL_BUCKETS[1], "val")
              .otherwise("test"))
    keep = ["date", "serial_number", "model", "fail_date", "days_to_failure",
            "label", "split"] + numeric_feature_columns()

    # (a) zbiór do ML: cenzurowanie ostatnich HORIZON_DAYS dni bez awarii
    (labeled.filter((F.col("label") == 1) | (F.col("date") <= cutoff))
            .withColumn("split", split)
            .select(*keep)
            .write.mode("overwrite").partitionBy("split")
            .parquet(str(config.FEATURES_DIR)))

    # (b) zbiór do oceny ryzyka (krok mongo): ostatnie MONGO_HISTORY_DAYS odczytów
    #     każdego dysku, BEZ cenzurowania - to "bieżący stan floty" na koniec danych
    #     (dla dysku, który padł: jego ostatnie dni przed awarią). Osobny przebieg,
    #     żeby zapis (a) - a więc i wyniki modeli - pozostał bit w bit taki jak wcześniej.
    w_last = Window.partitionBy("serial_number").orderBy(F.desc("date"))
    (labeled.withColumn("split", split)
            .select(*keep)
            .withColumn("_rn", F.row_number().over(w_last))
            .filter(F.col("_rn") <= config.MONGO_HISTORY_DAYS).drop("_rn")
            .write.mode("overwrite").parquet(str(config.SCORING_DIR)))

    feats = spark.read.parquet(str(config.FEATURES_DIR))
    split_stats = (feats.groupBy("split")
                        .agg(F.count("*").alias("rows"),
                             F.countDistinct("serial_number").alias("drives"),
                             F.sum("label").alias("positive_rows"),
                             F.countDistinct(F.when(F.col("label") == 1, F.col("serial_number")))
                              .alias("failed_drives"))
                        .orderBy("split").toPandas())
    split_stats["positive_share_pct"] = (100 * split_stats["positive_rows"] / split_stats["rows"]).round(4)
    print("[features] podział:\n" + split_stats.to_string(index=False))
    save_table(split_stats, "split_stats.csv")
    save_json({"horizon_days": config.HORIZON_DAYS, "censor_cutoff": cutoff_str(max_date),
               "data_max_date": str(max_date), "features": numeric_feature_columns() + ["model"]},
              "features_info.json")
    spark.stop()


def cutoff_str(max_date) -> str:
    import datetime as dt
    return str(max_date - dt.timedelta(days=config.HORIZON_DAYS))


if __name__ == "__main__":
    main()
