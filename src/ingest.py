"""
Krok 2: wczytanie dziennych CSV do Sparka, ujednolicenie schematu, zapis do Parquet.

Problem: Backblaze co jakiś czas dodaje nowe kolumny SMART, więc pliki z różnych
dni mogą mieć różne nagłówki. Spark przy wczytywaniu wielu CSV naraz bierze
nagłówek z jednego pliku i mapuje kolumny POZYCYJNIE - przy różnych nagłówkach
dane by się "rozjechały". Dlatego:
  1. grupujemy pliki po identycznym nagłówku (czytamy tylko pierwszą linię),
  2. każdą grupę wczytujemy osobno i wybieramy stały zestaw kolumn
     (brakujące uzupełniamy NULL-em),
  3. łączymy grupy przez unionByName.

Wynik: jeden zbiór Parquet partycjonowany po miesiącu. Parquet jest kolumnowy
i skompresowany, więc kolejne kroki czytają tylko potrzebne kolumny.
"""
import time
from collections import defaultdict
from functools import reduce

from pyspark.sql import DataFrame, functions as F

from . import config
from .spark_utils import dir_size_bytes, get_spark, save_json


def target_columns() -> list[tuple[str, str]]:
    """Lista (nazwa kolumny, typ docelowy) zachowywana po ingest."""
    cols = [("date", "DATE"), ("serial_number", "STRING"), ("model", "STRING"),
            ("capacity_bytes", "BIGINT"), ("failure", "INT")]
    cols += [(f"smart_{i}_raw", "DOUBLE") for i in config.SMART_RAW_IDS]
    cols += [(f"smart_{i}_normalized", "DOUBLE") for i in config.SMART_NORM_IDS]
    return cols


def group_files_by_header(files) -> dict[str, list[str]]:
    groups = defaultdict(list)
    for f in files:
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            header = fh.readline().strip()
        groups[header].append(str(f))
    return groups


def read_group(spark, header: str, files: list[str]) -> DataFrame:
    present = set(header.split(","))
    # Wszystko jako string (bez inferSchema = jeden przebieg po danych),
    # rzutowanie robimy sami. try_cast zwraca NULL zamiast błędu przy
    # wartościach nieparsowalnych (Spark 4 ma domyślnie włączony tryb ANSI).
    df = spark.read.option("header", True).csv(files)
    exprs = []
    for name, typ in target_columns():
        if name in present:
            exprs.append(F.expr(f"try_cast(`{name}` AS {typ})").alias(name))
        else:
            exprs.append(F.lit(None).cast(typ).alias(name))
    return df.select(*exprs)


def main() -> None:
    config.ensure_dirs()
    files = sorted(config.RAW_DIR.glob("*/*.csv"))
    if not files:
        raise SystemExit(f"Brak plików CSV w {config.RAW_DIR}. Uruchom najpierw krok 'download'.")

    spark = get_spark("hdd-ingest")
    t0 = time.time()

    groups = group_files_by_header(files)
    print(f"[ingest] {len(files)} plików CSV, {len(groups)} różnych wariantów nagłówka")

    df = reduce(lambda a, b: a.unionByName(b),
                (read_group(spark, h, fs) for h, fs in groups.items()))
    df = (df.filter(F.col("date").isNotNull() & F.col("serial_number").isNotNull())
            .withColumn("year_month", F.date_format("date", "yyyy-MM")))

    (df.write.mode("overwrite")
       .partitionBy("year_month")
       .parquet(str(config.PARQUET_DIR)))

    # Statystyki do raportu (sekcja 4.1 / 4.2)
    pq = spark.read.parquet(str(config.PARQUET_DIR))
    summary = pq.agg(
        F.count("*").alias("rows"),
        F.countDistinct("serial_number").alias("drives"),
        F.countDistinct("model").alias("models"),
        F.sum("failure").alias("failures"),
        F.min("date").alias("date_min"),
        F.max("date").alias("date_max"),
    ).first().asDict()

    csv_bytes = sum(f.stat().st_size for f in files)
    pq_bytes = dir_size_bytes(config.PARQUET_DIR)
    summary.update({
        "csv_files": len(files),
        "header_variants": len(groups),
        "csv_size_gb": round(csv_bytes / 1e9, 3),
        "parquet_size_gb": round(pq_bytes / 1e9, 3),
        "compression_ratio": round(csv_bytes / max(pq_bytes, 1), 1),
        "ingest_seconds": round(time.time() - t0, 1),
    })
    for k, v in summary.items():
        print(f"  {k:>18}: {v}")
    save_json(summary, "ingest_summary.json")
    spark.stop()


if __name__ == "__main__":
    main()
