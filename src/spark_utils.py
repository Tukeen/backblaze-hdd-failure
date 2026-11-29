"""Wspólne narzędzia: sesja Spark, zapis tabel i wykresów."""
import json
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from . import config


def get_spark(app_name: str = "hdd-failure") -> SparkSession:
    """
    Lokalna sesja Spark wykorzystująca wszystkie rdzenie.

    Pamięć drivera ustawia zmienna SPARK_DRIVER_MEMORY (domyślnie 8g).
    W trybie local driver jest jednocześnie executorem, więc to jest
    cała pamięć dostępna dla Sparka. Rozsądnie: 60-70% RAM komputera.
    """
    # Na Windowsie domyślne "python3" zwykle nie istnieje - używamy bieżącego interpretera (np. z venv)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    memory = os.environ.get("SPARK_DRIVER_MEMORY", "8g")
    spark = (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def save_json(obj: dict, name: str) -> Path:
    config.ensure_dirs()
    path = config.TABLES_DIR / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    print(f"  zapisano {path.relative_to(config.PROJECT_DIR) if path.is_relative_to(config.PROJECT_DIR) else path}")
    return path


def save_table(pdf, name: str) -> Path:
    """Zapisuje mały pandas.DataFrame (wynik agregacji) do CSV."""
    config.ensure_dirs()
    path = config.TABLES_DIR / name
    pdf.to_csv(path, index=False)
    print(f"  zapisano {path.name}")
    return path


def save_figure(fig, name: str) -> Path:
    config.ensure_dirs()
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  zapisano {path.name}")
    return path


def dir_size_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())