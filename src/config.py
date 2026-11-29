"""
Centralna konfiguracja projektu.

Wszystkie parametry eksperymentu są w jednym miejscu, żeby wyniki były
powtarzalne. Ścieżki można nadpisać zmienną środowiskową DATA_DIR
(używane np. w teście na danych syntetycznych).
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Ścieżki
# --------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_DIR / "data"))

RAW_DIR = DATA_DIR / "raw"              # rozpakowane CSV (jeden plik = jeden dzień)
ZIP_DIR = DATA_DIR / "zip"              # pobrane archiwa kwartalne
PARQUET_DIR = DATA_DIR / "parquet"      # dane po ingest (pełny zbiór, Parquet)
FEATURES_DIR = DATA_DIR / "features"    # zbiór do ML (etykieta + cechy + split)

REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", PROJECT_DIR / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_DIR / "models"))

# --------------------------------------------------------------------------
# Dane źródłowe
# --------------------------------------------------------------------------
BASE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/"
# Dwa najnowsze kwartały (stan na 11.2026). Jeden kwartał to kilka GB CSV.
QUARTERS = ["Q1_2026", "Q2_2026"]

# Atrybuty SMART, które zachowujemy po ingest (wartości "raw").
SMART_RAW_IDS = [1, 3, 4, 5, 7, 9, 10, 12, 183, 184, 187, 188, 189, 190,
                 192, 193, 194, 197, 198, 199, 240, 241, 242]
# Wartości znormalizowane (0-253, skala producenta) dla wybranych atrybutów.
SMART_NORM_IDS = [1, 3, 5, 7, 9, 187, 194, 197, 198]

BASE_COLUMNS = ["date", "serial_number", "model", "capacity_bytes", "failure"]

# --------------------------------------------------------------------------
# Przygotowanie zbioru do ML
# --------------------------------------------------------------------------
TOP_N_MODELS = 5          # ile najliczniejszych modeli HDD bierzemy do ML
MIN_FAILURES = 20         # model musi mieć co najmniej tyle awarii w okresie
HORIZON_DAYS = 30         # etykieta: "dysk ulegnie awarii w ciągu N dni"
LAG_DAYS = 7              # okno do cech przyrostowych (delta SMART)

# Liczniki błędów, które Backblaze wskazuje jako najlepsze predyktory awarii,
# plus kilka dodatkowych. Dla nich liczymy też przyrost w oknie LAG_DAYS.
COUNTER_IDS = [5, 187, 188, 197, 198, 199]

# Podział train/val/test po numerze seryjnym dysku (brak wycieku danych).
# Kubełki 0-99 z hasha numeru seryjnego.
TRAIN_BUCKETS = (0, 70)   # [0, 70)
VAL_BUCKETS = (70, 85)    # [70, 85)
TEST_BUCKETS = (85, 100)  # [85, 100)

# --------------------------------------------------------------------------
# Trenowanie
# --------------------------------------------------------------------------
SEED = 42
NEG_POS_RATIO = 50        # undersampling negatywów w zbiorze treningowym
PR_BINS = 1000            # rozdzielczość krzywej precision-recall

LR_GRID = [{"regParam": r, "elasticNetParam": 0.0} for r in (0.0, 0.01, 0.1)]
RF_GRID = [{"numTrees": n, "maxDepth": d} for n in (100,) for d in (6, 10)]


def ensure_dirs() -> None:
    """Tworzy katalogi wyjściowe, jeśli nie istnieją."""
    for d in (RAW_DIR, ZIP_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
