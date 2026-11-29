# Predykcja awarii dysków twardych – Backblaze Drive Stats

Projekt zaliczeniowy z przedmiotu **Systemy Big Data i NoSQL** (AGH).

Cel: przewidzieć, czy dysk twardy ulegnie awarii w ciągu **30 dni**, na podstawie
dziennych odczytów SMART z centrów danych Backblaze. Przetwarzanie odbywa się
w **Apache Spark (PySpark)**, a modelowanie w **Spark MLlib**: regresja logistyczna
porównana z lasem losowym.

- Dane: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), licencja MIT
- Zakres: domyślnie Q1 i Q2 2026, czyli ok. 180 dziennych plików CSV z ok. 300 tys. dysków (kilkanaście GB)

## Struktura

```
├── run_pipeline.py        # uruchamia wszystkie kroki (lub wybrane)
├── src/
│   ├── config.py          # wszystkie parametry eksperymentu w jednym miejscu
│   ├── spark_utils.py     # sesja Spark, zapis tabel i wykresów
│   ├── download.py        # 1. pobranie i rozpakowanie ZIP-ów kwartalnych
│   ├── ingest.py          # 2. CSV → Parquet, ujednolicenie schematu
│   ├── features.py        # 3. etykieta, cechy, podział train/val/test
│   ├── eda.py             # 4. statystyki opisowe i wykresy
│   └── train.py           # 5. regresja logistyczna + Random Forest, metryki
├── tests/
│   └── make_sample_data.py  # mały syntetyczny zbiór do szybkiego testu
├── reports/               # wyniki: tables/*.csv|json, figures/*.png
├── Dockerfile, docker-compose.yml, requirements.txt
```

## Uruchomienie

### Opcja A: Docker (zalecana, działa tak samo na Windows/macOS/Linux)

```bash
docker compose build
docker compose run --rm --service-ports pipeline                  # cały pipeline
docker compose run --rm pipeline python run_pipeline.py --steps eda train
```

W Docker Desktop przydziel kontenerowi więcej pamięci niż `SPARK_DRIVER_MEMORY` (domyślnie 8g),
np. 10–12 GB. Mniejszą wartość ustawisz tak: `SPARK_DRIVER_MEMORY=6g docker compose run ...`.

### Opcja B: lokalnie

Wymagania: Python 3.10+ i Java 17 lub 21 (`java -version`).

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1      # przy błędzie "running scripts is disabled":
                                # Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python run_pipeline.py
```

Uwagi dla Windowsa:
- **Nie trzymaj danych w folderze OneDrive.** Dane zajmują kilkadziesiąt GB, które OneDrive próbowałby synchronizować, a blokady plików potrafią psuć zapisy Sparka. Ustaw katalog danych poza nim, np. `$env:DATA_DIR = "C:\bbdata"`, albo przenieś cały projekt do `C:\dev\`.
- Spark na Windowsie zapisuje pliki przez bibliotekę Hadoop, która potrzebuje `winutils.exe` i `hadoop.dll`
  (np. z repozytorium `cdarlint/winutils`, katalog `hadoop-3.x/bin`). Skopiuj je do `C:\hadoop\bin`,
  ustaw `HADOOP_HOME=C:\hadoop` i dodaj `C:\hadoop\bin` do `PATH`. Bez tego krok `ingest` kończy się
  błędem `HADOOP_HOME is unset` / `UnsatisfiedLinkError`. Prostsza alternatywa: opcja A (Docker) albo WSL2.

### Szybki test (ok. 3 minuty, bez pobierania danych)

```bash
export DATA_DIR=./data_sample REPORTS_DIR=./reports_sample MODELS_DIR=./models_sample
python tests/make_sample_data.py
python run_pipeline.py --steps ingest features eda train
```

Syntetyczne dane służą tylko do sprawdzenia, że kod działa. Ich wyniki nie są wynikami projektu.

### Zasoby dla pełnych danych

| | |
|---|---|
| Miejsce na dysku | ok. 30–40 GB (ZIP + CSV + Parquet). Po kroku `ingest` katalogi `data/zip` i `data/raw` można usunąć |
| RAM | 16 GB w zupełności wystarczy (`SPARK_DRIVER_MEMORY=8g`) |
| Słabszy sprzęt | jeden kwartał: `python run_pipeline.py --quarters Q2_2026` |

## Kroki pipeline'u i mapowanie na wytyczne

| Krok | Co robi | Sekcja raportu |
|---|---|---|
| `download` | pobiera `data_Q*_*.zip`, rozpakowuje dzienne CSV | 4.1 |
| `ingest` | grupuje pliki po nagłówku (schemat zmienia się w czasie), rzutuje typy, zapisuje Parquet partycjonowany po miesiącu; mierzy rozmiar CSV i Parquet | 4.1, 4.2 |
| `features` | wybiera 5 najliczniejszych modeli HDD, tworzy etykietę *awaria ≤ 30 dni*, cechy przyrostowe (funkcje okna), dzieli dane po dysku | 4.2 |
| `eda` | AFR per model i wg wieku, flota w czasie, rozkłady SMART dla dysków zdrowych i przed awarią | 4.3 |
| `train` | siatka hiperparametrów na walidacji, próg z maks. F1, metryki na teście, ważność cech, krzywa PR | 4.4, 4.5 |

Wyniki do raportu znajdziesz w `reports/tables/` (`ingest_summary.json`, `afr_by_model.csv`,
`model_comparison.csv`, `metrics.json` …) oraz w `reports/figures/`.

## Decyzje metodologiczne (warto opisać w raporcie)

- **Etykieta.** W danych `failure = 1` występuje tylko w ostatnim dniu życia dysku. Model uczy się
  rozpoznawać okres `HORIZON_DAYS` (30) dni przed awarią.
- **Cenzurowanie.** Dni bez awarii z ostatnich 30 dni okresu są usuwane, bo nie wiadomo, czy dysk
  nie padnie zaraz po końcu danych.
- **Podział po dysku.** Train, val i test są wyznaczane z hasha `serial_number`. Losowy podział
  wierszy wrzuciłby ten sam dysk do zbioru treningowego i testowego (wyciek danych).
- **Niezbalansowanie klas.** Pozytywy to ułamek procenta wierszy, więc negatywy w zbiorze
  treningowym są próbkowane (`NEG_POS_RATIO`). Walidacja i test zachowują prawdziwą proporcję klas.
  Oceniamy PR-AUC, precision i recall, a nie accuracy.
- **Wybór modeli dysków.** Znaczenie wartości SMART różni się między producentami, dlatego analiza
  obejmuje kilka najliczniejszych modeli HDD, a model dysku jest dodatkową cechą (one-hot).
- **Metryki na poziomie dysku.** `drive_recall` to odsetek padniętych dysków, które dostały alarm
  przed awarią. `drive_false_alarm_rate` to odsetek zdrowych dysków z co najmniej jednym fałszywym alarmem.
- **Cechy przyrostowe** (`*_delta7`) liczone są po 7 kolejnych **odczytach** dysku. Przy brakujących dniach
  w danych jest to przybliżenie 7 dni.

## Możliwe rozszerzenia

- Analiza przeżycia (Kaplan-Meier, model Coxa) zamiast klasyfikacji binarnej.
- Gradient boosting (`GBTClassifier`) i walidacja krzyżowa grupowana po dysku.
- Dłuższy horyzont danych (np. cały 2025 rok) i porównanie stabilności modeli w czasie.
- Strumieniowe ocenianie dziennych snapshotów przez Kafkę i Spark Structured Streaming.