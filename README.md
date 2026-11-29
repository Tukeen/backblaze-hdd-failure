# Predykcja awarii dysków twardych – Backblaze Drive Stats

Projekt zaliczeniowy z przedmiotu **Systemy Big Data i NoSQL** (AGH).

Cel: przewidzieć, czy dysk twardy ulegnie awarii w ciągu **30 dni**, na podstawie
dziennych odczytów SMART z centrów danych Backblaze.

- **Apache Spark (PySpark)**: przetwarzanie 12,6 GB CSV, cechy, agregacje.
- **Spark MLlib**: regresja logistyczna porównana z lasem losowym.
- **MongoDB**: warstwa wyników, czyli profil i historia ryzyka każdego dysku jako dokument.

Dane: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), licencja MIT.
Domyślnie Q2 2026: 91 dziennych plików CSV, 32 mln wierszy, 359 tys. dysków.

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
│   ├── train.py           # 5. regresja logistyczna + Random Forest, metryki
│   └── mongo_export.py    # 6. ocena ryzyka, eksport do MongoDB, zapytania
├── tests/
│   └── make_sample_data.py  # mały syntetyczny zbiór do szybkiego testu
├── reports/               # wyniki: tables/*.csv|json, figures/*.png
├── Dockerfile, docker-compose.yml, requirements.txt
```

## Uruchomienie

### Opcja A: Docker (zalecana; Spark, Java i MongoDB w kontenerach)

Wymagania: Docker Desktop (Windows/macOS) albo Docker Engine (Linux).

```bash
docker compose build
docker compose run --rm --service-ports pipeline      # cały pipeline, MongoDB startuje sam
```

- Pojedyncze kroki: `docker compose run --rm pipeline python run_pipeline.py --steps train mongo`
- Dane trafiają do nazwanego wolumenu Dockera `bbdata` (szybciej niż folder hosta), a wyniki
  i modele do `reports/` i `models/` w projekcie.
- Pamięć: Spark dostaje domyślnie 6 GB (`SPARK_DRIVER_MEMORY`). Docker Desktop musi mieć
  przydzielone więcej, np. 8–10 GB: *Settings → Resources* albo plik `.wslconfig` przy WSL2.
- Podgląd bazy: [MongoDB Compass](https://www.mongodb.com/products/tools/compass), adres `mongodb://localhost:27017`, baza `hdd_failure`.
- Sprzątanie: `docker compose down` (zostawia dane), `docker compose down -v` (usuwa też dane i bazę).

### Opcja B: lokalnie

Wymagania: Python 3.10+ i Java 17 lub 21 (`java -version`). Krok `mongo` wymaga działającego
serwera MongoDB, np. `docker compose up -d mongo` albo lokalnej instalacji MongoDB Community Server.
Adres serwera ustawia `MONGO_URI` (domyślnie `mongodb://localhost:27017`). Bez serwera krok `mongo`
wypisuje ostrzeżenie i jest pomijany, a reszta pipeline'u działa normalnie.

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
python -m pip install -r requirements.txt
python run_pipeline.py
```

Uwagi dla Windowsa:
- **Nie trzymaj danych w folderze OneDrive.** Dane zajmują kilkanaście GB, które OneDrive próbowałby
  synchronizować, a blokady plików potrafią psuć zapisy Sparka. Ustaw katalog danych poza nim,
  np. `$env:DATA_DIR = "$env:USERPROFILE\bbdata"`.
- Spark na Windowsie zapisuje pliki przez bibliotekę Hadoop, która potrzebuje `winutils.exe` i `hadoop.dll`
  (repozytorium `cdarlint/winutils`, katalog `hadoop-3.3.6/bin`). Skopiuj je np. do `%USERPROFILE%\hadoop\bin`,
  ustaw `HADOOP_HOME` na `%USERPROFILE%\hadoop` i dodaj `bin` do `PATH`. Bez tego krok `ingest` kończy się
  błędem `HADOOP_HOME is unset` / `UnsatisfiedLinkError`.
- Na laptopie w domenie firmowej `winutils ls` może zwracać błąd 1789 (*trust relationship failed*).
  Sparkowi to nie przeszkadza.
- Po zmianie zmiennych środowiskowych zamknij całe VS Code (*File → Exit*), żeby nowe terminale je widziały.

### Szybki test (ok. 3 minuty, bez pobierania danych)

```bash
export DATA_DIR=./data_sample REPORTS_DIR=./reports_sample MODELS_DIR=./models_sample
python tests/make_sample_data.py
python run_pipeline.py --steps ingest features eda train mongo
```

Syntetyczne dane służą tylko do sprawdzenia, że kod działa. Ich wyniki nie są wynikami projektu.
Bez serwera MongoDB można przetestować krok `mongo` na atrapie: `pip install mongomock`,
`MONGO_URI=mongomock://`.

### Zasoby dla pełnych danych (jeden kwartał)

| | |
|---|---|
| Miejsce na dysku | ok. 20 GB (ZIP 2,1 GB + CSV 12,6 GB + Parquet 1,4 GB + cechy). Po kroku `ingest` katalogi `zip` i `raw` można usunąć |
| RAM | 16 GB wystarczy (`SPARK_DRIVER_MEMORY=8g` lokalnie, 6g w Dockerze) |
| Czas | ok. 15 minut bez pobierania; krok `mongo` dodaje kilka minut |
| MongoDB | ok. 184 tys. dokumentów, rzędu 100–200 MB |

## Kroki pipeline'u i mapowanie na wytyczne

| Krok | Co robi | Sekcja raportu |
|---|---|---|
| `download` | pobiera `data_Q*_*.zip` (wznawia przerwane pobieranie), rozpakowuje dzienne CSV | 4.1 |
| `ingest` | grupuje pliki po nagłówku (schemat zmienia się w czasie), rzutuje typy, zapisuje Parquet partycjonowany po miesiącu; mierzy rozmiar CSV i Parquet | 4.1, 4.2 |
| `features` | wybiera 5 najliczniejszych modeli HDD, tworzy etykietę *awaria ≤ 30 dni*, cechy przyrostowe (funkcje okna), dzieli dane po dysku; osobno zapisuje ostatnie odczyty każdego dysku do oceny ryzyka | 4.2 |
| `eda` | AFR per model i wg wieku, flota w czasie, rozkłady SMART dla dysków zdrowych i przed awarią | 4.3 |
| `train` | siatka hiperparametrów na walidacji, próg z maks. F1, metryki na teście, ważność cech, krzywa PR | 4.4, 4.5 |
| `mongo` | ocenia ryzyko lasem losowym, ładuje profile dysków do MongoDB, zakłada indeksy, wykonuje zapytania agregujące | warstwa wyników |

Wyniki do raportu znajdziesz w `reports/tables/` (`ingest_summary.json`, `afr_by_model.csv`,
`model_comparison.csv`, `metrics.json`, `mongo_*.csv` …) oraz w `reports/figures/`.

## MongoDB: model danych

Kolekcja `drives`, jeden dokument na dysk (`_id` = numer seryjny):

```json
{
  "_id": "ZL2ABCD1", "model": "TOSHIBA MG07ACA14TA", "capacity_tb": 14.0, "split": "test",
  "as_of": "2026-06-30", "age_years": 4.12, "temperature_c": 36.0,
  "smart": {"5": 8, "187": 0, "197": 16, "198": 16, "...": 0},
  "smart_delta7": {"5": 8, "197": 16, "...": 0},
  "risk": {"score": 0.87, "alarm": true, "alarm_days": 6, "threshold": 0.663, "scorer": "random_forest"},
  "history": [{"date": "2026-06-17", "score": 0.12}, "...", {"date": "2026-06-30", "score": 0.87}],
  "failure": {"failed": false, "date": null}
}
```

(wartości przykładowe). Kolekcja `runs` przechowuje parametry przebiegu i metryki modeli.
Indeksy: `risk.score` malejąco, `(model, risk.alarm)`, `(split, failure.failed)`.

## Decyzje metodologiczne (warto opisać w raporcie)

- **Etykieta.** W danych `failure = 1` występuje tylko w ostatnim dniu życia dysku. Model uczy się
  rozpoznawać okres `HORIZON_DAYS` (30) dni przed awarią.
- **Cenzurowanie.** Dni bez awarii z ostatnich 30 dni okresu są usuwane ze zbioru do ML, bo nie wiadomo,
  czy dysk nie padnie zaraz po końcu danych. Do oceny ryzyka w kroku `mongo` trafiają za to właśnie
  najnowsze odczyty: to bieżący stan floty.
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
- **Ocena ryzyka w MongoDB obejmuje wszystkie dyski**, także treningowe. To raport operacyjny,
  nie ewaluacja; skuteczność alarmów (zapytanie Q3) liczona jest tylko na zbiorze testowym.

## Możliwe rozszerzenia

- Analiza przeżycia (Kaplan-Meier, model Coxa) zamiast klasyfikacji binarnej.
- Gradient boosting (`GBTClassifier`) i walidacja krzyżowa grupowana po dysku.
- Dłuższy horyzont danych (np. cały 2025 rok) i porównanie stabilności modeli w czasie.
- Strumieniowe ocenianie dziennych snapshotów przez Kafkę i Spark Structured Streaming,
  z zapisem do MongoDB przez MongoDB Spark Connector.
