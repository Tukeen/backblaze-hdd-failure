"""
Generator małego, syntetycznego zbioru w formacie Backblaze (test dymny).

Pozwala sprawdzić cały pipeline w kilka minut, bez pobierania kilku GB:

    DATA_DIR=./data_sample REPORTS_DIR=./reports_sample MODELS_DIR=./models_sample \
        python tests/make_sample_data.py
    DATA_DIR=./data_sample REPORTS_DIR=./reports_sample MODELS_DIR=./models_sample \
        python run_pipeline.py --steps ingest features eda train

Celowo symuluje problemy prawdziwych danych:
  - zmiana nagłówka w połowie okresu (nowa kolumna SMART),
  - puste wartości SMART dla części modeli,
  - narastanie błędów SMART 5/187/197 przed awarią (sygnał do nauczenia).
Wyniki na tych danych NIE są wynikami projektu.
"""
import csv
import datetime as dt
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

N_DRIVES = 4000
N_DAYS = 120
MODELS = {  # model: (pojemność TB, dzienne prawdopodobieństwo awarii)
    "ST12000NM0008": (12, 0.00025),
    "TOSHIBA MG07ACA14TA": (14, 0.00012),
    "HGST HUH721212ALN604": (12, 0.0004),
    "WDC WUH721816ALE6L4": (16, 0.00008),
    "ST16000NM001G": (16, 0.00015),
    "CT250MX500SSD1": (0.25, 0.0001),
}
BASE = ["date", "serial_number", "model", "capacity_bytes", "failure",
        "datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num", "is_legacy_format"]
SMART = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 192, 193, 194, 197, 198, 199, 240, 241, 242]


def header(day_idx: int) -> list[str]:
    ids = SMART + ([183, 184] if day_idx >= N_DAYS // 2 else [])   # zmiana schematu
    return BASE + [f"smart_{i}_{k}" for i in ids for k in ("normalized", "raw")]


def main() -> None:
    rng = random.Random(0)
    out = config.RAW_DIR / "SAMPLE"
    out.mkdir(parents=True, exist_ok=True)
    start = dt.date(2026, 1, 1)

    drives = []
    for n in range(N_DRIVES):
        model = rng.choice(list(MODELS))
        cap, p = MODELS[model]
        fail_day = next((d for d in range(N_DAYS) if rng.random() < p * 3), None)
        drives.append({"sn": f"SN{n:06d}", "model": model, "cap": int(cap * 1e12),
                       "fail_day": fail_day, "hours": rng.randint(500, 60000),
                       "temp": rng.randint(22, 40), "base5": 0 if rng.random() < 0.97 else rng.randint(1, 8)})

    for d in range(N_DAYS):
        cols = header(d)
        date = (start + dt.timedelta(days=d)).isoformat()
        with open(out / f"{date}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for dr in drives:
                if dr["fail_day"] is not None and d > dr["fail_day"]:
                    continue                       # dysk usunięty po awarii
                days_left = None if dr["fail_day"] is None else dr["fail_day"] - d
                ramp = 0 if days_left is None or days_left > 40 else (40 - days_left)
                noisy = rng.random() < 0.6         # nie każda awaria daje sygnał w SMART
                row = {c: "" for c in cols}
                row.update(date=date, serial_number=dr["sn"], model=dr["model"],
                           capacity_bytes=dr["cap"], failure=int(days_left == 0),
                           datacenter="sac0", is_legacy_format=0)
                vals = {
                    1: rng.randint(0, 200_000_000), 3: 0, 4: rng.randint(1, 30),
                    5: dr["base5"] + (ramp * rng.randint(0, 6) if noisy else 0),
                    7: rng.randint(0, 900_000_000), 9: dr["hours"] + 24 * d, 10: 0,
                    12: rng.randint(1, 30), 187: ramp // 3 if noisy and rng.random() < 0.5 else 0,
                    188: 0, 192: rng.randint(0, 600), 193: rng.randint(0, 900),
                    194: dr["temp"] + rng.randint(-2, 2),
                    197: ramp // 2 if noisy and rng.random() < 0.5 else 0,
                    198: ramp // 4 if noisy and rng.random() < 0.3 else 0, 199: 0,
                    240: dr["hours"] + 24 * d, 241: rng.randint(10**9, 10**11), 242: rng.randint(10**9, 10**11),
                    183: 0, 184: 0,
                }
                for i, v in vals.items():
                    if f"smart_{i}_raw" not in row:
                        continue
                    if dr["model"].startswith("TOSHIBA") and i in (187, 188):
                        continue                   # brak atrybutu u producenta -> pusta wartość
                    row[f"smart_{i}_raw"] = v
                    row[f"smart_{i}_normalized"] = 100
                w.writerow(row)
    print(f"Wygenerowano {N_DAYS} plików w {out}")


if __name__ == "__main__":
    main()
