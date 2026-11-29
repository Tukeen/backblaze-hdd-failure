"""
Uruchamia cały pipeline albo wybrane kroki.

    python run_pipeline.py                      # wszystkie kroki
    python run_pipeline.py --steps ingest eda   # tylko wybrane
    python run_pipeline.py --quarters Q1_2026   # inny zakres danych
    python run_pipeline.py --steps mongo        # tylko eksport do MongoDB (po train)
"""
import argparse
import time

STEPS = ["download", "ingest", "features", "eda", "train", "mongo"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--quarters", nargs="+", default=None, help="np. Q1_2026 Q2_2026 (krok download)")
    args = p.parse_args()

    from src import download, eda, features, ingest, mongo_export, train
    modules = {"download": download, "ingest": ingest, "features": features, "eda": eda,
               "train": train, "mongo": mongo_export}

    for step in STEPS:
        if step not in args.steps:
            continue
        t0 = time.time()
        print(f"\n===== {step.upper()} =====")
        if step == "download":
            modules[step].main(args.quarters)
        else:
            modules[step].main()
        print(f"===== {step} zakończony w {time.time() - t0:.0f}s =====")


if __name__ == "__main__":
    main()
