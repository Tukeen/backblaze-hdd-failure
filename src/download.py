"""
Krok 1: pobranie kwartalnych archiwów Backblaze Drive Stats i rozpakowanie CSV.

Archiwa ZIP zawierają po jednym pliku CSV na dzień (YYYY-MM-DD.csv).
Pomijamy śmieci z macOS (__MACOSX, ._plik.csv), które bywają w archiwach.
Pobieranie i rozpakowanie są idempotentne: istniejące pliki nie są nadpisywane.
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from . import config


def download_quarter(quarter: str) -> Path:
    url = f"{config.BASE_URL}data_{quarter}.zip"
    target = config.ZIP_DIR / f"data_{quarter}.zip"
    if target.exists():
        print(f"[download] {target.name} już istnieje, pomijam")
        return target

    print(f"[download] {url}")
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while chunk := resp.read(8 * 1024 * 1024):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.rename(target)
    return target


def extract_quarter(zip_path: Path, quarter: str) -> int:
    out_dir = config.RAW_DIR / quarter
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = Path(member.filename)
            if (member.is_dir() or name.suffix != ".csv"
                    or "__MACOSX" in name.parts or name.name.startswith("._")):
                continue
            dest = out_dir / name.name          # spłaszczamy strukturę katalogów
            if not dest.exists():
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            n += 1
    print(f"[download] {quarter}: {n} plików CSV w {out_dir}")
    return n


def main(quarters=None) -> None:
    config.ensure_dirs()
    for q in quarters or config.QUARTERS:
        extract_quarter(download_quarter(q), q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quarters", nargs="+", default=config.QUARTERS, help="np. Q1_2026 Q2_2026")
    main(p.parse_args().quarters)
