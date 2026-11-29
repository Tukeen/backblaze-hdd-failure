"""
Krok 1: pobranie kwartalnych archiwów Backblaze Drive Stats i rozpakowanie CSV.

Archiwa ZIP zawierają po jednym pliku CSV na dzień (YYYY-MM-DD.csv).
Pomijamy śmieci z macOS (__MACOSX, ._plik.csv), które bywają w archiwach.

Pobieranie jest odporne na zerwane połączenia: plik zapisywany jest jako
*.part, a przy błędzie pobieranie jest wznawiane od miejsca przerwania
(nagłówek HTTP Range). Gotowy plik musi mieć rozmiar zgodny z serwerem
i być poprawnym ZIP-em. Ponowne uruchomienie pomija kompletne archiwa.
"""
import argparse
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from . import config

CHUNK = 8 * 1024 * 1024
MAX_RETRIES = 20


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers.get("Content-Length", 0))


def download_quarter(quarter: str) -> Path:
    url = f"{config.BASE_URL}data_{quarter}.zip"
    target = config.ZIP_DIR / f"data_{quarter}.zip"
    tmp = target.with_suffix(".part")

    if target.exists():
        if zipfile.is_zipfile(target):
            print(f"[download] {target.name} już istnieje, pomijam")
            return target
        # niekompletny plik z poprzedniej wersji skryptu -> wznawiamy od niego
        print(f"[download] {target.name} jest niekompletny, wznawiam pobieranie")
        target.replace(tmp)

    total = remote_size(url)
    print(f"[download] {url} ({total / 1e9:.2f} GB)")

    for attempt in range(1, MAX_RETRIES + 1):
        done = tmp.stat().st_size if tmp.exists() else 0
        if total and done >= total:
            break
        headers = {"Range": f"bytes={done}-"} if done else {}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                if done and resp.status != 206:      # serwer zignorował Range
                    done = 0
                with open(tmp, "ab" if done else "wb") as out:
                    while chunk := resp.read(CHUNK):
                        out.write(chunk)
                        done += len(chunk)
                        if total:
                            print(f"\r  {done / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
            if not total:
                break
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            wait = min(5 * attempt, 60)
            print(f"\n  przerwane ({type(e).__name__}: {e}); próba {attempt}/{MAX_RETRIES} za {wait}s")
            time.sleep(wait)
    print()

    size = tmp.stat().st_size if tmp.exists() else 0
    if total and size != total:
        raise SystemExit(f"Pobrano {size} z {total} bajtów - uruchom krok download ponownie, wznowi pobieranie.")
    if not zipfile.is_zipfile(tmp):
        tmp.unlink()
        raise SystemExit(f"{tmp.name} nie jest poprawnym ZIP-em - usunięto, uruchom ponownie.")
    tmp.replace(target)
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
            if not dest.exists() or dest.stat().st_size != member.file_size:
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