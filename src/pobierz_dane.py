"""Pobiera zbiór z Kaggle (kagglehub) i kopiuje pliki CSV do data/raw/.

Uruchomienie z katalogu głównego repo:
    python src/pobierz_dane.py
"""
import shutil
from datetime import date
from pathlib import Path

import kagglehub

DATASET = "thedevastator/unlock-profits-with-e-commerce-sales-data"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def pobierz() -> list[Path]:
    cache_dir = Path(kagglehub.dataset_download(DATASET))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    skopiowane = []
    for plik in sorted(cache_dir.rglob("*.csv")):
        cel = RAW_DIR / plik.name
        shutil.copy2(plik, cel)
        skopiowane.append(cel)
    return skopiowane


if __name__ == "__main__":
    pliki = pobierz()
    print(f"Zbiór: {DATASET} | data pobrania: {date.today()}")
    for p in pliki:
        print(f"  {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")
