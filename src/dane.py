"""Wspólne funkcje do wczytywania i przygotowania danych."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42


def wczytaj_i_wyczysc(nazwa_pliku: str) -> pd.DataFrame:
    """Wczytuje CSV z data/raw/ i zwraca oczyszczony DataFrame."""
    df = pd.read_csv(RAW_DIR / nazwa_pliku)
    # TODO: czyszczenie danych
    return df


def podzial_train_test(df: pd.DataFrame, target: str, test_size: float = 0.2):
    """Wspólny podział train/test (ten sam random_state dla obu części projektu)."""
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
