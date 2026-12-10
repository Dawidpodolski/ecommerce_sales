"""Wspólne funkcje do wczytywania i przygotowania danych."""
from pathlib import Path
import pandas as pd
import numpy as np 
import sys

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

RANDOM_STATE = 42
sys.path.append("..")


MAPA_STATUSOW = {
    "Shipped": 0,
    "Shipped - Delivered to Buyer": 0,
    "Shipped - Picked Up": 0,
    "Shipped - Damaged": 0,
    "Cancelled": 1,
    "Shipped - Returned to Seller": 1,
}  # pozostałe statusy = wynik nieznany

POPRAWKI_STANOW = {
    "NEW DELHI": "DELHI", "ORISSA": "ODISHA",
    "RAJSHTHAN": "RAJASTHAN", "RAJSTHAN": "RAJASTHAN", "RJ": "RAJASTHAN",
    "PB": "PUNJAB", "PUNJAB/MOHALI/ZIRAKPUR": "PUNJAB",
    "PONDICHERRY": "PUDUCHERRY", "NL": "NAGALAND", "AR": "ARUNACHAL PRADESH",
}

KOLUMNY_DO_USUNIECIA = [
    "index", "Unnamed: 22", "currency", "ship-country",             #stałe
    "fulfilled-by",                                                 # duplikat Fulfilment
    "promotion-ids", "Status", "Courier Status", "Qty", "Amount",   # wyciek wyniku
]


def _etykieta_zamowienia(s: pd.Series) -> float:
    """1 jeśli choć jedna pozycja anulowana, nan jeśli wynik nieznany, inaczej 0."""
    if (s == 1).any():
        return 1
    if s.isna().any():
        return float("nan")
    return 0


def wczytaj_i_wyczysc(nazwa_pliku: str = "Amazon Sale Report.csv", zapisz: bool = True) -> pd.DataFrame:
    """Wczytuje dane z data/raw/, czyści je i zwraca tabelę zamówień (indeks: Order ID).

    Kolumna 'anulowane' to zmienna docelowa. Przy zapisz=True wynik trafia
    do data/processed/zamowienia.csv.
    """
    df = pd.read_csv(RAW_DIR / nazwa_pliku, low_memory=False)

    #zmienna docelowa
    df["anulowane"] = df["Status"].map(MAPA_STATUSOW)
    y_zam = df.groupby("Order ID")["anulowane"].agg(_etykieta_zamowienia).dropna().astype(int)

    #duplikaty i braki
    df = df[~df.drop(columns="index").duplicated()]
    df = df.dropna(subset=["ship-state"])

    #typy i ujednolicenie nazw
    df["Date"] = pd.to_datetime(df["Date"], format="%m-%d-%y")
    df["B2B"] = df["B2B"].astype(int)
    df["ship-postal-code"] = df["ship-postal-code"].astype(int).astype(str)
    df["ship-state"] = df["ship-state"].str.strip().str.upper().replace(POPRAWKI_STANOW)
    df["ship-city"] = df["ship-city"].str.strip().str.upper()

    #usunięcie kolumn zduplikowanych i z wyciekiem
    df = df.drop(columns=KOLUMNY_DO_USUNIECIA)
    df.columns = df.columns.str.strip()

    #agregacja do zamówień
    zam = df.groupby("Order ID").agg(
        data=("Date", "first"),
        fulfilment=("Fulfilment", "first"),
        kanal=("Sales Channel", "first"),
        poziom_wysylki=("ship-service-level", "first"),
        stan=("ship-state", "first"),
        miasto=("ship-city", "first"),
        b2b=("B2B", "first"),
        liczba_pozycji=("SKU", "size"),
        liczba_kategorii=("Category", "nunique"),
    )
    zam = zam.join(pd.crosstab(df["Order ID"], df["Category"]).add_prefix("kat_"))
    zam["dzien_tygodnia"] = zam["data"].dt.dayofweek
    zam["miesiac"] = zam["data"].dt.month
    zam = zam.drop(columns="data")
    zam = zam.join(y_zam.rename("anulowane"), how="inner")

    if zapisz:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        zam.to_csv(PROCESSED_DIR / "zamowienia.csv")
    return zam

def podzial_train_test_val(df: pd.DataFrame, target: str, test_size: float = 0.2):
    """Podział na zbiór trenignowy, testowy oraz walidacyjny"""
    X = df.drop(columns=[target])
    y = df[target]
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test


