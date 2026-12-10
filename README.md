# ecommerce_sales
elo 320

## Struktura projektu

```
ecommerce_sales/
├── data/
│   ├── raw/                     # CSV z Kaggle, nie commitować (.gitignore)
│   └── processed/               # wynik czyszczenia, też w .gitignore
├── src/
│   └── dane.py                  # WSPÓLNE: wczytaj_i_wyczysc(), podzial_train_test()
├── notebooks/
│   ├── nadzorowane/             # notebooki uczenia nadzorowanego
│   └── nienadzorowane/          # notebooki uczenia nienadzorowanego
├── outputs/
│   ├── predykcje_test.csv       # id, y_true, y_score, y_pred
│   └── segmenty_test.csv        # id, segment, czy_anomalia
├── reports/figures/             # wykresy do raportu .docx
├── requirements.txt
├── .gitignore
└── README.md
```

## Dane

Danych nie ma w repo (`data/` jest w `.gitignore`), każdy pobiera je lokalnie.

- **Źródło:** TODO: link do zbioru danych
- **Pliki:** TODO: nazwy plików, które trzeba pobrać

Kroki:
1. Pobierz dane ze źródła powyżej.
2. Wrzuć pliki do `data/raw/` (bez zmiany nazw).
3. Uruchom czyszczenie (`wczytaj_i_wyczysc()` z `src/dane.py`); wynik trafi do `data/processed/`.

## Uruchomienie

```bash
pip install -r requirements.txt
```
