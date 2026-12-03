"""
Eksperimen klasifikasi kepuasan mahasiswa terhadap EDLINK.
Jalankan dari folder utama repository:
    python src/analisis_edlink.py
"""
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.compose import make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

# Konfigurasi
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "kuesioner_edlink_anonim.csv"
BATAS_PUAS = 3.0  # label cukup/tinggi jika rata-rata C7 >= 3

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}. "
            "Pastikan CSV berada di folder data/."
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]

    fitur_cols = [c for c in df.columns if any(c.startswith(f"C{i}.") for i in range(1, 7))]
    target_cols = [c for c in df.columns if c.startswith("C7.")]

    if not fitur_cols or len(target_cols) != 4:
        raise ValueError("Kolom C1-C6 atau empat butir C7 tidak ditemukan. Periksa struktur CSV.")

    X = df[fitur_cols].apply(pd.to_numeric, errors="coerce")
    nilai_c7 = df[target_cols].apply(pd.to_numeric, errors="coerce")
    rata_c7 = nilai_c7.mean(axis=1)

    valid = rata_c7.notna() & X.notna().any(axis=1)
    X = X.loc[valid]
    y = np.where(rata_c7.loc[valid] >= BATAS_PUAS, "Kepuasan cukup/tinggi", "Kepuasan rendah")

    print(f"Jumlah data yang dianalisis: {len(X)}")
    print(f"Jumlah fitur C1-C6: {len(fitur_cols)}")
    print("\nDistribusi kelas:")
    print(pd.Series(y).value_counts().to_string())

    jumlah_min = pd.Series(y).value_counts().min()
    n_splits = min(5, int(jumlah_min))
    if n_splits < 2:
        raise ValueError("Jumlah anggota pada salah satu kelas kurang dari 2; cross-validation tidak dapat dilakukan.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }

    model_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])

    model_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        )),
    ])

    hasil = []
    for nama, model in [
        ("Logistic Regression", model_lr),
        ("Random Forest", model_rf),
    ]:
        skor = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        baris = {"Model": nama}
        for metrik in scoring:
            nilai = skor[f"test_{metrik}"]
            baris[f"{metrik}_mean"] = nilai.mean()
            baris[f"{metrik}_std"] = nilai.std()
        hasil.append(baris)

    hasil_df = pd.DataFrame(hasil)
    print("\nHasil Stratified Cross-Validation (rata-rata dan standar deviasi):")
    print(hasil_df.round(4).to_string(index=False))

    output = ROOT / "hasil_evaluasi.csv"
    hasil_df.to_csv(output, index=False)
    print(f"\nHasil disimpan ke: {output}")

if __name__ == "__main__":
    main()
