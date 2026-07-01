"""
Automate Preprocessing - Wine Quality Dataset
Author: Muhammad Arfy Rafa Fakhrezie (arfyrafa27)

Script ini melakukan preprocessing otomatis pada dataset Wine Quality
dari UCI Machine Learning Repository. Pipeline mencakup:
1. Data Loading (gabung red + white wine)
2. Data Cleaning (missing values, duplikat, outlier)
3. Feature Engineering (fitur baru)
4. Data Preprocessing (encoding, scaling)
5. Menyimpan dataset hasil preprocessing
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(data_dir):
    """
    Load dataset Wine Quality dari folder dataset_raw.
    Menggabungkan dataset red wine dan white wine dengan
    menambahkan kolom 'wine_type' sebagai identifikasi.
    """
    red_path = os.path.join(data_dir, "winequality-red.csv")
    white_path = os.path.join(data_dir, "winequality-white.csv")

    # Load kedua dataset (separator = ;)
    df_red = pd.read_csv(red_path, sep=";")
    df_white = pd.read_csv(white_path, sep=";")

    # Tambahkan kolom wine_type
    df_red["wine_type"] = "red"
    df_white["wine_type"] = "white"

    # Gabungkan kedua dataset
    df = pd.concat([df_red, df_white], axis=0, ignore_index=True)

    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"  - Red wine: {len(df_red)} samples")
    print(f"  - White wine: {len(df_white)} samples")

    return df


def clean_data(df):
    """
    Membersihkan dataset:
    - Handling missing values
    - Menghapus duplikat
    - Handling outlier menggunakan IQR method
    """
    print("\n[INFO] Cleaning data...")

    # 1. Handling missing values
    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        # Isi missing values numerik dengan median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        print(f"  - Missing values ditangani: {missing_before} -> {df.isnull().sum().sum()}")
    else:
        print("  - Tidak ada missing values")

    # 2. Menghapus duplikat
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  - Duplikat dihapus: {duplicates} baris")
    else:
        print("  - Tidak ada duplikat")

    # 3. Handling outlier dengan IQR method
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # Exclude target column 'quality' dari outlier removal
    numeric_cols = [col for col in numeric_cols if col != "quality"]

    outlier_count = 0
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Clip outlier daripada menghapus baris
        outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        outlier_count += outliers
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    print(f"  - Outlier di-clip: {outlier_count} nilai")
    print(f"  - Shape setelah cleaning: {df.shape}")

    return df


def feature_engineering(df):
    """
    Membuat fitur-fitur baru:
    - total_acidity: fixed acidity + volatile acidity
    - free_sulfur_ratio: free sulfur dioxide / total sulfur dioxide
    - alcohol_category: kategori alkohol (low, medium, high)
    - quality_label: label kualitas (low, medium, high)
    """
    print("\n[INFO] Feature Engineering...")

    # 1. Total Acidity
    df["total_acidity"] = df["fixed acidity"] + df["volatile acidity"]
    print("  - Fitur 'total_acidity' dibuat")

    # 2. Free Sulfur Ratio
    df["free_sulfur_ratio"] = df["free sulfur dioxide"] / df["total sulfur dioxide"]
    # Handle division by zero
    df["free_sulfur_ratio"] = df["free_sulfur_ratio"].replace([np.inf, -np.inf], 0).fillna(0)
    print("  - Fitur 'free_sulfur_ratio' dibuat")

    # 3. Alcohol Category
    df["alcohol_category"] = pd.cut(
        df["alcohol"],
        bins=[0, 10, 12, 20],
        labels=["low", "medium", "high"]
    )
    print("  - Fitur 'alcohol_category' dibuat")

    # 4. Quality Label (target variable)
    # Low: 3-4, Medium: 5-6, High: 7-9
    def categorize_quality(quality):
        if quality <= 4:
            return "low"
        elif quality <= 6:
            return "medium"
        else:
            return "high"

    df["quality_label"] = df["quality"].apply(categorize_quality)
    print("  - Fitur 'quality_label' dibuat")

    # Tampilkan distribusi quality_label
    print(f"\n  Distribusi quality_label:")
    for label, count in df["quality_label"].value_counts().items():
        print(f"    - {label}: {count} ({count/len(df)*100:.1f}%)")

    return df


def preprocess(df):
    """
    Preprocessing dataset:
    - Label encoding untuk kolom kategorikal
    - Standard scaling untuk fitur numerik
    - Menyiapkan dataset final
    """
    print("\n[INFO] Preprocessing...")

    df_processed = df.copy()

    # 1. Label Encoding untuk kolom kategorikal
    le_wine_type = LabelEncoder()
    df_processed["wine_type"] = le_wine_type.fit_transform(df_processed["wine_type"])
    print(f"  - wine_type encoded: {dict(zip(le_wine_type.classes_, le_wine_type.transform(le_wine_type.classes_)))}")

    le_alcohol_cat = LabelEncoder()
    df_processed["alcohol_category"] = le_alcohol_cat.fit_transform(df_processed["alcohol_category"])
    print(f"  - alcohol_category encoded: {dict(zip(le_alcohol_cat.classes_, le_alcohol_cat.transform(le_alcohol_cat.classes_)))}")

    # 2. Encode target variable
    le_quality = LabelEncoder()
    df_processed["quality_label"] = le_quality.fit_transform(df_processed["quality_label"])
    print(f"  - quality_label encoded: {dict(zip(le_quality.classes_, le_quality.transform(le_quality.classes_)))}")

    # 3. Hapus kolom 'quality' asli (gunakan quality_label sebagai target)
    df_processed = df_processed.drop(columns=["quality"])

    # 4. Standard Scaling untuk fitur numerik
    feature_cols = [col for col in df_processed.columns if col != "quality_label"]
    scaler = StandardScaler()
    df_processed[feature_cols] = scaler.fit_transform(df_processed[feature_cols])
    print(f"  - StandardScaler diterapkan pada {len(feature_cols)} fitur")

    print(f"\n  Shape dataset final: {df_processed.shape}")
    print(f"  Kolom: {list(df_processed.columns)}")

    return df_processed


def save_data(df, output_dir):
    """
    Menyimpan dataset hasil preprocessing ke folder dataset_preprocessing.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "wine_quality_preprocessed.csv")
    df.to_csv(output_path, index=False)
    print(f"\n[INFO] Dataset disimpan ke: {output_path}")
    print(f"  - Shape: {df.shape}")


def main():
    """
    Pipeline utama preprocessing otomatis.
    """
    print("=" * 60)
    print("AUTOMATED PREPROCESSING - WINE QUALITY DATASET")
    print("Author: Muhammad Arfy Rafa Fakhrezie (arfyrafa27)")
    print("=" * 60)

    # Tentukan path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(base_dir), "dataset_raw")
    output_dir = os.path.join(base_dir, "dataset_preprocessing")

    # Pipeline
    df = load_data(data_dir)
    df = clean_data(df)
    df = feature_engineering(df)
    df = preprocess(df)
    save_data(df, output_dir)

    print("\n" + "=" * 60)
    print("PREPROCESSING SELESAI!")
    print("=" * 60)


if __name__ == "__main__":
    main()
