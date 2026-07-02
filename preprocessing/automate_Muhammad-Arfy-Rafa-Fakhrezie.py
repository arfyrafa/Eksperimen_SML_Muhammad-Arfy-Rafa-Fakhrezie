"""
Automate Preprocessing - Product Positioning Dataset
Author: Muhammad Arfy Rafa Fakhrezie (arfyrafa27)

Script ini melakukan preprocessing otomatis pada dataset Product Positioning
dari Kaggle. Pipeline mencakup:
1. Data Loading (Product Positioning.csv)
2. Data Cleaning (missing values, duplikat, outlier dengan IQR clipping)
3. Feature Engineering (Price_Difference, Price_Ratio, Sales_to_Price)
4. Data Preprocessing (Label Encoding, Standard Scaling)
5. Menyimpan dataset hasil preprocessing
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(data_dir):
    """
    Load dataset Product Positioning dari folder dataset_raw.
    """
    data_path = os.path.join(data_dir, "Product Positioning.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset tidak ditemukan di {data_path}")

    df = pd.read_csv(data_path)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df):
    """
    Melakukan cleaning data:
    - Menghapus kolom identifier yang tidak relevan (Product ID)
    - Handling missing values (imputasi jika ada)
    - Menghapus baris duplikat
    - Handling outlier untuk kolom numerik dengan IQR clipping
    """
    df_cleaned = df.copy()

    # Drop Product ID jika ada
    if "Product ID" in df_cleaned.columns:
        df_cleaned = df_cleaned.drop(columns=["Product ID"])
        print("[INFO] Kolom 'Product ID' dihapus.")

    # 1. Handling Missing Values
    missing_sum = df_cleaned.isnull().sum().sum()
    if missing_sum > 0:
        print(f"[INFO] Mendeteksi {missing_sum} missing values. Melakukan imputasi...")
        for col in df_cleaned.columns:
            if df_cleaned[col].isnull().sum() > 0:
                if df_cleaned[col].dtype in [np.float64, np.int64]:
                    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
                else:
                    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0])
    else:
        print("[INFO] Tidak ada missing values.")

    # 2. Menghapus Duplikat
    dup_count = df_cleaned.duplicated().sum()
    if dup_count > 0:
        df_cleaned = df_cleaned.drop_duplicates().reset_index(drop=True)
        print(f"[INFO] Menghapus {dup_count} baris duplikat.")
    else:
        print("[INFO] Tidak ada baris duplikat.")

    # 3. Handling Outlier dengan IQR Clipping (kecuali target Product Category jika merupakan numerik)
    numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_total = 0
    for col in numeric_cols:
        Q1 = df_cleaned[col].quantile(0.25)
        Q3 = df_cleaned[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Hitung outlier
        outliers = ((df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)).sum()
        outlier_total += outliers
        
        # Clip outlier
        df_cleaned[col] = df_cleaned[col].clip(lower=lower_bound, upper=upper_bound)
        
    print(f"[INFO] Outlier di-clip menggunakan IQR method. Total outlier terdeteksi & di-clip: {outlier_total}")
    return df_cleaned


def feature_engineering(df):
    """
    Membuat fitur-fitur baru:
    1. Price_Difference = Price - Competitor's Price
    2. Price_Ratio = Price / Competitor's Price
    3. Sales_to_Price = Sales Volume * Price (Estimasi Revenue)
    """
    df_fe = df.copy()
    
    # 1. Price Difference
    df_fe["Price_Difference"] = df_fe["Price"] - df_fe["Competitor's Price"]
    
    # 2. Price Ratio
    df_fe["Price_Ratio"] = df_fe["Price"] / (df_fe["Competitor's Price"] + 1e-5) # hindari division by zero
    
    # 3. Sales to Price (Estimated Revenue)
    df_fe["Sales_to_Price"] = df_fe["Sales Volume"] * df_fe["Price"]
    
    print("[INFO] Feature Engineering selesai. Kolom baru ditambahkan: Price_Difference, Price_Ratio, Sales_to_Price")
    return df_fe


def preprocess_data(df):
    """
    Melakukan encoding dan scaling:
    - Label Encoding untuk kolom kategorikal
    - Standard Scaling untuk kolom numerik (kecuali target)
    """
    df_prep = df.copy()
    
    # Pisahkan target
    target_col = "Product Category"
    if target_col not in df_prep.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan!")
        
    # Label Encoding untuk kolom target
    le_target = LabelEncoder()
    df_prep[target_col] = le_target.fit_transform(df_prep[target_col])
    print(f"[INFO] Target '{target_col}' berhasil diencode: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")
    
    # Label Encoding untuk kolom fitur kategorikal lainnya
    categorical_cols = df_prep.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_prep[col] = le.fit_transform(df_prep[col])
        categorical_encoders[col] = le
        print(f"  - Fitur '{col}' diencode: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
    # Standard Scaling untuk kolom numerik (kecuali target)
    numeric_features = [col for col in df_prep.select_dtypes(include=[np.number]).columns if col != target_col]
    
    scaler = StandardScaler()
    df_prep[numeric_features] = scaler.fit_transform(df_prep[numeric_features])
    print(f"[INFO] Penerapan StandardScaler pada fitur numerik: {numeric_features}")
    
    return df_prep


def save_data(df, output_dir):
    """
    Menyimpan dataset hasil preprocessing.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "product_positioning_preprocessed.csv")
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Dataset preprocessing berhasil disimpan di: {output_path}")
    print(f"          Final Shape: {df.shape[0]} rows, {df.shape[1]} columns")


def main():
    # Definisikan path relative dari workspace root
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_raw_dir = os.path.join(os.path.dirname(base_dir), "dataset_raw")
    output_dir = os.path.join(base_dir, "dataset_preprocessing")
    
    print("="*60)
    print("MEMULAI PIPELINE PREPROCESSING OTOMATIS")
    print("="*60)
    
    # Jalankan pipeline
    df = load_data(data_raw_dir)
    df_cleaned = clean_data(df)
    df_fe = feature_engineering(df_cleaned)
    df_preprocessed = preprocess_data(df_fe)
    save_data(df_preprocessed, output_dir)
    
    print("="*60)
    print("PIPELINE PREPROCESSING OTOMATIS SELESAI")
    print("="*60)


if __name__ == "__main__":
    main()
