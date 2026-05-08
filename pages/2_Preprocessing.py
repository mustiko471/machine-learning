import streamlit as st
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import seaborn as sns
import matplotlib.pyplot as plt

st.title("Data Preprocessing")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("StudentsPerformance.csv")

# =========================
# DATASET AWAL
# =========================
st.subheader("Dataset Awal")
st.dataframe(df.head())

# =========================
# MEMBUAT MISSING VALUE 5%
# =========================
np.random.seed(42)

for col in ['math score', 'reading score', 'writing score']:
    df.loc[df.sample(frac=0.05).index, col] = np.nan

# =========================
# VISUALISASI MISSING VALUE
# =========================
st.subheader("Visualisasi Missing Value")

fig_missing, ax_missing = plt.subplots(figsize=(10,4))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap='viridis',
    ax=ax_missing
)

ax_missing.set_title("Heatmap Missing Value")

st.pyplot(fig_missing)

# =========================
# JUMLAH MISSING VALUE
# =========================
st.subheader("Jumlah Missing Value")

missing_count = df.isnull().sum()

st.write(missing_count)

total_missing = missing_count.sum()

st.write(f"Total Missing Value: {total_missing}")

# =========================
# DATA YANG MENGANDUNG MISSING VALUE
# =========================
st.subheader("Data yang Mengandung Missing Value")

missing_rows = df[df.isnull().any(axis=1)]

st.dataframe(missing_rows.head(20))

st.write(f"Total baris yang memiliki missing value: {missing_rows.shape[0]}")

# =========================
# GRAFIK JUMLAH MISSING VALUE
# =========================
st.subheader("Grafik Jumlah Missing Value")

fig_bar, ax_bar = plt.subplots(figsize=(8,4))

missing_count.plot(
    kind='bar',
    ax=ax_bar
)

ax_bar.set_title("Jumlah Missing Value per Kolom")
ax_bar.set_ylabel("Jumlah Missing Value")

st.pyplot(fig_bar)

# =========================
# MEAN IMPUTATION
# =========================
st.subheader("Proses Mean Imputation")

# Menampilkan nilai mean
mean_values = df[['math score','reading score','writing score']].mean()

st.write("Nilai Mean Setiap Kolom")

st.dataframe(
    mean_values.reset_index().rename(
        columns={
            'index': 'Kolom',
            0: 'Mean'
        }
    )
)

# Mean Imputer
mean_imputer = SimpleImputer(strategy='mean')

mean_df = df.copy()

mean_df[['math score','reading score','writing score']] = (
    mean_imputer.fit_transform(
        mean_df[['math score','reading score','writing score']]
    )
)

# Hasil Mean Imputation
st.write("Jumlah Missing Value Setelah Mean Imputation")

st.write(mean_df.isnull().sum())

# Visualisasi Mean Imputation
fig_mean, ax_mean = plt.subplots(figsize=(10,4))

sns.heatmap(
    mean_df.isnull(),
    cbar=False,
    cmap='viridis',
    ax=ax_mean
)

ax_mean.set_title("Missing Value Setelah Mean Imputation")

st.pyplot(fig_mean)

# =========================
# MEDIAN IMPUTATION
# =========================
st.subheader("Proses Median Imputation")

# Menampilkan nilai median
median_values = df[['math score','reading score','writing score']].median()

st.write("Nilai Median Setiap Kolom")

st.dataframe(
    median_values.reset_index().rename(
        columns={
            'index': 'Kolom',
            0: 'Median'
        }
    )
)

# Median Imputer
median_imputer = SimpleImputer(strategy='median')

median_df = df.copy()

median_df[['math score','reading score','writing score']] = (
    median_imputer.fit_transform(
        median_df[['math score','reading score','writing score']]
    )
)

# Hasil Median Imputation
st.write("Jumlah Missing Value Setelah Median Imputation")

st.write(median_df.isnull().sum())

# Visualisasi Median Imputation
fig_median, ax_median = plt.subplots(figsize=(10,4))

sns.heatmap(
    median_df.isnull(),
    cbar=False,
    cmap='viridis',
    ax=ax_median
)

ax_median.set_title("Missing Value Setelah Median Imputation")

st.pyplot(fig_median)

# =========================
# PERBANDINGAN IMPUTATION
# =========================
st.subheader("Perbandingan Mean dan Median Imputation")

comparison_df = pd.DataFrame({
    'Sebelum Imputasi': df.isnull().sum(),
    'Setelah Mean': mean_df.isnull().sum(),
    'Setelah Median': median_df.isnull().sum()
})

st.dataframe(comparison_df)

# =========================
# STATUS
# =========================
st.success("Missing Value berhasil ditangani")