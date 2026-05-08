import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

st.title("Visualisasi Data")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("StudentsPerformance.csv")

# =========================
# MEMBUAT MISSING VALUE 5%
# =========================
np.random.seed(42)

for col in ['math score', 'reading score', 'writing score']:
    df.loc[df.sample(frac=0.05).index, col] = np.nan

# =========================
# HEATMAP MISSING VALUE
# =========================
st.subheader("Heatmap Missing Value")

fig_missing, ax_missing = plt.subplots(figsize=(10,4))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap='viridis',
    ax=ax_missing
)

ax_missing.set_title("Persebaran Missing Value")

st.pyplot(fig_missing)

# =========================
# HISTOGRAM
# =========================
st.subheader("Histogram Nilai Matematika")

fig_hist = px.histogram(
    df,
    x='math score',
    nbins=20,
    title='Distribusi Nilai Matematika'
)

st.plotly_chart(fig_hist, use_container_width=True)

# =========================
# BOXPLOT
# =========================
st.subheader("Boxplot Nilai Berdasarkan Gender")

fig_box, ax_box = plt.subplots(figsize=(8,5))

sns.boxplot(
    data=df,
    x='gender',
    y='math score',
    ax=ax_box
)

ax_box.set_title("Perbandingan Nilai Matematika Berdasarkan Gender")

st.pyplot(fig_box)

# =========================
# HEATMAP KORELASI
# =========================
st.subheader("Heatmap Korelasi")

corr = df[['math score','reading score','writing score']].corr()

fig_corr, ax_corr = plt.subplots(figsize=(6,4))

sns.heatmap(
    corr,
    annot=True,
    cmap='Blues',
    ax=ax_corr
)

ax_corr.set_title("Korelasi Antar Variabel Numerik")

st.pyplot(fig_corr)

# =========================
# SCATTER PLOT
# =========================
st.subheader("Scatter Plot Reading Score vs Writing Score")

fig_scatter = px.scatter(
    df,
    x='reading score',
    y='writing score',
    color='gender',
    title='Hubungan Reading Score dan Writing Score'
)

st.plotly_chart(fig_scatter, use_container_width=True)