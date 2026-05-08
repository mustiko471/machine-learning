import streamlit as st
import pandas as pd

st.title("Dataset Overview")


df = pd.read_csv("StudentsPerformance.csv")

st.write("Jumlah Data:", df.shape)

st.dataframe(df.head())

st.subheader("Informasi Dataset")

st.write(df.describe())

st.subheader("Tipe Data")

st.write(df.dtypes)