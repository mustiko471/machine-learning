import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

st.title("Machine Learning Modeling")


df = pd.read_csv("StudentsPerformance.csv")

# Encoding
le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('math score', axis=1)
y = df['math score']

# Standardisasi Data Numerik
scaler = StandardScaler()

X[['reading score', 'writing score']] = scaler.fit_transform(
    X[['reading score', 'writing score']]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

st.subheader("Hasil Evaluasi")

st.write(f"MAE : {mae:.2f}")
st.write(f"MSE : {mse:.2f}")
st.write(f"RMSE : {rmse:.2f}")
st.write(f"R2 Score : {r2:.2f}")

# Visualisasi Actual vs Prediction
st.subheader("Perbandingan Actual vs Prediction")

fig_compare, ax_compare = plt.subplots(figsize=(6,6))

ax_compare.scatter(y_test, predictions)
ax_compare.set_xlabel("Actual")
ax_compare.set_ylabel("Prediction")
ax_compare.set_title("Actual vs Prediction")

st.pyplot(fig_compare)

# Feature Importance
importance = model.feature_importances_
feature_names = X.columns

fig, ax = plt.subplots(figsize=(8,5))

ax.barh(feature_names, importance)

st.pyplot(fig)