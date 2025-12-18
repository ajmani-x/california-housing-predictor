import streamlit as st
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


data = fetch_california_housing()
X = data.data
y = data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

st.title("California Housing Price Predictor")


user_input = []
for i, feature in enumerate(feature_names):
    val = st.slider(f"{feature}", float(X[:, i].min()), float(X[:, i].max()), float(np.mean(X[:, i])))
    user_input.append(val)


if st.button("Predict Price"):
    input_array = np.array(user_input).reshape(1, -1)
    prediction = model.predict(input_array)
    st.success(f"Predicted House Price: ${prediction[0]*100000:.2f}")
