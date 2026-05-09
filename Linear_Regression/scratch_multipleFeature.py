# House Price Prediction model

# Generate Synthetic Data
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

np.random.seed(42)

n = 200

size = np.random.randint(500, 3000, n)
bedrooms = np.random.randint(1, 6, n)
age = np.random.randint(0, 30, n)

price = (
    3000 * bedrooms +
    150 * size -
    2000 * age +
    50000 +
    np.random.normal(0, 2000, n)
)

df = pd.DataFrame({
    "Size" : size,
    "Bedrooms" : bedrooms,
    "Age" : age,
    "Price" : price
})

# Split Data
X = df[["Size", "Bedrooms", "Age"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42
)

# Train Model
model = LinearRegression().fit(X_train, y_train)

# Inspect Learned Parameters
print(f"Weights: {model.coef_}")
print(f"Bias: {model.intercept_}")

# Make a Prediction
new_house = pd.DataFrame({
    'Size' : [2000],
    "Bedrooms" : [3],
    "Age" : [5]
})

predicted_price = model.predict(new_house)
print("Predicted Price:", predicted_price[0])