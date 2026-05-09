# What is Basic Linear Regression?
# Basic (Simple) Linear Regression means:

# Predicting one output using one input

# Mathematically:

# 𝑦=𝑚𝑥+𝑏

# Where:

# x → input (feature)
# y → output (target)
# m → slope (how much y changes when x changes)
# b → intercept (y value when x = 0)

# Real-life intuition

# Example:
# x = hours studied
# y = marks scored

# Goal:
# Given hours studied → predict marks

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# numpy:
# Handles arrays & numerical operations
# ML models expect data in numerical array format

# pandas:
# Used for datasets (tables)
# Easy column handling

# matplotlib.pyplot:
# Used for visualization
# Helps us see the regression line

# sklearn.linear_model.LinearRegression:
# This is the actual Linear Regression model
# It calculates m and b for us

# Create Dataset

data = {
    'Hours': [1, 2, 3, 4, 5],
    'Marks': [35, 40, 50, 55, 65]
}

df = pd.DataFrame(data)

# Split Input & Output
X = df[['Hours']]   # MUST be 2D
y = df['Marks']     # 1D is fine

# Create & Train Model
model = LinearRegression()
model.fit(X, y)

# Finds best m (slope)
# Finds best b (intercept)
# Minimizes prediction error

# See the Equation
print("Slope (m):", model.coef_[0])
print("Intercept (b):", model.intercept_)

# This literally gives:
# y = mx + b

# Make Predictions
hours = [[6]]
prediction = model.predict(hours)
print("Predicted marks:", prediction[0])

# Visualizing
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.show()


