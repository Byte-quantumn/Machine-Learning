import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Data Generation
np.random.seed(1)
x = np.random.randint(1, 8, 50)
noise = np.random.normal(0, 5, 50)
y = 10 * x + 30 + noise

df = pd.DataFrame({
    'Hours' : x,
    'Marks' : y
})

# Feature Matrix and Target
X = df[['Hours']]
y = df['Marks']

# Create Model
model = LinearRegression()

# Train Model
model.fit(X, y)

# Learned Parameters
print(f'Learned Weights: {model.coef_[0]}')
print(f'Learned Bias: {model.intercept_}')

# R2 Score
print(f'R2 Score: {model.score(X, y)}')

# Predict Marks
new_X = [[4]]
prediction = np.clip(model.predict(new_X), 0, 100)

print(f'Predicted Marks for {new_X[0][0]} hours is: {prediction[0]}')