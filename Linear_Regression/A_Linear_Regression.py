import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Data Generation
np.random.seed(1)
x = np.random.randint(1, 8, 50)                # Hours studied
noise = np.random.normal(0, 5, 50)             # Gaussian noise
y = 10 * x + 30 + noise                        # Marks depend on Hours

# Gaussian noise simulates real-world randomness without destroying the true relationship in data.

df = pd.DataFrame({
    'Hours' : x,
    'Marks' : y
})

# Simple Linear Regression
X_simple = df[['Hours']]
y_simple = df['Marks']

X_train_s, X_test_s, Y_train_s, Y_test_s = train_test_split(X_simple, y_simple, test_size = 0.2, random_state = 1)
model_simple = LinearRegression()
model_simple.fit(X_train_s, Y_train_s)
y_predict_s = model_simple.predict(X_test_s)

hours = float(input("Enter number of hours studied: "))
predicted_marks = model_simple.predict(pd.DataFrame([[hours]], columns = ['Hours']))
predicted_marks = np.clip(predicted_marks, 0, 100)
print(f"Predicted marks: {predicted_marks[0]:.2f}")


plt.scatter(X_train_s, Y_train_s, label = 'Training Data')
plt.plot(X_train_s, model_simple.predict(X_train_s), label="Regression Line")
plt.xlabel('Hours -->')
plt.ylabel('Marks -->')
plt.grid(True)
plt.legend()
plt.show()