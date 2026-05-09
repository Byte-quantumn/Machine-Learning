import numpy as np
import matplotlib.pyplot as plt

# y = mx + b

x = np.array([1, 2, 3, 4, 5]) # No. of hours studied
y = np.array([35, 40, 50, 55, 65]) # Marks Scored

X_mean = np.mean(x)
Y_mean = np.mean(y)

m = np.sum((x - X_mean) * (y - Y_mean)) / np.sum((x - X_mean) ** 2)
b = Y_mean - m * X_mean

print(f"Slope: {m}")
print(f'Intercept: {b}')

def predict(x):
    return m * x + b

prediction = predict(6)
print(f"Predicted marks for 6 hours: {prediction}")

# Predict for multiple values
X_new = np.array([6, 7, 8])
y_pred = predict(X_new)
print("Predictions for [6, 7, 8] hours:", y_pred)

plt.scatter(np.append(x, X_new), np.append(y, y_pred), color = 'red', label = 'Actual Data')
plt.plot(np.append(x, X_new), predict(np.append(x, X_new)))
plt.xlabel('Hours')
plt.ylabel('Score')
plt.title('Manual Linear Regression (y = mx + c)')
plt.legend()
plt.grid(True)
plt.show()