import numpy as np # for arrays and matrix operations 
import pandas as pd # for creation of dataframe

class LinearRegression:
    def __init__(self, lr = 0.01, epochs = 2000):
        # Learning Rate (step size for gradient descent)
        self.lr = lr

        # Numbers of time we iterate our the full dataset
        self.epochs = epochs
    
    def fit(self, X, y):
        '''
        X: Feature Matrix of shape (n_samples, n_features)
        y: Target vector of shape (n_samples)
        '''
        X = np.array(X)
        y = np.array(y)

        # n = number of Samples (rows)
        # m = number of Features (columns)
        n, m = X.shape

        # Initialize weights vector with zeros
        # Shape: (m, )
        # One weight per feature
        self.w = np.zeros(m)

        # initialize bias (intercept term) as 0
        self.b = 0

        # Run Gradient Descent for given number of epochs
        for _ in range(self.epochs):
            # Predicted values using current weights and bias
            # y_pred = Xw + b
            # Shape: (n,)
            y_pred = X.dot(self.w) + self.b 

            # Compute gradient of loss w.r.t weights
            # dw = (1/n) * X^T(y_pred - y)
            # Shape: (m,)
            dw = (1/n) * X.T.dot(y_pred - y)

            # Compute gradient of loss w.r.t bias
            # db = (1/n) * np.sum(y_pred - y)
            # Shape: Scalar Value
            db = (1/n) * np.sum(y_pred - y)

            # Update weights using Gradient descent rule
            # w = w - learninr_rate * gradient
            self.w -= self.lr * dw

            # Update bias
            self.b -= self.lr * db
        return self
    
    def predict(self, X):
        # Returns predictions for given input X
        # Apply learned weights and bias
        # Shape: (n_samples, )
        X = np.array(X)
        return X.dot(self.w) + self.b

    def r2_score(self, X, y):
        y = np.array(y)
        y_pred = self.predict(X)

        ss_total = np.sum((y - np.mean(y)) ** 2)
        ss_residual = np.sum((y - y_pred) ** 2)

        return 1 - (ss_residual / ss_total)

# Data Generation
np.random.seed(1)
x = np.random.randint(1, 8, 50)                # Hours studied
noise = np.random.normal(0, 5, 50)             # Gaussian noise
y = 10 * x + 30 + noise                        # Marks depend on Hours

df = pd.DataFrame({
    'Hours' : x,
    'Marks' : y
})

# Simple Linear Regression
X = df[['Hours']]
y = df['Marks']

model = LinearRegression(lr = 0.01, epochs = 2000)
model.fit(X, y)

print(f'Learned Weight: {model.w[0]}')
print(f'Learned Bias: {model.b}')
print(f'R_2 Score: {model.r2_score(X, y)}')

new_X = [[8]]
res = np.clip(model.predict(new_X), 0, 100)

print(f"Predicted marks for {new_X[0][0]} is: {res[0]}")
print(model.w.shape)