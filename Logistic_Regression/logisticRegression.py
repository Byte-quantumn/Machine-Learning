import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from sklearn.datasets import make_classification

# 1. Generate binary classification data
np.random.seed(42)   
X, y = make_classification(
    n_samples = 100, # You are generating 100 observations
    n_features = 1, # Total number of features (columns in X)
    n_redundant = 0, # How many features are useless copies, no redundant junk
    n_informative = 1, # How many features actually matter, Out of n_features = 1, 1 feature truly affects the label
    n_clusters_per_class = 1 # How many clusters each class has
)

# Add bias term
X_b = np.c_[np.ones((X.shape[0], 1)), X] # shape (100, 2)

# 2. igmoid Function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 3. Binary cross-entropy loss
def compute_loss(y_true, y_pred):
    epsilon = 1e-8
    return -np.mean(y_true * np.log(y_pred + epsilon) + (1 - y_true) * np.log(1 - y_pred + epsilon))

# 4. Hyperparameters
learning_rate = 0.1
n_epochs = 200

# 5. Initialize parameters
theta = np.random.randn(2)

# 6. Loss History
loss_history = []

# 7. Gradient Descent
for epoch in range(n_epochs):
    z = X_b.dot(theta)
    y_pred = sigmoid(z)
    loss = compute_loss(y, y_pred)

    error = y_pred - y
    gradients = X_b.T.dot(error) / len(X)
    theta -= learning_rate * gradients

    loss_history.append(loss)

# F1 score = harmonic mean of Precision and Recall
# F1 = 2 ⋅ (Precision  ⋅ Recall / Precision + Recall​)
# How good is the model at finding the positive class without raising too many false alarms?
y_pred_class = (y_pred >= 0.5).astype(int)
f1 = f1_score(y, y_pred_class)
print(f'f1 Score: {f1}')

# 8. Plotting

# ---- Plot 1: Logistic Regression Fit ----
fig, (ax_data, ax_loss) = plt.subplots(1, 2, figsize = (10, 4))

colors = ['red' if label == 0 else 'blue' for label in y]
ax_data.scatter(X, y, c = colors)

x_vals = np.linspace(X.min(), X.max(), 200)
x_input = np.c_[np.ones((len(x_vals), 1)), x_vals.reshape(-1, 1)]
y_vals = sigmoid(x_input.dot(theta)) # 200 predicted probabilities, values in range (0, 1). This forms the logistic curve.
ax_data.plot(x_vals, y_vals, 'k--', linewidth=2)
ax_data.set_xlabel('X')
ax_data.set_ylabel('Probability')
ax_data.set_title('Final Logistic Regression Fit')
ax_data.set_ylim(-0.1, 1.1) # Sigmoid outputs are in [0, 1], Slight padding (-0.1 to 1.1) avoids clipping, Makes visualization cleaner

# ---- Plot 2: Loss vs Epochs ----
ax_loss.plot(loss_history, linewidth=2)
ax_loss.set_xlabel('Epoch')
ax_loss.set_ylabel('Binary Cross-Entropy Loss')
ax_loss.set_title('Loss Reduction Over Epochs')

plt.tight_layout()
plt.show()