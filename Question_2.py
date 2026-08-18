import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read and prepare data
df = pd.read_csv('A2Q2Data_train - A2Q2Data_train.csv', header=None)
data = df.iloc[:, 0:100]
target = df.iloc[:, 100]
n = df.shape[0]  # no.of data points
print(data.shape)

def square_loss_function(w, df):
    data = df.iloc[:, 0:100]
    target = df.iloc[:, 100]
    yi_pred = np.dot(data, w)
    return ((target - yi_pred) ** 2).sum()

def least_squares_solution(X, y):
    inv_matrix = np.linalg.inv(X.T @ X)  # Taking inverse.
    return inv_matrix @ X.T @ y

# Calculate determinant
print(np.linalg.det(data.T @ data))

# Calculate maximum likelihood weights
w_ML = least_squares_solution(data, target)

# Gradient descent functions
def compute_gradient(w, row, target):  # computing gradient for only one point i.e, differentiating (yi - yi_hat)^2
    yi_hat = np.dot(w, row)
    return -2 * row * (target - yi_hat)

def run_gradient_descent(w_prev, alpha, df):
    cnt = 0
    w_next = np.ones(100)
    data = df.iloc[:, 0:100]
    target = df.iloc[:, 100]
    norms = []
    while cnt < 200:
        gradient_vec = -2 * data.T.dot(target - data.dot(w_prev)) / n
        if np.linalg.norm(gradient_vec) <= 0.1:
            break
        w_next = w_prev - alpha * (gradient_vec)
        norms.append(np.linalg.norm(w_next - w_ML))
        mse = square_loss_function(w_next, df) * (1 / n)
        w_prev = w_next
        cnt += 1
    return (w_next, norms, cnt)

# Run gradient descent
w_prev = np.zeros(100)
mse = square_loss_function(w_prev, df) * (1 / n)
print(mse)
w_optimal, w_diff1, cnt = run_gradient_descent(w_prev, 0.03, df)

# Plot results
plt.plot(list(range(cnt)), w_diff1, marker='*', color='orange')
plt.title("L2_norm ( w_gradient_descent(t) - w_ML ) in each iteration")
plt.xlabel('iteration')
plt.ylabel('L2_norm')
plt.show()

# Stochastic gradient descent
def run_stochastic_gradient_descent(w_prev, alpha, df):
    w_next = np.ones(100)
    m = 100
    data = df.iloc[:, :100].values
    target = df.iloc[:, 100].values
    
    for i in range(m):
        row = data[i, :]
        gradient_vec = compute_gradient(w_prev, row, target[i])
        w_next = w_prev - alpha * (gradient_vec)
        mse = square_loss_function(w_next, df) * (1 / m)
        w_prev = w_next
    return w_next

# Run stochastic gradient descent
w_prev_stocastic = [0] * 100
w_stochastic = []

for i in range(0, df.shape[0], 100):
    w_next_stochastic = run_stochastic_gradient_descent(w_prev_stocastic, 0.025, df.iloc[i:i + 100, :])
    w_stochastic.append(w_next_stochastic)
    w_prev_stocastic = w_next_stochastic

w_diff2 = []
for i in range(100):
    w_diff2.append(np.linalg.norm(w_stochastic[i] - w_ML))

plt.plot(list(range(100)), w_diff2, marker='*', color='blue')
plt.title("L2_norm ( w_stochastic_gradient_descent(t) - w_ML ) after each batch")
plt.ylabel('L2_norm')
plt.xlabel('batch')
plt.show()

# Ridge regression with cross-validation
def run_grad_desc_ridge(w_prev, alpha, coeff, cv_df):
    cnt = 0
    w_next = np.ones(100)
    norms = []
    data = cv_df.iloc[:, :100].to_numpy()
    target = cv_df.iloc[:, 100].to_numpy()
    n = cv_df.shape[0]
    while cnt < 300:
        new_grad_vec = ((-2 / n) * data.T.dot(target - data.dot(w_prev))) + (2 * coeff * w_prev)
        if np.linalg.norm(new_grad_vec) <= 0.1:
            break
        w_next = w_prev - alpha * (new_grad_vec)
        norms.append(np.linalg.norm(w_next))
        mse = square_loss_function(w_next, cv_df) * (1 / n)
        w_prev = w_next
        cnt += 1
    return w_next

# Cross-validation for ridge regression
validation_sample_size = df.shape[0] // 5
error_cv = []
for coeff in np.arange(0, 10, 1):
    w_prev_cv = np.zeros(100)
    sum = 0
    for cv in range(0, 5):
        start_idx_cv = cv * validation_sample_size
        end_idx_cv = start_idx_cv + validation_sample_size
        cv_train = df[~df.index.isin(range(start_idx_cv, end_idx_cv + 1))]
        cv_validate = df[df.index.isin(range(start_idx_cv, end_idx_cv + 1))]
        w_train_cv = run_grad_desc_ridge(np.zeros(100), 0.01, coeff, cv_train)
        mse = square_loss_function(w_train_cv, cv_validate) * (1 / (validation_sample_size))
        sum += mse
    sum /= 5
    error_cv.append(sum)

# Plot cross-validation results
plt.scatter(x=np.arange(0, 9, 1), y=error_cv[:9])
plt.title('MSE vs lambda')
plt.xlabel('lambda')
plt.ylabel('MSE')
plt.show()

# Test with optimal lambda
lambda_opt = 0
n_features = df.shape[1] - 1
I = np.eye(n_features)
wR = np.linalg.inv(data.T @ data + lambda_opt * I) @ data.T @ target
test_df = pd.read_csv('A2Q2Data_test - A2Q2Data_test.csv')
mse_wR = square_loss_function(wR, test_df) * (1 / (test_df.shape[0]))
mse_wML = square_loss_function(w_ML, test_df) * (1 / (test_df.shape[0]))
print(mse_wR, mse_wML)