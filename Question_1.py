#!/usr/bin/env python
# coding: utf-8

# In[9]:


import csv
import matplotlib.pyplot as plt
import numpy as np
import random


# In[10]:


with open("A2Q1.csv", "r") as file:
    reader = csv.reader(file)
    data = [list(map(float, row)) for row in reader]  # convert each value to float


# In[11]:


X_transpose = np.array(data)
print(X_transpose)


# In[12]:


X_transpose.shape


# In[13]:


X = np.zeros((50, 400))  # this is not computation, it is just initialising the matrix with all zeros

for i in range(0,50):
    for j in range(0,400):
        X[i][j] = X_transpose[j][i]

print(X) 
X1 = X.copy()

X.shape  


# ### Question 1(i)

# In[14]:


def safe_log(x):
    return np.log(np.clip(x, 1e-12, 1 - 1e-12))


# In[15]:


def bernoulli_log_likelihood(X, mu_k, pi_k):

    n_samples, n_features = X.shape
    K = mu_k.shape[0]

    log_pxk = np.zeros((n_samples, K))

    for k in range(K):
        mu = mu_k[k]

        log_pxk[:, k] = (X @ safe_log(mu)) + ((1 - X) @ safe_log(1 - mu))   # log p(x_i | k) for all samples


    log_pxk += safe_log(pi_k)[None, :]    # Add log mixing weights

    # Compute log-sum-exp across components 
    max_log = np.max(log_pxk, axis=1, keepdims=True)
    ll_per_sample = max_log.squeeze() + safe_log(np.sum(np.exp(log_pxk - max_log), axis=1))
    return ll_per_sample, log_pxk


# In[16]:


def em_bernoulli_mixture(X, K=4, max_iter=100, tol=1e-6, seed=None):

    n_samples, n_features = X.shape
    rng = np.random.default_rng(seed)

    # Initialize parameters 
    pi_k = rng.dirichlet(np.ones(K))                       # mixing weights
    mu_k = rng.uniform(0.25, 0.75, size=(K, n_features))   # feature means
    ll_hist = []

    for iteration in range(max_iter):

        #  E-step 
        # Compute posterior probabilities
        ll_i, log_pxk = bernoulli_log_likelihood(X, mu_k, pi_k)
        log_r_ik = log_pxk - ll_i[:, None]  # log responsibilities
        r_ik = np.exp(log_r_ik)             # responsibilities matrix (n_samples, K)

        # M-step
        Nk = r_ik.sum(axis=0)               # effective cluster weights (K,)
        pi_k = Nk / n_samples               # updated mixing weights
        mu_k = (r_ik.T @ X) / (Nk[:, None] + 1e-12)  # updated Bernoulli means
        mu_k = np.clip(mu_k, 1e-9, 1 - 1e-9)         # avoid exact 0 or 1

        # Log-likelihood 
        total_ll = ll_i.sum()
        ll_hist.append(total_ll)

        # Convergence check 
        if iteration > 0 and abs(ll_hist[-1] - ll_hist[-2]) < tol * abs(ll_hist[-2]):
            break

    return pi_k, mu_k, np.array(ll_hist)


# In[17]:


# Parameters
K = 4
max_iter = 100
n_inits = 100

# To store log-likelihoods across all random initializations
all_log_likelihoods = np.zeros((n_inits, max_iter))

print("Running EM for K=4 with 100 random initializations.")

for init in range(n_inits):
    pi_k, mu_k, ll_hist = em_bernoulli_mixture(X_transpose, K=K, max_iter=max_iter, seed=init)
    n_iters = len(ll_hist)

    # Pad with last value for consistent length
    if n_iters < max_iter:
        ll_hist = np.concatenate([ll_hist, np.full(max_iter - n_iters, ll_hist[-1])])
    all_log_likelihoods[init] = ll_hist

    if (init + 1) % 10 == 0:
        print(f"  Completed {init + 1}/{n_inits} runs")

avg_ll = all_log_likelihoods.mean(axis=0)
std_ll = all_log_likelihoods.std(axis=0)

iterations = np.arange(1, max_iter + 1)

plt.figure(figsize=(8, 5))
plt.plot(iterations, avg_ll, label="Average Log-Likelihood")
plt.fill_between(iterations, avg_ll - std_ll, avg_ll + std_ll, alpha=0.2, label="±1 std")
plt.xlabel("Iteration")
plt.ylabel("Total Log-Likelihood")
plt.title("EM for Bernoulli Mixture (K=4) — Averaged over 100 random initializations")
plt.grid(True)
plt.legend()
plt.show()

print("Average final log-likelihood:", avg_ll[-1])


# ### Question 1(ii)

# In[18]:


def gaussian_pdf(x, mu, Sigma):
    d = x.shape[1]
    diff = x - mu
    inv_Sigma = np.linalg.inv(Sigma)
    det_Sigma = np.linalg.det(Sigma)
    norm_const = 1.0 / np.sqrt((2 * np.pi)**d * det_Sigma)
    exponent = -0.5 * np.sum(diff @ inv_Sigma * diff, axis=1)
    return norm_const * np.exp(exponent)


# In[19]:


def em_gmm(X, K=4, max_iter=100, tol=1e-6, seed=None):
    n_samples, n_features = X.shape
    rng = np.random.default_rng(seed)

    # Initialize parameters 
    pi_k = rng.dirichlet(np.ones(K))
    mu_k = X[rng.choice(n_samples, K, replace=False)]
    Sigma_k = np.array([np.cov(X.T) + 1e-6*np.eye(n_features) for _ in range(K)])  # small regularization
    ll_hist = []

    for iteration in range(max_iter):
        # E-step 
        r_ik = np.zeros((n_samples, K))
        for k in range(K):
            r_ik[:, k] = pi_k[k] * gaussian_pdf(X, mu_k[k], Sigma_k[k])
        r_ik = r_ik / (r_ik.sum(axis=1, keepdims=True) + 1e-12)

        # M-step
        N_k = r_ik.sum(axis=0)
        pi_k = N_k / n_samples
        mu_k = (r_ik.T @ X) / N_k[:, None]
        for k in range(K):
            diff = X - mu_k[k]
            Sigma_k[k] = (r_ik[:, k][:, None] * diff).T @ diff / N_k[k]
            Sigma_k[k] += 1e-6 * np.eye(n_features)  # regularization

        # Log-likelihood
        ll = 0
        for i in range(n_samples):
            tmp = sum([pi_k[k] * gaussian_pdf(X[i:i+1], mu_k[k], Sigma_k[k])[0] for k in range(K)])
            ll += np.log(tmp + 1e-12)
        ll_hist.append(ll)

        if iteration > 0 and abs(ll_hist[-1] - ll_hist[-2]) < tol * abs(ll_hist[-2]):
            break

    return pi_k, mu_k, Sigma_k, np.array(ll_hist)


# In[20]:


X_gmm = X.T  # shape = (400, 50)

K = 4
max_iter = 100
n_inits = 100

all_lls_gmm = np.zeros((n_inits, max_iter))

print("Running GMM EM for 100 random initializations.")

for init in range(n_inits):
    pi_k, mu_k, Sigma_k, ll_hist = em_gmm(X_gmm, K=K, max_iter=max_iter, seed=init)
    n_iters = len(ll_hist)
    if n_iters < max_iter:
        ll_hist = np.concatenate([ll_hist, np.full(max_iter - n_iters, ll_hist[-1])])
    all_lls_gmm[init] = ll_hist
    if (init + 1) % 10 == 0:
        print(f"  Completed {init + 1}/100 runs")

# Plot average log-likelihood
avg_ll_gmm = all_lls_gmm.mean(axis=0)
std_ll_gmm = all_lls_gmm.std(axis=0)
iterations = np.arange(1, max_iter + 1)

plt.figure(figsize=(8,5))
plt.plot(iterations, avg_ll_gmm, label="GMM Avg Log-Likelihood")
plt.fill_between(iterations, avg_ll_gmm - std_ll_gmm, avg_ll_gmm + std_ll_gmm, alpha=0.2, label="±1 std")
plt.xlabel("Iteration")
plt.ylabel("Total Log-Likelihood")
plt.title("EM for Gaussian Mixture (K=4) — Averaged over 100 random initializations")
plt.grid(True)
plt.legend()
plt.show()

print("Average final log-likelihood (GMM):", avg_ll_gmm[-1])


# ### Question1(iii)

# In[21]:


def calculate_distance(x, y):
    return np.sum((x - y) ** 2)


# In[22]:


def calculate_means(X, Z, K):
    d, n = X.shape
    mue = np.zeros((K, d))
    counts = np.zeros(K)
    for i in range(n):
        k = Z[i]
        mue[k] += X[:, i]
        counts[k] += 1
    for k in range(K):
        if counts[k] > 0:
            mue[k] /= counts[k]
    return mue


# In[23]:


def reassignment(X, Z, mue):
    d, n = X.shape
    changed = False
    for i in range(n):
        distances = [calculate_distance(X[:, i], mue[k]) for k in range(len(mue))]
        new_cluster = np.argmin(distances)
        if new_cluster != Z[i]:
            Z[i] = new_cluster
            changed = True
    return Z, changed


# In[24]:


def calculate_error(X, Z, mue):
    d, n = X.shape
    error = 0
    for i in range(n):
        error += calculate_distance(X[:, i], mue[Z[i]])
    return error


# In[25]:


def k_means(X, K=4, max_iter=1000):
    n_points = X.shape[1]
    # Initialize Z randomly
    Z = [i % K for i in range(n_points)]
    random.shuffle(Z)
    errors = []

    for iteration in range(max_iter):
        # Update centroids
        mue = calculate_means(X, Z, K)
        # Calculate current error
        error = calculate_error(X, Z, mue)
        errors.append(error)
        # Reassign clusters
        Z, changed = reassignment(X, Z, mue)
        if not changed:
            break

    return np.array(Z), mue, errors


# In[26]:


K = 4
Z, mue, errors = k_means(X, K=K, max_iter= 1000)

plt.figure(figsize=(6,4))
plt.plot(range(len(errors)), errors, marker='o')
plt.xlabel("Iteration")
plt.ylabel("K-Means Objective (Sum of Squared Distances)")
plt.title("K-Means Objective vs Iteration (K=4)")
plt.grid(True)
plt.show()


# In[ ]:




