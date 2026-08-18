# In[ ]:
import numpy as np

# In[ ]:
col1 = []
col2 = []
X= []
with open("dataset1-assignment1 - Sheet1.csv", "r") as f:
    for line in f:
        xi = []
        values = line.strip().split(",")  # split by comma
        xi.append(float(values[0]))
        xi.append(float(values[1]))
        X.append(xi)

# In[ ]:
X = np.array(X)

# In[ ]:
X.shape

# In[ ]:
X

# In[ ]:
#calculating the mean of both the columns
sum1 = 0
sum2= 0 
for i in range(0, X.shape[0]):
    sum1 += X[i][0]
    sum2 += X[i][1]
col1_mean = sum1/X.shape[0]
col2_mean = sum2/X.shape[0]
print(col1_mean)
print(col2_mean)


# In[ ]:
X1 = X[:].copy()

# In[ ]:
#mean centering the data
for i in range(1000):
    X[i][0] = X[i][0] - col1_mean
    X[i][1] = X[i][1] - col2_mean

# In[ ]:
X

# In[ ]:
def transpose_data(X):
    ans = []
    for j in range(len(X[0])):
        row = []
        for i in range(len(X)):
            row.append(X[i][j])
        ans.append(row)
    return np.array(ans)

# In[ ]:
transpose_data(X)

# In[ ]:
#computing the covariance matrix
#data is present in row wise fashion the covariance matrix will be X^T X, which is 2x2 matrix

cov_matrix1 = np.zeros((2,2)) #initializing a 2x2 matrix with all zeros.(This is not computation, just declaration)

matrix1 = transpose_data(X)
matrix2 = X
n = 0
for i in range(matrix1.shape[0]):
    for k in range(matrix2.shape[1]):
        sum = 0
        for j in range(matrix1.shape[1]):
            sum += matrix1[i][j] * matrix2[j][k]
        n+=1
        print(n)
        col = (n+1)%2
        row = (n)//3
        cov_matrix1[row][col] = sum/1000

cov_matrix1

# In[ ]:
#computing the eigen values and eigen vectors of covariance matrix
eigen_val, eigen_vec = np.linalg.eig(cov_matrix1)

# In[ ]:
transpose_data(eigen_vec)

# In[ ]:
eigen_vec

# In[ ]:
eigen_vec[-1]

# In[ ]:
(0.8637605/ (1.62913403 + 0.8637605))

# In[ ]:
import matplotlib.pyplot as plt

# In[ ]:
plt.figure(figsize=(5,4))
plt.scatter(transpose_data(X)[0], transpose_data(X)[1])
plt.xlabel("X axis")
plt.ylabel("Y axis")
plt.title("Data")

# In[ ]:
#exploring gaussian kernel

# exp(-(x1-x2)^T (x1-X2) / (2 * sigma^2))

# entry_K(i,j) = K(xi, xj) 
                # - 1/n (sum(K(xi, xl)) with respect to l) 
                # - 1/n(sum(K(xj, xl)) with respect to l)
                # + 1/(n^2) double summation(K(xl, xl'))


# In[ ]:
def compute_dot_product(xi, xj):
    #xi and xj are in the form of row vectors
    ans = 0
    for i in range(len(xi)):
        ans += xi[i]*xj[i]
    return ans
lengths_matrix = np.zeros((1000, 1000)) #represents (xi-xj)^T (xi-xj), i.e, distance(xi, xj)^2, this term is needed in gaussian kernel
for i in range(1000):
    for j in range(1000):
        res = compute_dot_product(X1[i] - X1[j], X1[i] - X1[j])
        lengths_matrix[i][j] = res

# In[ ]:
compute_dot_product([1,2],[3,4])

# In[ ]:
lengths_matrix #an index (i,j) in this matrix contains (xi-xj)^T (xi-xj)  xi is ith data point

# In[ ]:
#polynomial kernel of degree p

def polynomial_kernel(xi, xj, p):
    res = compute_dot_product(xi, xj)
    ans = (res+1)**p
    return ans

# In[ ]:
#polynomial kernel matrix
for p in range(1,10):
    polynomial_kernel_matrix = np.zeros((1000, 1000))
    val4 = 0 #fourth term in kernel entry formula (This is a constant term).
    for i in range(1000):
        for j in range(1000):
            val4 += polynomial_kernel(X1[i], X1[j], p)
    val4 = val4/(1000**2)

    val2 = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
    for i in range(1000):
        for l in range(1000):
            val2[i] += polynomial_kernel(X1[i], X1[l], p)
        val2[i] = val2[i]/1000

    for i in range(1000):
        for j in range(1000):
            val1 = polynomial_kernel(X1[i], X1[j], p) # first term in kernel entry formula
            polynomial_kernel_matrix[i][j] = val1 - val2[i] - val2[j] + val4
    polynomial_kernel_eigen_val, polynomial_kernel_eigen_vec = np.linalg.eigh(polynomial_kernel_matrix)
    polynomial_pc1_eigen_value = polynomial_kernel_eigen_val[-1]
    polynomial_pc2_eigen_value = polynomial_kernel_eigen_val[-2]
    print(f"fraction of variance PC1 : {polynomial_pc1_eigen_value/polynomial_kernel_eigen_val.sum()}, fraction of variance PC2 : {polynomial_pc2_eigen_value/polynomial_kernel_eigen_val.sum()} ,degree : {p}")

# In[ ]:
polynomial_kernel_matrix = np.zeros((1000, 1000))
val4 = 0 #fourth term in kernel entry formula (This is a constant term).
p=1
for i in range(1000):
    for j in range(1000):
        val4 += polynomial_kernel(X1[i], X1[j], p)
val4 = val4/(1000**2)

val2 = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
for i in range(1000):
    for l in range(1000):
        val2[i] += polynomial_kernel(X1[i], X1[l], p)
    val2[i] = val2[i]/1000

for i in range(1000):
    for j in range(1000):
        val1 = polynomial_kernel(X1[i], X1[j], p) # first term in kernel entry formula
        polynomial_kernel_matrix[i][j] = val1 - val2[i] - val2[j] + val4

# In[ ]:
polynomial_kernel_matrix

# In[ ]:
polynomial_kernel_eigen_val, polynomial_kernel_eigen_vec = np.linalg.eigh(polynomial_kernel_matrix)

# In[ ]:
polynomial_kernel_eigen_vec = transpose_data(polynomial_kernel_eigen_vec)

# In[ ]:
polynomial_kernel_eigen_val

# In[ ]:
# proxies for datapoints
polynomial_pc1_eigen_value = polynomial_kernel_eigen_val[-1]
polynomial_pc2_eigen_value = polynomial_kernel_eigen_val[-2]

polynomial_kernel_vec1 = polynomial_kernel_eigen_vec[-1] #row vector
polynomial_kernel_vec2 = polynomial_kernel_eigen_vec[-2]

polynomial_kernel_alpha1 = polynomial_kernel_vec1/(polynomial_pc1_eigen_value**0.5)
polynomial_kernel_alpha2 = polynomial_kernel_vec2/(polynomial_pc2_eigen_value**0.5)
polynomial_kernel_pc1_proxies = []
polynomial_kernel_pc2_proxies = []
for i in range(1000):
    sum1 = 0
    sum2 = 0
    for j in range(1000):
        sum1 += polynomial_kernel_alpha1[j]*polynomial_kernel(X1[i], X1[j], p)
        sum2 += polynomial_kernel_alpha2[j]*polynomial_kernel(X1[i], X1[j], p)
    polynomial_kernel_pc1_proxies.append(sum1)
    polynomial_kernel_pc2_proxies.append(sum2)


# In[ ]:
polynomial_pc1_eigen_value/(polynomial_kernel_eigen_val.sum())*100 #variance explained by PC1

# In[ ]:
polynomial_pc2_eigen_value/(polynomial_kernel_eigen_val.sum())*100 #variance explained by PC2

# In[ ]:
plt.figure(figsize=(5,4))
plt.scatter(x=polynomial_kernel_pc2_proxies, y=polynomial_kernel_pc1_proxies, alpha=0.5, label="p=1")
plt.title("PC1, PC2 proxies for polynomial kernel")
plt.xlabel("PC2 proxies")
plt.ylabel("PC1 proxies")
plt.legend()
plt.show()

# In[ ]:
polynomial_degree2_kernel_matrix = np.zeros((1000, 1000))
val4 = 0 #fourth term in kernel entry formula (This is a constant term).
p=2
for i in range(1000):
    for j in range(1000):
        val4 += polynomial_kernel(X1[i], X1[j], p)
val4 = val4/(1000**2)

val2 = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
for i in range(1000):
    for l in range(1000):
        val2[i] += polynomial_kernel(X1[i], X1[l], p)
    val2[i] = val2[i]/1000

for i in range(1000):
    for j in range(1000):
        val1 = polynomial_kernel(X1[i], X1[j], p) # first term in kernel entry formula
        polynomial_degree2_kernel_matrix[i][j] = val1 - val2[i] - val2[j] + val4

# In[ ]:
polynomial_degree2_kernel_eigen_val, polynomial_degree2_kernel_eigen_vec = np.linalg.eigh(polynomial_degree2_kernel_matrix)

# In[ ]:
polynomial_degree2_kernel_eigen_vec = transpose_data(polynomial_degree2_kernel_eigen_vec)

# In[ ]:
# proxies for datapoints
polynomial_degree2_pc1_eigen_value = polynomial_degree2_kernel_eigen_val[-1]
polynomial_degree2_pc2_eigen_value = polynomial_degree2_kernel_eigen_val[-2]

polynomial_degree2_kernel_vec1 = polynomial_degree2_kernel_eigen_vec[-1] #row vector
polynomial_degree2_kernel_vec2 = polynomial_degree2_kernel_eigen_vec[-2]

polynomial_degree2_kernel_alpha1 = polynomial_degree2_kernel_vec1/(polynomial_degree2_pc1_eigen_value**0.5)
polynomial_degree2_kernel_alpha2 = polynomial_degree2_kernel_vec2/(polynomial_degree2_pc2_eigen_value**0.5)
polynomial_degree2_kernel_pc1_proxies = []
polynomial_degree2_kernel_pc2_proxies = []
for i in range(1000):
    sum1 = 0
    sum2 = 0
    for j in range(1000):
        sum1 += polynomial_degree2_kernel_alpha1[j]*polynomial_kernel(X1[i], X1[j], p)
        sum2 += polynomial_degree2_kernel_alpha2[j]*polynomial_kernel(X1[i], X1[j], p)
    polynomial_degree2_kernel_pc1_proxies.append(sum1)
    polynomial_degree2_kernel_pc2_proxies.append(sum2)

# In[ ]:
polynomial_degree2_pc1_eigen_value/(polynomial_degree2_kernel_eigen_val.sum())*100 #variance explained by PC1

# In[ ]:
polynomial_degree2_pc2_eigen_value/(polynomial_degree2_kernel_eigen_val.sum())*100 #variance explained by PC2

# In[ ]:
plt.figure(figsize=(5,4))
plt.scatter(y=polynomial_degree2_kernel_pc2_proxies, x=polynomial_degree2_kernel_pc1_proxies, alpha=0.5, label="p=2")
plt.title("PC1, PC2 proxies for polynomial kernel")
plt.xlabel("PC2 proxies")
plt.ylabel("PC1 proxies")
plt.legend()
plt.show()

# In[ ]:
import math #importing math for calculating power of euler number.

def gaussian_kernel(i, j, sigma):
    val = lengths_matrix[i][j]
    val = val/(2*sigma**2)
    return math.exp(-1*val)

# In[ ]:
values = list(range(1,10))
for sigma in values:
    gaussian_kernel_matrix = np.zeros((1000, 1000))
    val4_guassian = 0 #fourth term in kernel entry formula (This is a constant term).
    for i in range(1000):
        for j in range(1000):
            val4_guassian += gaussian_kernel(i, j, sigma)
    val4_guassian = val4_guassian/(1000**2)

    val2_gaussian = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
    for i in range(1000):
        for l in range(1000):
            val2_gaussian[i] += gaussian_kernel(i, l, sigma)
        val2_gaussian[i] = val2_gaussian[i]/1000

    for i in range(1000): 
        for j in range(1000):
            val1 = gaussian_kernel(i, j, sigma) # first term in kernel entry formula
            gaussian_kernel_matrix[i][j] = val1 - val2_gaussian[i] - val2_gaussian[j] + val4_guassian
    gaussian_eigen_val, gaussian_eigen_vec = np.linalg.eigh(gaussian_kernel_matrix)
    gaussian_pc1_eigen_value = gaussian_eigen_val[-1]
    gaussian_pc2_eigen_value = gaussian_eigen_val[-2]
    print(f"fraction of variance PC1 : {gaussian_pc1_eigen_value/gaussian_eigen_val.sum()}, fraction of variance PC2 : {gaussian_pc2_eigen_value/gaussian_eigen_val.sum()}, sigma : {sigma}")
# cell output : %PC1 variance/100       %PC2 variance/100      sigma

# In[ ]:
gaussian_kernel_matrix = np.zeros((1000, 1000))
sigma_opt = 7
val4_guassian = 0 #fourth term in kernel entry formula (This is a constant term).
for i in range(1000):
    for j in range(1000):
        val4_guassian += gaussian_kernel(i, j, sigma_opt)
val4_guassian = val4_guassian/(1000**2)

val2_gaussian = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
for i in range(1000):
    for l in range(1000):
        val2_gaussian[i] += gaussian_kernel(i, l, sigma_opt)
    val2_gaussian[i] = val2_gaussian[i]/1000

for i in range(1000): 
    for j in range(1000):
        val1 = gaussian_kernel(i, j, sigma_opt) # first term in kernel entry formula
        gaussian_kernel_matrix[i][j] = val1 - val2_gaussian[i] - val2_gaussian[j] + val4_guassian

# In[ ]:
gaussian_eigen_val, gaussian_eigen_vec = np.linalg.eigh(gaussian_kernel_matrix)

# In[ ]:
gaussian_eigen_vec = transpose_data(gaussian_eigen_vec)

# In[ ]:
gaussian_eigen_val

# In[ ]:
gaussian_pc1_eigen_value = gaussian_eigen_val[-1]
gaussian_pc2_eigen_value = gaussian_eigen_val[-2]

# In[ ]:
sum = gaussian_eigen_val.sum()
sum

# In[ ]:
gaussian_pc1_eigen_value/sum

# In[ ]:
gaussian_pc2_eigen_value/sum

# In[ ]:
# proxies of datapoints using gaussian kernel

gaussian_kernel_vec1 = gaussian_eigen_vec[-1] #row vector
gaussian_kernel_vec2 = gaussian_eigen_vec[-2]

gaussian_kernel_alpha1 = gaussian_kernel_vec1/(gaussian_pc1_eigen_value**0.5)
gaussian_kernel_alpha2 = gaussian_kernel_vec2/(gaussian_pc2_eigen_value**0.5)
gaussian_kernel_pc1_proxies = []
gaussian_kernel_pc2_proxies = []
for i in range(1000):
    sum1 = 0
    sum2 = 0
    for j in range(1000):
        sum1 += gaussian_kernel_alpha1[j]*gaussian_kernel(i, j, sigma_opt)
        sum2 += gaussian_kernel_alpha2[j]*gaussian_kernel(i, j, sigma_opt)
    gaussian_kernel_pc1_proxies.append(sum1)
    gaussian_kernel_pc2_proxies.append(sum2)


# In[ ]:
plt.figure(figsize=(5,4))
plt.title("PC1, PC2 proxies of the original data")
plt.scatter(x=gaussian_kernel_pc1_proxies, y=gaussian_kernel_pc2_proxies, label="sigma = 7", alpha=0.5)
plt.xlabel("PC1 proxies")
plt.ylabel("PC2 proxies")
plt.legend()
plt.show()

# In[ ]:
gaussian_kernel_matrix = np.zeros((1000, 1000))
sigma_opt = 10
val4_guassian = 0 #fourth term in kernel entry formula (This is a constant term).
for i in range(1000):
    for j in range(1000):
        val4_guassian += gaussian_kernel(i, j, sigma_opt)
val4_guassian = val4_guassian/(1000**2)

val2_gaussian = np.zeros(1000) # numpy array containing second term of every datapoint's kernel entry formula, initially all are zeros.
for i in range(1000):
    for l in range(1000):
        val2_gaussian[i] += gaussian_kernel(i, l, sigma_opt)
    val2_gaussian[i] = val2_gaussian[i]/1000

for i in range(1000): 
    for j in range(1000):
        val1 = gaussian_kernel(i, j, sigma_opt) # first term in kernel entry formula
        gaussian_kernel_matrix[i][j] = val1 - val2_gaussian[i] - val2_gaussian[j] + val4_guassian

# In[ ]:
gaussian_eigen_val_2, gaussian_eigen_vec_2 = np.linalg.eigh(gaussian_kernel_matrix)

# In[ ]:
gaussian_sigma2_pc1_eigen_value = gaussian_eigen_val_2[-1]
gaussian_sigma2_pc2_eigen_value = gaussian_eigen_val_2[-2]

# In[ ]:
gaussian_sigma2_pc1_eigen_value/(gaussian_eigen_val_2.sum())

# In[ ]:
# proxies of datapoints using gaussian kernel

gaussian_kernel_vec1 = gaussian_eigen_vec[-1] #row vector
gaussian_kernel_vec2 = gaussian_eigen_vec[-2]

gaussian_kernel_alpha1 = gaussian_kernel_vec1/(gaussian_pc1_eigen_value**0.5)
gaussian_kernel_alpha2 = gaussian_kernel_vec2/(gaussian_pc2_eigen_value**0.5)
gaussian_kernel_pc1_proxies = []
gaussian_kernel_pc2_proxies = []
for i in range(1000):
    sum1 = 0
    sum2 = 0
    for j in range(1000):
        sum1 += gaussian_kernel_alpha1[j]*gaussian_kernel(i, j, sigma_opt)
        sum2 += gaussian_kernel_alpha2[j]*gaussian_kernel(i, j, sigma_opt)
    gaussian_kernel_pc1_proxies.append(sum1)
    gaussian_kernel_pc2_proxies.append(sum2)

# In[ ]:
plt.figure(figsize=(5,4))
plt.title("PC1, PC2 proxies of the original data")
plt.scatter(x=gaussian_kernel_pc1_proxies, y=gaussian_kernel_pc2_proxies, label="sigma = 10", alpha=0.5)
plt.xlabel("PC1 proxies")
plt.ylabel("PC2 proxies")
plt.legend()
plt.show()