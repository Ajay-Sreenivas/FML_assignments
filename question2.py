# In[ ]:
import numpy as np
import matplotlib.pyplot as plt
import random

# In[ ]:
col1 = []
col2 = []
X= []
with open("Dataset2-Assignment 1 - Dataset.csv", "r") as f:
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
plt.title("Data")
plt.scatter(x = X.T[0], y=X.T[1])
plt.xlabel("X-axis")
plt.ylabel("Y-axis")

# In[ ]:
def compute_dot_product(xi, xj):
    #xi and xj are in the form of row vectors
    ans = 0
    for i in range(len(xi)):
        ans += xi[i]*xj[i]
    return ans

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
# compute mean
def compute_means(clusters, labels, X):
    means = []
    for k in clusters:
        pts = X[np.array(labels) == k]
        if len(pts) == 0:
            # handle empty cluster → pick a random point
            rand_idx = np.random.randint(len(X))
            means.append(X[rand_idx])  # this is a [x, y] pair
        else:
            means.append(np.mean(pts, axis=0))  # average over rows
    return np.array(means)   # shape (len(clusters), d)
    

# In[ ]:
def point_to_cluster_dist(xi, mean_cluster_i):
    sum = 0
    for i in range(len(xi)):
        sum+=(xi[i]-mean_cluster_i[i])**2
    return sum

# In[ ]:
# Llyods algo with k=4
clusters = [0,1,2,3]
n_points = 1000
random.seed(1)
five_zi0 = []

for i in range(5):
    zi0 = clusters.copy() #ensuring each cluster is assigned to a datapoint atleast once
    zi0 += random.choices(clusters, k=n_points-len(clusters))
    random.shuffle(zi0)
    five_zi0.append(zi0)
    

# In[ ]:
five_zi0 = np.array(five_zi0)

# In[ ]:
def run_llyods_algo(X, initialization, clusters):
    n_rounds = 0
    loss_function_scores = []
    prev_zi = np.ones(1000)*-1
    curr_zi = initialization
    final_cluster_centers = []
    
    #until convergence reassign and compute means

    while not np.array_equal(prev_zi, curr_zi):
        prev_zi = curr_zi.copy()
        updated_means = compute_means(clusters, curr_zi, X)
        final_cluster_centers = updated_means

        score = 0 #loss function value
        for i in range(1000):
            xi = X[i]
            score += point_to_cluster_dist(xi, updated_means[curr_zi[i]])
        loss_function_scores.append(score)

        #reassign the datapoints
        for i in range(1000):
            xi = X[i]
            dist = point_to_cluster_dist(xi, updated_means[curr_zi[i]])
            for j in range(len(updated_means)):
                mean_i = updated_means[j]
                if(point_to_cluster_dist(xi, mean_i) < dist):
                    dist = point_to_cluster_dist(xi, mean_i)
                    curr_zi[i] = j
        n_rounds+=1          
    final_cluster_centers = np.array(final_cluster_centers)
    return [final_cluster_centers, loss_function_scores, curr_zi, n_rounds]

# In[ ]:
# while running this cell please run all the cells above
for k in range(5):
    final_cluster_centers, loss_function_scores, final_zi, no_of_rounds = run_llyods_algo(X, five_zi0[k], clusters)
    n_datapoints_per_cluster = {i:0 for i in range(len(clusters))}     # initially all the clusters have zero points
    for ele in final_zi:
        n_datapoints_per_cluster[ele] += 1
    print(n_datapoints_per_cluster)
    #plotting the clusters
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    X_transpose = transpose_data(X)
    plt.scatter(X_transpose[0], X_transpose[1], c=final_zi, cmap="viridis", alpha=0.3)
    plt.scatter(final_cluster_centers[:, 0], final_cluster_centers[:, 1], c="black", marker="X", label="Cluster Centers", s=100)
    plt.title(f"initialization-{k+1}")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(list(range(1, no_of_rounds+1)), loss_function_scores, marker="*")
    plt.xlabel("no.of rounds")
    plt.ylabel("Loss function value")
    plt.title("Loss function vs round")
    plt.show()

# In[ ]:
import numpy as np
import matplotlib.pyplot as plt

def plot_voronoi(X, final_cluster_centers, final_zi, K, resolution=300):
    
    # Define the plotting grid IN THE SAME SPACE
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Compute distances using the SAME METRIC as your clustering
    # For Euclidean distance (K-means default):
    dists = np.linalg.norm(grid[:, None, :] - final_cluster_centers[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)

    # Plot Voronoi regions
    plt.figure(figsize=(4,4))
    plt.contourf(xx, yy, nearest.reshape(xx.shape), alpha=0.35, cmap="viridis")

    # Scatter datapoints and cluster centers
    plt.scatter(X[:,0], X[:,1], c=final_zi, cmap="viridis", s=20, alpha=0.7)
    plt.scatter(final_cluster_centers[:,0], final_cluster_centers[:,1],
                c="black", marker="X", s=150, label="Cluster centers")
    plt.xlabel("X axis")
    plt.ylabel("Y axis")
    plt.title(f"Voronoi (K={K})")
    plt.legend()
    plt.show()


# In[ ]:

for K in range(2, 6):

    clusters_1 = list(range(0,K))
    n_points = 1000
    random.seed(1)
    zi0_1 = []
    zi0_1 = clusters_1.copy() #ensuring each cluster is assigned to a datapoint atleast once
    zi0_1 += random.choices(clusters_1, k=n_points-len(clusters_1))
    random.shuffle(zi0_1)
    zi0_1 = np.array(zi0_1)
    final_cluster_centers, loss_function_scores, final_zi, n_datapoints_per_cluster = run_llyods_algo(X, zi0_1, clusters=clusters_1)
    print(n_datapoints_per_cluster)
    plot_voronoi(X, final_cluster_centers, final_zi, K)
    

# In[ ]:
# Spectral Clustering for K=4
# compute top K eigen vectors of kernel

def polynomial_kernel(xi, xj, p):
    res = compute_dot_product(xi, xj)
    ans = (res+1)**p
    return ans

# In[ ]:
def run_spectral_clustering(polynomial_kernel_eigen_vec):
    #select top K=4 eigen vectors
    H_star = []
    for i in range(-1, -5, -1):
        polynomial_kernel_eigen_vec.T[i]
        H_star.append(polynomial_kernel_eigen_vec.T[i].T)
    H_star = transpose_data(H_star)
    print(len(H_star))
    # row normalize H matrix
    for i in range(len(H_star)):
        norm = (compute_dot_product(H_star[i], H_star[i]) ** 0.5)
        if norm > 0:
            H_star[i] = H_star[i] / norm
    #apply kmeans on H_star now
    # Llyods algo with k=4
    clusters = [0,1,2,3]
    n_points = 1000
    random.seed(1)
    zi0_polynomial_kernel = clusters.copy() #ensuring each cluster is assigned to a datapoint atleast once
    zi0_polynomial_kernel += random.choices(clusters, k=n_points-len(clusters))
    random.shuffle(zi0_polynomial_kernel)
    final_cluster_centers, loss_function_scores, final_zi, n_datapoints_per_cluster = run_llyods_algo(H_star, zi0_polynomial_kernel, clusters)
    print(n_datapoints_per_cluster)
    return final_zi

# In[ ]:
#polynomial kernel matrix
degrees = [2,4]
for p in degrees:
    polynomial_kernel_matrix = np.zeros((1000, 1000))
    for i in range(1000):
        for j in range(1000):
            val1 = polynomial_kernel(X[i], X[j], p)
            polynomial_kernel_matrix[i][j] = val1
    polynomial_kernel_eigen_val, polynomial_kernel_eigen_vec = np.linalg.eigh(polynomial_kernel_matrix)
    final_zi_polynomial_kernel = run_spectral_clustering(polynomial_kernel_eigen_vec)
    polynomial_kernel_clusters = [0,1,2,3]
    final_cluster_centers_polynomial_kernel = compute_means(polynomial_kernel_clusters, final_zi_polynomial_kernel, X)
    plt.title(f"polynomial kernel, degree={p}")
    plt.scatter(X[:, 0], X[:, 1], c=final_zi_polynomial_kernel, cmap="viridis")
    plt.scatter(final_cluster_centers_polynomial_kernel[:, 0], final_cluster_centers_polynomial_kernel[:, 1], marker="X", s=100, c="black")
    plt.show()
    # plot_voronoi(X, final_cluster_centers_gaussian_kernel, final_zi_gaussian_kernel, 4)

    

# In[ ]:
lengths_matrix = np.zeros((1000, 1000)) #represents (xi-xj)^T (xi-xj), i.e, distance(xi, xj)^2, this term is needed in gaussian kernel
for i in range(1000):
    for j in range(1000):
        res = compute_dot_product(X[i] - X[j], X[i] - X[j])
        lengths_matrix[i][j] = res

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
    for i in range(1000): 
        for j in range(1000):
            val1 = gaussian_kernel(i, j, sigma)
            gaussian_kernel_matrix[i][j] = val1
    gaussian_eigen_val, gaussian_eigen_vec = np.linalg.eigh(gaussian_kernel_matrix)
    gaussian_pc1_eigen_value = gaussian_eigen_val[-1]
    gaussian_pc2_eigen_value = gaussian_eigen_val[-2]   
    print(gaussian_pc1_eigen_value/gaussian_eigen_val.sum(), gaussian_pc2_eigen_value/gaussian_eigen_val.sum(), sigma)
# cell output : %PC1 variance       %PC2 variance      sigma

# In[ ]:
vals = np.linspace(4,8,4)
for sigma in vals:
    gaussian_kernel_matrix = np.zeros((1000, 1000))
    for i in range(1000): 
        for j in range(1000):
            val1 = gaussian_kernel(i, j, sigma)
            gaussian_kernel_matrix[i][j] = val1
    gaussian_eigen_val, gaussian_eigen_vec = np.linalg.eigh(gaussian_kernel_matrix)
    final_zi_gaussian_kernel = run_spectral_clustering(gaussian_eigen_vec)
    gaussian_kernel_clusters = [0,1,2,3]
    final_cluster_centers_gaussian_kernel = compute_means(gaussian_kernel_clusters, final_zi_gaussian_kernel, X)
    plt.title(f"gaussian kernel, sigma={sigma}")
    plt.scatter(X[:, 0], X[:, 1], c=final_zi_gaussian_kernel, cmap="viridis")
    plt.scatter(final_cluster_centers_gaussian_kernel[:, 0], final_cluster_centers_gaussian_kernel[:, 1], marker="X", s=100, c="black")
    plt.show()
    

# In[ ]:
gaussian_kernel_clusters = [0,1,2,3]

# In[ ]:
final_cluster_centers_gaussian_kernel = compute_means(gaussian_kernel_clusters, final_zi_gaussian_kernel, X)

# In[ ]:
final_cluster_centers_gaussian_kernel

# In[ ]:
plt.title("gaussian kernel, sigma=2")
plt.scatter(X[:, 0], X[:, 1], c=final_zi_gaussian_kernel, cmap="viridis")
plt.scatter(final_cluster_centers_gaussian_kernel[:, 0], final_cluster_centers_gaussian_kernel[:, 1], marker="X", s=100, c="black")
# plot_voronoi(X, final_cluster_centers_gaussian_kernel, final_zi_gaussian_kernel, 4)

# In[ ]:
final_zi_maxi = [-1 for i in range(1000)]

# In[ ]:
p = 2
polynomial_kernel_matrix = np.zeros((1000, 1000))
for i in range(1000): 
    for j in range(1000):
        val1 = polynomial_kernel(X[i], X[j], p)
        polynomial_kernel_matrix[i][j] = val1 

# In[ ]:
polynomial_kernel_eigen_val, polynomial_kernel_eigen_vec = np.linalg.eigh(polynomial_kernel_matrix)

# In[ ]:
# picking first k=4 eigen vectors
polynomial_eigen_vec_matrix = []
for i in range(-1, -5, -1):
    polynomial_eigen_vec_matrix.append(gaussian_eigen_vec.T[i])

# In[ ]:
polynomial_eigen_vec_matrix = np.array(polynomial_eigen_vec_matrix).T

# In[ ]:
polynomial_eigen_vec_matrix.shape

# In[ ]:
#considering the largest value in eigenvector instead of performing kmeans
for i in range(1000):
    maxi = -1
    for j in range(4):
        if(polynomial_eigen_vec_matrix[i][j] > maxi):
            final_zi_maxi[i] = j
            maxi = polynomial_eigen_vec_matrix[i][j]

# In[ ]:
polynomial_kernel_clusters_2 = [0,1,2,3]

# In[ ]:
final_cluster_centers_polynomial_kernel_2 = compute_means(polynomial_kernel_clusters_2, final_zi_maxi, X)

# In[ ]:
plt.title("polynomial kernel(modified spectral clustering), p=2")
plt.scatter(X[:, 0], X[:, 1], c=final_zi_maxi, cmap="viridis")
plt.scatter(final_cluster_centers_polynomial_kernel_2[:, 0], final_cluster_centers_polynomial_kernel_2[:, 1], marker="X", s=100, c="black")
# plot_voronoi(X, final_cluster_centers_gaussian_kernel, final_zi_gaussian_kernel, 4)

# In[ ]:
final_zi_maxi = [-1 for i in range(1000)]

# In[ ]:
sigma = 2
gaussian_kernel_matrix = np.zeros((1000, 1000))
for i in range(1000): 
    for j in range(1000):
        val1 = gaussian_kernel(i, j, sigma)
        gaussian_kernel_matrix[i][j] = val1 
    

# In[ ]:
gaussian_eigen_val, gaussian_eigen_vec = np.linalg.eigh(gaussian_kernel_matrix)

# In[ ]:
# picking first k=4 eigen vectors
gaussian_eigen_vec_matrix = []
for i in range(-1, -5, -1):
    gaussian_eigen_vec_matrix.append(gaussian_eigen_vec.T[i])

# In[ ]:
gaussian_eigen_vec_matrix = np.array(gaussian_eigen_vec_matrix).T

# In[ ]:
gaussian_eigen_vec_matrix.shape

# In[ ]:
for i in range(1000):
    maxi = -1
    for j in range(4):
        if(gaussian_eigen_vec_matrix[i][j] > maxi):
            final_zi_maxi[i] = j
            maxi = gaussian_eigen_vec_matrix[i][j]

# In[ ]:
final_zi_maxi

# In[ ]:
gaussian_kernel_clusters_2 = [0,1,2,3]

# In[ ]:
final_cluster_centers_gaussian_kernel_2 = compute_means(gaussian_kernel_clusters_2, final_zi_maxi, X)

# In[ ]:
final_cluster_centers_gaussian_kernel_2

# In[ ]:
plt.title("gaussian kernel(modified spectral clustering), sigma=2")
plt.scatter(X[:, 0], X[:, 1], c=final_zi_maxi, cmap="viridis")
plt.scatter(final_cluster_centers_gaussian_kernel_2[:, 0], final_cluster_centers_gaussian_kernel_2[:, 1], marker="X", s=100, c="black")
# plot_voronoi(X, final_cluster_centers_gaussian_kernel, final_zi_gaussian_kernel, 4)

# In[ ]:


