import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sympy as sp

# ============================================================
# 3. STATISTICS
# ============================================================

# Load dataset
df = pd.read_csv("Test_data.csv")
print(df.head())

# Keep only numeric columns
numeric_df = df.select_dtypes(include=[np.number])

# Dimensions
n, p = numeric_df.shape
print(f"Number of samples (n): {n}")
print(f"Number of features (p): {p}")

# Central tendency
feature_means = numeric_df.mean()
feature_medians = numeric_df.median()
print(feature_means.head())

# Variance and dispersion
feature_variances = numeric_df.var()
feature_std = numeric_df.std()
print(feature_variances.head())

# Z-score standardization
standardized_df = (numeric_df - feature_means) / feature_std
print(standardized_df.head())

# Verify standardization
print(standardized_df.mean().round(3))
print(standardized_df.std().round(3))

# Covariance matrix
cov_matrix_stats = np.cov(standardized_df.T)
cov_df = pd.DataFrame(
    cov_matrix_stats,
    index=standardized_df.columns,
    columns=standardized_df.columns
)
print(cov_df.iloc[:5, :5])

# Histogram of a standardized feature
feature = standardized_df.columns[0]
plt.hist(standardized_df[feature], bins=50)
plt.xlabel("Z-score")
plt.ylabel("Frequency")
plt.title(f"Distribution of {feature}")
plt.show()

# Covariance heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cov_df, cmap="coolwarm", center=0)
plt.title("Feature Covariance Heatmap")
plt.show()

# ============================================================
# 4. CALCULUS (PCA AS OPTIMIZATION — ILLUSTRATIVE)
# ============================================================

# Example covariance matrix (2D)
Sigma = np.array([[2, 1],
                  [1, 1]])

# Unit direction vector
w_num = np.array([1, 0])
w_num = w_num / np.linalg.norm(w_num)

# Quadratic form (variance along direction)
variance = w_num.T @ Sigma @ w_num
print("Projected variance:", variance)

# Effect of scaling without constraint
alphas = np.linspace(0.1, 5, 50)
scaled_variances = [(a * w_num).T @ Sigma @ (a * w_num) for a in alphas]
print(scaled_variances[:5])

# Symbolic Lagrangian formulation
w1, w2, lam = sp.symbols('w1 w2 lambda')
Sigma_sym = sp.Matrix([[2, 1],
                       [1, 1]])

w_sym = sp.Matrix([w1, w2])
objective = (w_sym.T * Sigma_sym * w_sym)[0]
constraint = (w_sym.T * w_sym)[0] - 1
L = objective - lam * constraint
print("Lagrangian:", L)

# Gradient of the Lagrangian
grad_w1 = sp.diff(L, w1)
grad_w2 = sp.diff(L, w2)
print("Gradient:", grad_w1, grad_w2)

solutions = sp.solve([grad_w1, grad_w2], [w1, w2])
print("Critical points:", solutions)

# Visualization of variance as a function of direction
theta = np.linspace(0, 2 * np.pi, 200)
direction_variances = []

for t in theta:
    w_dir = np.array([np.cos(t), np.sin(t)])
    direction_variances.append(w_dir.T @ Sigma @ w_dir)

plt.plot(theta, direction_variances)
plt.xlabel("Direction (θ)")
plt.ylabel("Projected Variance")
plt.title("Variance as a Function of Projection Direction")
plt.show()

# ============================================================
# 5. LINEAR ALGEBRA (PCA + ANOMALY DETECTION)
# ============================================================

# Data matrix
X = standardized_df.values
n, p = X.shape
print(f"Data matrix shape: {n} × {p}")

# Covariance matrix
cov_matrix_pca = np.cov(X, rowvar=False)
print("Covariance matrix shape:", cov_matrix_pca.shape)

# Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix_pca)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
print("Top eigenvalues:", eigenvalues[:5])

# Dimensionality reduction
k = 2
W_k = eigenvectors[:, :k]
Z = X @ W_k
print("Reduced data shape:", Z.shape)

# Reconstruction and anomaly score
X_hat = Z @ W_k.T
reconstruction_error = np.linalg.norm(X - X_hat, axis=1)

# PCA-space distance (optional anomaly score)
distances = np.linalg.norm(Z, axis=1)

# Visualization: PCA projection
plt.figure(figsize=(7, 6))
plt.scatter(Z[:, 0], Z[:, 1], s=5, alpha=0.5)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Network Traffic in PCA Space")
plt.show()

# Visualization: anomaly score distribution
plt.hist(reconstruction_error, bins=50)
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")
plt.title("Anomaly Score Distribution")
plt.show()

