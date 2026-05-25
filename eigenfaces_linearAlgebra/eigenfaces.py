"""Eigenfaces: PCA from scratch on the Olivetti faces dataset.

The PCA recipe mirrors CoreMaths.ipynb: center the data, build the covariance
matrix, eigendecompose it, sort components by descending eigenvalue, then
project / reconstruct. This module is pure NumPy + sklearn (for the dataset)
with no UI or plotting, so it can be unit-tested in isolation.
"""

import numpy as np
from sklearn.datasets import fetch_olivetti_faces

IMG_SHAPE = (64, 64)
N_FEATURES = IMG_SHAPE[0] * IMG_SHAPE[1]  # 4096

TRAIN_PER_PERSON = 8  # of 10 images per person; remaining 2 are held out


def as_image(vec):
    """Reshape a length-4096 vector (face / eigenface / mean) to a 64x64 image."""
    return np.asarray(vec).reshape(IMG_SHAPE)


def load_faces():
    """Load Olivetti faces with a deterministic per-person train/test split.

    Returns a dict with:
      images  (400, 64, 64) float32 in [0, 1]
      data    (400, 4096)   float64 (upcast for the from-scratch covariance math)
      targets (400,)        int person id in [0, 40)
      train_idx (320,)      first 8 images of each person
      test_idx  (80,)       last 2 images of each person
    """
    ds = fetch_olivetti_faces()
    targets = ds.target
    train_idx, test_idx = [], []
    for person in np.unique(targets):
        idx = np.where(targets == person)[0]
        train_idx.extend(idx[:TRAIN_PER_PERSON])
        test_idx.extend(idx[TRAIN_PER_PERSON:])
    return {
        "images": ds.images,
        "data": ds.data.astype(np.float64),
        "targets": targets,
        "train_idx": np.array(train_idx),
        "test_idx": np.array(test_idx),
    }


def fit_pca(X):
    """Compute PCA from scratch, faithful to CoreMaths.ipynb.

    Steps: center -> covariance = Xc.T @ Xc / (n-1) -> eigh -> sort descending.
    Uses eigh (not eig) because the covariance matrix is symmetric, giving real,
    ordered eigenvalues and orthonormal eigenvectors.

    X: (n_samples, n_features)
    Returns dict: mean, eigenfaces (n_features, k_max), eigenvalues (k_max,),
    explained_variance_ratio (k_max,). k_max = min(n_samples - 1, n_features),
    the number of components with non-trivial variance.
    """
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    total_var = eigenvalues.sum()
    k_max = min(Xc.shape[0] - 1, X.shape[1])
    eigenvalues = eigenvalues[:k_max]
    eigenfaces = eigenvectors[:, :k_max]
    explained_variance_ratio = eigenvalues / total_var
    return {
        "mean": mean,
        "eigenfaces": eigenfaces,
        "eigenvalues": eigenvalues,
        "explained_variance_ratio": explained_variance_ratio,
    }


def project(X, mean, eigenfaces, k):
    """Project rows of X onto the top-k eigenfaces. Returns weights (n, k)."""
    return (X - mean) @ eigenfaces[:, :k]


def reconstruct(weights, mean, eigenfaces, k):
    """Rebuild faces from the top-k weights. Returns (n, n_features).

    Uses the first k columns of `weights` (so you can pass full-width weights
    and a smaller k to see a coarser reconstruction).
    """
    return mean + weights[:, :k] @ eigenfaces[:, :k].T


def recognize(test_weights, gallery_weights, gallery_labels, k):
    """Classify each test face by nearest neighbour in k-dim eigenface space.

    Returns (predicted_labels (n_test,), gallery_index (n_test,)).
    """
    tw = test_weights[:, :k]
    gw = gallery_weights[:, :k]
    dists = np.linalg.norm(tw[:, None, :] - gw[None, :, :], axis=2)
    nn = dists.argmin(axis=1)
    return gallery_labels[nn], nn
