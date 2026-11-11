# PCA from Scratch with NumPy and Eigenfaces

This project implements **Principal Component Analysis (PCA)** from first principles in linear algebra. It centers the data, builds the covariance matrix, and uses NumPy to find its eigenvalues and eigenvectors. It then applies the same pipeline to face images, where each principal component can be displayed as an **eigenface**.

Start with [CoreMaths.ipynb](CoreMaths.ipynb) for a step-by-step implementation and a comparison with scikit-learn. Run the Streamlit app to see how changing the number of components affects reconstruction, explained variance, and face recognition.

![A face, its reconstruction from 51 eigenfaces, and the pixel-wise residual](images/main.png)

*The reconstruction represents a 4,096-pixel face with 51 coefficients in a shared eigenface basis.*

## Run the demo

```bash
git clone https://github.com/AvikYadav/PCA_eigenfaces_linearAlgebra.git
cd PCA_eigenfaces_linearAlgebra
python -m pip install -r requirements.txt
python -m streamlit run eigenfaces_linearAlgebra/app.py
```

On the first run, scikit-learn downloads the Olivetti faces dataset if it is missing. Streamlit caches the PCA fit after computing the eigendecomposition of the 4,096 × 4,096 covariance matrix.

## How PCA works

Let $X$ be a matrix with one sample per row and one feature per column. Subtract the feature means to get $X_c$, then compute the sample covariance matrix $C = X_c^\top X_c/(n-1)$.

For a unit vector $w$, the variance of the projected data $X_c w$ is $w^\top Cw$. Maximizing this quantity subject to $w^\top w = 1$ gives the eigenvalue equation $Cw = \lambda w$. The eigenvector with the largest eigenvalue gives the direction of greatest variance. The next eigenvectors give successive orthogonal directions, ordered by how much variance they capture.

The core of [`fit_pca`](eigenfaces_linearAlgebra/eigenfaces.py) follows those steps directly:

```python
mean = X.mean(axis=0)
Xc = X - mean
cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
eigenvalues, eigenvectors = np.linalg.eigh(cov)
order = eigenvalues.argsort()[::-1]
W = eigenvectors[:, order[:k]]

weights = Xc @ W
reconstructed = mean + weights @ W.T
```

Here `k` is the number of components to keep. `np.linalg.eigh` solves the symmetric eigenvalue problem. Each eigenvalue divided by the sum of all eigenvalues gives that component's explained variance ratio. The notebook builds the pipeline explicitly and uses scikit-learn's `PCA` for comparison. The app uses scikit-learn to load the faces.

## Applying PCA to faces

Olivetti contains 400 grayscale images of 40 people. Each 64 × 64 image becomes a vector of 4,096 pixel values. The app fits PCA on eight images per person (320 total) and holds out the other two (80 total) for recognition. Centering limits the training matrix to rank 319, so the app keeps at most 319 components. Each eigenvector can be reshaped into a 64 × 64 eigenface, showing a direction of variation across the training images.

| App tab | What to explore |
| --- | --- |
| **Eigenfaces** | View the mean face and the leading eigenfaces with their individual explained variance. |
| **Reconstruction** | Change `k` and compare the original image, its reconstruction, and the pixel-wise error. |
| **Compression** | See how much cumulative variance is retained as a face is represented by fewer coefficients. |
| **Recognition** | Project a held-out face and assign the identity of the nearest training face using Euclidean distance between their PCA coefficients. |

With **50 components**, the model retains **88.1% of the training-set variance** and correctly identifies **71 of the 80 held-out faces (88.75%)** on this split.

## Repository guide

| File | Contents |
| --- | --- |
| [CoreMaths.ipynb](CoreMaths.ipynb) | PCA on tabular data, with a 3D projection and a scikit-learn comparison. |
| [eigenfaces.py](eigenfaces_linearAlgebra/eigenfaces.py) | Dataset loading, PCA fitting, projection, reconstruction, and nearest-neighbor classification. |
| [app.py](eigenfaces_linearAlgebra/app.py) | Interactive Streamlit demo. |
| [test_eigenfaces.py](eigenfaces_linearAlgebra/tests/test_eigenfaces.py) | Tests for data splitting, orthonormality, explained variance, reconstruction, and recognition. |

Run the tests from the repository root:

```bash
python -m pytest -o pythonpath=eigenfaces_linearAlgebra eigenfaces_linearAlgebra/tests
```
