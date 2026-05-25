# 👻 Eigenfaces — Principal Component Analysis, Derived from Scratch and Made Visible

> *What does a "direction of maximum variance" actually look like? In this project, it looks like a ghostly human face.*

This is a small tour through one of the most elegant results in applied linear algebra: **Principal Component Analysis (PCA)**. Instead of importing a black box, PCA is built up here from its first principles — vectors, covariance, and the eigenvalue problem — and then turned loose on a dataset of human faces, where its inner workings become literally visible as **eigenfaces**.

The pipeline is deliberately hand-rolled in NumPy (`center → covariance → eigendecomposition → project`) so that every line maps to a line of math. An interactive Streamlit app then lets you *see* the linear algebra at work.

---

## The one-sentence idea

> A face is just a point in a very high-dimensional space, and PCA finds the handful of directions in that space along which faces actually differ — directions that, when drawn as images, look like faces themselves.

---

## Part I — Deriving PCA from first principles

### 1. Data lives in a vector space

A $64 \times 64$ grayscale face is a grid of $4096$ pixel intensities. Flatten it row by row and it becomes a single point

$$
\mathbf{x} \in \mathbb{R}^{4096}.
$$

A whole dataset of $n$ faces is then a matrix $X \in \mathbb{R}^{n \times d}$ (here $d = 4096$): each **row** is one face, each **column** is one pixel coordinate. Geometry of images becomes linear algebra of vectors.

### 2. Center the cloud

Variance is about *spread*, and spread is measured around the mean. So we first subtract the **mean vector** (the "average face"):

$$
\bar{\mathbf{x}} = \frac{1}{n}\sum_{i=1}^{n}\mathbf{x}_i,
\qquad
X_c = X - \mathbf{1}\,\bar{\mathbf{x}}^{\top}.
$$

Now the cloud of points is centered at the origin and we can ask purely about its *shape*.

### 3. The question PCA actually asks

> Among all unit directions $\mathbf{w}$, which one captures the most variance when we project the data onto it?

Projecting a centered point onto a unit vector $\mathbf{w}$ gives the scalar $\mathbf{x}_c^{\top}\mathbf{w}$. The variance of all these projections is

$$
\operatorname{Var}(X_c\mathbf{w})
= \frac{1}{n-1}\,\lVert X_c\mathbf{w}\rVert^2
= \mathbf{w}^{\top}\!\underbrace{\left(\frac{1}{n-1}X_c^{\top}X_c\right)}_{\displaystyle C}\!\mathbf{w}
= \mathbf{w}^{\top} C\,\mathbf{w}.
$$

That matrix $C \in \mathbb{R}^{d\times d}$ is the **covariance matrix**. It is symmetric and positive semi-definite, and it encodes how every pair of pixels varies together across the dataset.

### 4. The punchline: it's an eigenvalue problem

We want to maximize $\mathbf{w}^{\top} C \mathbf{w}$ subject to $\lVert \mathbf{w} \rVert = 1$. Introduce a Lagrange multiplier $\lambda$:

$$
\mathcal{L}(\mathbf{w}, \lambda) = \mathbf{w}^{\top} C \mathbf{w} - \lambda\big(\mathbf{w}^{\top}\mathbf{w} - 1\big).
$$

Setting the gradient to zero gives the entire theory in one line:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{w}} = 2C\mathbf{w} - 2\lambda \mathbf{w} = \mathbf{0}
\quad\Longrightarrow\quad
\boxed{\,C\mathbf{w} = \lambda \mathbf{w}\,}
$$

The directions of maximal variance are exactly the **eigenvectors** of the covariance matrix, and the variance each one captures is its **eigenvalue** $\lambda$ (since $\mathbf{w}^\top C \mathbf{w} = \lambda$ for a unit eigenvector). Because $C$ is symmetric, the **Spectral Theorem** guarantees a full set of *orthonormal* eigenvectors with *real, non-negative* eigenvalues. Sorting them

$$
\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d \ge 0
$$

ranks the directions from "most informative" to "least." Those sorted eigenvectors $\mathbf{v}_1, \mathbf{v}_2, \dots$ are the **principal components**.

> This is why PCA is a linear-algebra result and not a heuristic: "maximize variance" and "find the top eigenvectors of the covariance matrix" are *the same sentence*.

### 5. Project and reconstruct

Keep the top $k$ eigenvectors as columns of $W_k = [\mathbf{v}_1 \cdots \mathbf{v}_k]$. Then:

- **Project** (compress) a face into $k$ coordinates — its "weights":

$$
\mathbf{a} = W_k^{\top}(\mathbf{x} - \bar{\mathbf{x}}) \in \mathbb{R}^{k}.
$$

- **Reconstruct** (decompress) by linearly combining the principal components:

$$
\hat{\mathbf{x}} = \bar{\mathbf{x}} + W_k \mathbf{a} = \bar{\mathbf{x}} + \sum_{j=1}^{k} a_j \mathbf{v}_j.
$$

By the **Eckart–Young theorem**, this is the *best possible* rank-$k$ approximation of the data in the least-squares sense. Nothing does better with $k$ directions.

### 6. How much did we keep?

The fraction of total variance explained by component $j$ is simply

$$
\text{explained variance ratio}_j = \frac{\lambda_j}{\sum_{i} \lambda_i},
$$

and the cumulative sum tells you how many components you need before the reconstruction is "good enough."

---

## Part II — Eigenfaces: PCA you can look at

Faces are the perfect playground for this theory, because every object in the derivation above is *itself an image* and can be plotted.

| Linear algebra object | What it looks like as a picture |
|---|---|
| A data point $\mathbf{x}$ | one face |
| The mean vector $\bar{\mathbf{x}}$ | the **average face** |
| A principal component $\mathbf{v}_j$ | a ghostly **eigenface** (a $64\times64$ image) |
| The weights $\mathbf{a}$ | a recipe: "this much of eigenface 1, this much of eigenface 2, …" |
| Reconstruction $\hat{\mathbf{x}}$ | a face rebuilt from a handful of eigenfaces |

Because the eigenvectors live in the same $\mathbb{R}^{4096}$ as the faces, reshaping one back to $64\times64$ gives an image. These images — the eigenfaces — are the visible "axes" along which human faces vary: lighting, the shape of a brow, the line of a jaw. Run on the **Olivetti faces** dataset (400 images, 40 people, $64\times64$), the covariance matrix is $4096\times4096$ and yields up to $n-1 = 319$ meaningful eigenfaces.

**Recognition** then falls out for free: project two faces into the low-dimensional eigenface space and compare the weight vectors. The closest neighbor wins. Identity becomes a nearest-point question in a 50-dimensional space instead of a 4096-dimensional one.

---

##  What you can do in the app

Four tabs, each one a different lens on the same eigendecomposition:

| Tab | Concept it makes tangible |
|---|---|
|  **Eigenfaces** | The mean face plus the gallery of top eigenvectors — *"directions of variance" rendered as images*, each labeled with the variance it explains. |
|  **Reconstruction** | Slide $k$ from $1 \to 319$ and watch a face rebuild from $\bar{\mathbf{x}} + \sum a_j \mathbf{v}_j$. The residual image shows exactly what's lost. |
|  **Compression** | The cumulative explained-variance curve, plus the compression ratio: a $4096$-pixel face stored in just $k$ numbers. |
|  **Recognition** | Classify a held-out face by nearest neighbor in eigenface space — the basis is built **without ever seeing the test set**. |

---

## What the math predicts (and the code confirms)

Running the from-scratch pipeline on Olivetti:

```
Eigenfaces extracted      : 319  (= 320 training faces − 1, the rank limit)
Top-5 variance explained  : 23.7%, 13.0%, 8.0%, 5.3%, 3.8%
Reconstruction RMSE vs k  : 0.103 (k=1) → 0.046 (k=50) → 0.000 (k=319, exact)
Cumulative variance       : 23.7% → 88.1% (k=50) → 100%
Recognition accuracy @k=50: 88.8%   (random guessing = 1/40 = 2.5%)
```

Two of these numbers are pure linear algebra showing through:

- **RMSE hits exactly $0$ at $k=319$** — with a full-rank basis, projection followed by reconstruction is the identity map $W W^\top = I$ on the centered subspace. The round-trip is lossless because the eigenvectors form an orthonormal basis.
- **88% of the variance lives in the first 50 of 4096 directions** — faces are *enormously* redundant, which is exactly why a 50-dimensional summary is enough to recognize people.

---

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first load spends a few seconds on the one-time eigendecomposition of the $4096\times4096$ covariance matrix, then caches it. The Olivetti dataset downloads automatically via scikit-learn on first run.

Run the test suite (round-trip exactness, orthonormality of eigenfaces, variance ratios, recognition above chance):

```bash
pytest -v
```

---

## Project structure

```
eigenfaces.py            the engine — pure NumPy, no UI
                         load_faces · fit_pca · project · reconstruct · recognize
app.py                   the Streamlit app (four tabs)
tests/test_eigenfaces.py unit + real-data integration tests
base.ipynb               the original from-scratch PCA notebook this builds on
```

The engine is intentionally framework-free so the linear algebra stands on its own and can be tested in isolation.

---

## The derivation, in code

The whole of Part I compresses into a few honest lines (`eigenfaces.py`):

```python
mean = X.mean(axis=0)                       # x̄  — the average face
Xc   = X - mean                             # center the cloud
cov  = (Xc.T @ Xc) / (Xc.shape[0] - 1)      # C  — the covariance matrix
eigenvalues, eigenvectors = np.linalg.eigh(cov)   # C v = λ v   (symmetric ⇒ eigh)
order = eigenvalues.argsort()[::-1]         # rank directions by variance λ
eigenfaces = eigenvectors[:, order]         # the principal components
```

`eigh` is used rather than the general `eig` precisely because the covariance matrix is symmetric — the Spectral Theorem promises real eigenvalues and orthonormal eigenvectors, and `eigh` delivers exactly that, stably.

That's it. Project with `(X - mean) @ eigenfaces[:, :k]`, reconstruct with `mean + weights @ eigenfaces[:, :k].T`, and the eigenvalues hand you the explained-variance ratios for free.

---

## Concepts touched along the way

Covariance matrices · the Spectral Theorem · symmetric / positive-semidefinite matrices · eigenvalues & eigenvectors · Rayleigh quotients & constrained optimization (Lagrange multipliers) · orthonormal bases & change of basis · low-rank approximation (Eckart–Young) · dimensionality reduction.

> PCA isn't a trick you apply to data — it's what happens when you ask a linear-algebra question carefully. The faces just make the answer impossible to miss.
