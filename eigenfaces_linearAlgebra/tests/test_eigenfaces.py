import numpy as np
import pytest

import eigenfaces as ef


def _toy_data(n=30, d=12, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


# ---- Task 1: constants, image helper, dataset loading ----

def test_constants():
    assert ef.IMG_SHAPE == (64, 64)
    assert ef.N_FEATURES == 4096


def test_as_image_reshapes():
    vec = np.arange(ef.N_FEATURES, dtype=float)
    img = ef.as_image(vec)
    assert img.shape == ef.IMG_SHAPE
    assert img[0, 0] == 0
    assert img[0, 1] == 1


def test_load_faces_shapes():
    d = ef.load_faces()
    assert d["images"].shape == (400, 64, 64)
    assert d["data"].shape == (400, 4096)
    assert d["targets"].shape == (400,)
    assert d["train_idx"].shape == (320,)
    assert d["test_idx"].shape == (80,)
    assert set(d["train_idx"]).isdisjoint(set(d["test_idx"]))
    assert len(set(d["train_idx"]) | set(d["test_idx"])) == 400
    assert set(d["targets"][d["train_idx"]]) == set(range(40))
    assert set(d["targets"][d["test_idx"]]) == set(range(40))
    assert d["data"].dtype == np.float64


# ---- Task 2: fit_pca ----

def test_fit_pca_shapes_and_kmax():
    X = _toy_data(n=30, d=12)
    model = ef.fit_pca(X)
    k_max = min(30 - 1, 12)  # 12
    assert model["eigenfaces"].shape == (12, k_max)
    assert model["mean"].shape == (12,)
    assert model["eigenvalues"].shape == (k_max,)
    assert model["explained_variance_ratio"].shape == (k_max,)


def test_eigenvalues_sorted_descending():
    model = ef.fit_pca(_toy_data())
    ev = model["eigenvalues"]
    assert np.all(np.diff(ev) <= 1e-9)


def test_explained_variance_ratio_sums_to_one():
    model = ef.fit_pca(_toy_data())
    assert model["explained_variance_ratio"].sum() == pytest.approx(1.0, abs=1e-6)


def test_eigenfaces_orthonormal():
    model = ef.fit_pca(_toy_data())
    E = model["eigenfaces"]
    gram = E.T @ E
    assert np.allclose(gram, np.eye(E.shape[1]), atol=1e-8)


# ---- Task 3: project / reconstruct ----

def test_project_shape():
    X = _toy_data(n=30, d=12)
    model = ef.fit_pca(X)
    w = ef.project(X, model["mean"], model["eigenfaces"], k=5)
    assert w.shape == (30, 5)


def test_full_rank_roundtrip():
    X = _toy_data(n=30, d=12)
    model = ef.fit_pca(X)
    k = model["eigenfaces"].shape[1]
    w = ef.project(X, model["mean"], model["eigenfaces"], k)
    X_rec = ef.reconstruct(w, model["mean"], model["eigenfaces"], k)
    assert np.allclose(X_rec, X, atol=1e-8)


def test_partial_reconstruction_is_worse():
    X = _toy_data(n=30, d=12)
    model = ef.fit_pca(X)
    k_full = model["eigenfaces"].shape[1]
    w = ef.project(X, model["mean"], model["eigenfaces"], k_full)
    err_small = np.linalg.norm(
        X - ef.reconstruct(w, model["mean"], model["eigenfaces"], 2)
    )
    err_full = np.linalg.norm(
        X - ef.reconstruct(w, model["mean"], model["eigenfaces"], k_full)
    )
    assert err_small > err_full


# ---- Task 4: recognize ----

def test_recognize_shapes_and_labels():
    gallery_w = np.array([[0.0, 0.0], [10.0, 10.0]])
    gallery_labels = np.array([7, 9])
    test_w = np.array([[0.1, 0.1], [9.0, 9.0]])
    preds, nn = ef.recognize(test_w, gallery_w, gallery_labels, k=2)
    assert preds.tolist() == [7, 9]
    assert nn.tolist() == [0, 1]


@pytest.mark.slow
def test_recognition_above_chance_on_real_faces():
    d = ef.load_faces()
    X_train = d["data"][d["train_idx"]]
    model = ef.fit_pca(X_train)
    k = 50
    gallery_w = ef.project(X_train, model["mean"], model["eigenfaces"], k)
    test_X = d["data"][d["test_idx"]]
    test_w = ef.project(test_X, model["mean"], model["eigenfaces"], k)
    preds, _ = ef.recognize(test_w, gallery_w, d["targets"][d["train_idx"]], k)
    acc = (preds == d["targets"][d["test_idx"]]).mean()
    assert acc > 0.5
    assert model["explained_variance_ratio"].sum() == pytest.approx(1.0, abs=1e-3)
