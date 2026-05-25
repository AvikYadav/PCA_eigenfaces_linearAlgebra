"""Streamlit showcase for eigenfaces PCA. Run: streamlit run app.py"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

import eigenfaces as ef

st.set_page_config(page_title="Eigenfaces — PCA from scratch", layout="wide")


@st.cache_data(show_spinner="Loading Olivetti faces…")
def get_data():
    return ef.load_faces()


@st.cache_resource(show_spinner="Fitting PCA (eigendecomposition of the 4096×4096 covariance)…")
def get_model():
    d = get_data()
    X_train = d["data"][d["train_idx"]]
    model = ef.fit_pca(X_train)
    k_max = model["eigenfaces"].shape[1]
    model["gallery_weights"] = ef.project(X_train, model["mean"], model["eigenfaces"], k_max)
    model["gallery_labels"] = d["targets"][d["train_idx"]]
    model["gallery_idx"] = d["train_idx"]
    return model


def show_gray(ax, vec, title=None):
    ax.imshow(ef.as_image(vec), cmap="gray")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


data = get_data()
model = get_model()
k_max = model["eigenfaces"].shape[1]

with st.sidebar:
    st.title("🧑‍🦱 Eigenfaces")
    st.caption("PCA from scratch — the power of linear algebra")
    st.markdown(
        f"""
**Dataset:** Olivetti faces
**Images:** {data['data'].shape[0]} ({len(np.unique(data['targets']))} people × 10)
**Each face:** 64×64 = {ef.N_FEATURES} pixels
**Eigenfaces:** {k_max}

**What is PCA?** Every face is a point in {ef.N_FEATURES}-dimensional pixel
space. PCA finds the directions of greatest variation across faces — the
eigenvectors of the covariance matrix. Those directions, drawn as images, look
like ghostly faces. A handful of them is enough to rebuild almost any face.
"""
    )

st.title("Eigenfaces: seeing the power of PCA")

tab1, tab2, tab3, tab4 = st.tabs(
    ["👻 Eigenfaces", "🧩 Reconstruction", "🗜️ Compression", "🔎 Recognition"]
)

# ---- Tab 1: Eigenfaces gallery ----
with tab1:
    st.subheader("The average face")
    st.write("PCA starts by centering on the mean face — the 'average human' in the dataset.")
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    show_gray(ax, model["mean"])
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.subheader("Top eigenfaces")
    st.write(
        "Each eigenface is a direction of variation. Bright/dark regions show "
        "where faces differ most. The percentage is how much total variance it explains."
    )
    n_show = st.slider("How many eigenfaces to show", 6, 36, 18, step=6)
    cols = 6
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    for i, ax in enumerate(np.atleast_1d(axes).flat):
        if i < n_show:
            pct = model["explained_variance_ratio"][i] * 100
            show_gray(ax, model["eigenfaces"][:, i], f"PC{i + 1} · {pct:.1f}%")
        else:
            ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ---- Tab 2: Reconstruction ----
with tab2:
    st.subheader("Rebuild a face from the top-k eigenfaces")
    st.write("face = mean + w₁·PC₁ + w₂·PC₂ + … + w_k·PC_k. Slide k and watch detail return.")
    c0, c1 = st.columns(2)
    face_id = c0.number_input("Face index (0–399)", 0, 399, 0, step=1)
    k = c1.slider("k — eigenfaces used", 1, k_max, min(50, k_max))

    x = data["data"][int(face_id):int(face_id) + 1]
    w = ef.project(x, model["mean"], model["eigenfaces"], k)
    rec = ef.reconstruct(w, model["mean"], model["eigenfaces"], k)
    resid = x[0] - rec[0]
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.8))
    show_gray(axes[0], x[0], "Original")
    show_gray(axes[1], rec[0], f"Reconstruction (k={k})")
    axes[2].imshow(ef.as_image(resid), cmap="seismic")
    axes[2].axis("off")
    axes[2].set_title("Residual (error)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.metric("Reconstruction RMSE", f"{rmse:.4f}")
    st.caption(f"Using {k} of {k_max} eigenfaces — {k}/{ef.N_FEATURES} numbers per face.")

# ---- Tab 3: Compression ----
with tab3:
    st.subheader("How much does each component carry?")
    cum = np.cumsum(model["explained_variance_ratio"])
    k = st.slider("k — components kept", 1, k_max, min(50, k_max), key="compress_k")

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, k_max + 1), cum * 100, color="steelblue")
    ax.axvline(k, color="crimson", linestyle="--")
    ax.axhline(cum[k - 1] * 100, color="crimson", linestyle=":", alpha=0.6)
    ax.set_xlabel("number of eigenfaces (k)")
    ax.set_ylabel("cumulative variance explained (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    kept = cum[k - 1] * 100
    ratio = ef.N_FEATURES / k
    c0, c1 = st.columns(2)
    c0.metric("Variance kept", f"{kept:.1f}%")
    c1.metric("Compression", f"{ratio:.0f}×")
    st.caption(
        f"k={k}: every 64×64 face ({ef.N_FEATURES} pixels) is stored as just {k} "
        f"numbers, keeping {kept:.1f}% of the variance."
    )

# ---- Tab 4: Recognition ----
with tab4:
    st.subheader("Recognize a held-out face")
    st.write(
        "Project a test face into eigenface space and find its nearest neighbour "
        "among the training faces. The basis was built without ever seeing the test set."
    )
    k = st.slider("k — eigenface dimensions used", 1, k_max, min(50, k_max), key="recog_k")

    test_idx = data["test_idx"]
    test_X = data["data"][test_idx]
    test_labels = data["targets"][test_idx]
    test_w = ef.project(test_X, model["mean"], model["eigenfaces"], k)
    preds, nn = ef.recognize(test_w, model["gallery_weights"], model["gallery_labels"], k)
    acc = float((preds == test_labels).mean())
    st.metric("Overall accuracy on 80 held-out faces", f"{acc * 100:.1f}%",
              help="Chance is 1/40 = 2.5%.")

    sel = st.slider("Pick a test face", 0, len(test_idx) - 1, 0, key="recog_sel")
    query_global = int(test_idx[sel])
    match_global = int(model["gallery_idx"][nn[sel]])
    correct = bool(preds[sel] == test_labels[sel])

    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.6))
    show_gray(axes[0], data["data"][query_global], f"Query · person {int(test_labels[sel])}")
    show_gray(axes[1], data["data"][match_global], f"Matched · person {int(preds[sel])}")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.success("✅ Correct match") if correct else st.error("❌ Wrong match")
