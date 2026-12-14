import hashlib
import json
import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plyfile import PlyParseError

from cloud_io import CLOUDS, ROOT, read_cloud
from predict import CHECKPOINT, Predictor

st.set_page_config(page_title="PointNet | 3D Object Classifier", page_icon="🧊", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container { max-width: 1320px; padding-top: 2rem; }
.eyebrow { color: #5eead4; letter-spacing: .16em; font-size: .8rem; font-weight: 600; }
.subtitle { color: #94a3b8; max-width: 780px; margin-bottom: 1.5rem; }
[data-testid="stMetric"] { background: #12202f; padding: 18px; border-radius: 12px; }
@media (max-width: 1000px) {
  .block-container { padding-left: 1.5rem; padding-right: 1.5rem; }
  [data-testid="stMetric"] { padding: 12px; }
  [data-testid="stMetricValue"] { font-size: 1.7rem; }
}
</style><div class="eyebrow">3D VISION LAB · POINTNET</div>""", unsafe_allow_html=True)
st.title("Explore a shape. Predict its class.")
st.markdown('<div class="subtitle">Upload one object as a point cloud, rotate it in 3D, '
            'and see what the trained ModelNet40 classifier recognizes.</div>', unsafe_allow_html=True)


@st.cache_resource(max_entries=2)
def load_model(modified_time):
    return Predictor()


@st.cache_data
def examples():
    base = CLOUDS / "modelnet40" / "test"
    return {folder.name: sorted(folder.glob("*.ply"))[:5]
            for folder in sorted(base.glob("*")) if folder.is_dir()}


metrics_path = ROOT / "runs" / "pointnet" / "metrics.json"
if not metrics_path.exists():
    metrics_path = ROOT / "models" / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
with st.sidebar:
    st.header("Model")
    st.write("**PointNet · 40 object classes**")
    st.caption("Input alignment + feature alignment + symmetric max pooling")
    if metrics:
        st.metric("Held-out test accuracy", f"{metrics['test_accuracy']:.1%}")
        st.caption(f"{metrics['test_samples']:,} test objects · best epoch {metrics['best_epoch']}")
    else:
        st.info("Training results will appear when the run finishes.")
    st.divider()
    st.markdown("**Your point-cloud folder**")
    st.code(str(CLOUDS), language=None)
    st.caption("Training and test objects are under modelnet40/. Uploaded originals are saved under uploads/.")
    with st.expander("Supported classes"):
        classes_path = ROOT / "models" / "class_names.txt"
        if not classes_path.exists():
            classes_path = ROOT / "data" / "modelnet40_ply_hdf5_2048" / "shape_names.txt"
        st.write(" · ".join(classes_path.read_text().splitlines()))

if not CHECKPOINT.exists():
    st.info("The first model checkpoint is being trained. Refresh this page after an epoch finishes.")
    st.stop()
predictor = load_model(CHECKPOINT.stat().st_mtime_ns)
if not metrics:
    st.warning("Training is in progress. This page uses the current best validation checkpoint.")

left, right = st.columns([1, 1.6], gap="large")
payload, filename, truth, sample_path = None, None, None, None
with left:
    mode = st.radio("Choose an input", ["Upload a point cloud", "Try a test object"], horizontal=True)
    if mode == "Upload a point cloud":
        uploaded = st.file_uploader("Drop your object point cloud here",
                                    type=["ply", "pcd", "xyz", "txt", "csv", "npy", "npz"])
        st.caption("PLY (ASCII/binary), ASCII PCD, whitespace XYZ/TXT, numeric CSV or NumPy arrays. Maximum 50 MB.")
        if uploaded:
            payload, filename = uploaded.getvalue(), uploaded.name
            if len(payload) > 50 * 1024 * 1024:
                st.error("Please upload a file smaller than 50 MB.")
                st.stop()
    else:
        available = examples()
        if available:
            truth = st.selectbox("Ground-truth category", list(available),
                                index=list(available).index("chair") if "chair" in available else 0)
            number = st.selectbox("Test object", range(len(available[truth])), format_func=lambda x: f"Example {x + 1}")
            sample_path = available[truth][number]
            payload, filename = sample_path.read_bytes(), sample_path.name
            st.caption("Examples come from the held-out test split; the selected category is ground truth.")
            st.download_button("Download this PLY", payload, filename, mime="application/octet-stream")
        else:
            st.info("To add test examples, run download_dataset.py and then export_clouds.py. You can upload your own cloud now.")
    up_axis = st.selectbox("Cloud's upright axis", ["Y (ModelNet default)", "Z", "X"])
    st.caption("Use the upright axis of your source cloud. ModelNet objects are aligned with Y up.")

if payload is None:
    with right:
        st.info("Upload an object or choose a test example to see its 3D preview and prediction.")
else:
    try:
        original = read_cloud(payload, filename)
        points = original.copy()
        if up_axis == "Z":
            points = points[:, [0, 2, 1]]
            points[:, 2] *= -1
        elif up_axis == "X":
            points = points[:, [1, 0, 2]]
            points[:, 0] *= -1
        tick = time.perf_counter()
        result = predictor.predict(points)
        duration = (time.perf_counter() - tick) * 1000
        if mode == "Upload a point cloud":
            digest = hashlib.sha256(payload).hexdigest()[:16]
            target = CLOUDS / "uploads" / f"{digest}{Path(filename).suffix.lower()}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(payload)
            result["saved_cloud"] = str(target)
        with left:
            st.divider()
            st.caption("PREDICTED OBJECT")
            st.subheader(result["predicted_class"].replace("_", " ").title())
            st.metric("Model score", f"{result['model_score']:.1%}")
            st.caption("Softmax score; it is not a calibrated probability of correctness.")
            for item in result["top_predictions"][:3]:
                st.progress(item["score"], text=f"{item['class'].replace('_', ' ')} · {item['score']:.1%}")
            if truth:
                st.write(f"Ground truth: **{truth}** · " + ("Correct" if result["predicted_class"] == truth else "Incorrect"))
            if "saved_cloud" in result:
                st.caption("Original file saved locally:")
                st.code(result["saved_cloud"], language=None)
            st.download_button("Download prediction JSON", json.dumps(result, indent=2),
                               "prediction.json", mime="application/json")
        with right:
            a, b, c = st.columns(3)
            a.metric("Points", f"{len(points):,}")
            b.metric("Sampled", f"{result['sampled_points']:,}")
            c.metric("Time", f"{duration:.0f} ms")
            preview = points
            if len(preview) > 15000:
                preview = preview[np.random.default_rng(0).choice(len(preview), 15000, replace=False)]
            fig = go.Figure(go.Scatter3d(x=preview[:, 0], y=preview[:, 1], z=preview[:, 2], mode="markers",
                                        marker=dict(size=2.5, color=preview[:, 1], colorscale="Tealgrn", opacity=.9),
                                        hovertemplate="x %{x:.3f}<br>y %{y:.3f}<br>z %{z:.3f}<extra></extra>"))
            fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0),
                              paper_bgcolor="#0b1220", scene=dict(aspectmode="data", bgcolor="#0b1220",
                              xaxis_title="X", yaxis_title="Y (up)", zaxis_title="Z",
                              camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=1.5, y=.9, z=1.5))))
            st.plotly_chart(fig, width="stretch")
            st.caption("Drag to rotate · Scroll to zoom · Double-click to reset")
    except (ValueError, TypeError, KeyError, OSError, UnicodeError, IndexError, EOFError, PlyParseError) as error:
        st.error(f"Could not read this cloud: {error}")

st.divider()
st.caption("This proof of concept assigns one of 40 known categories to a single object. "
           "It has not been trained on railway bogie components or full scenes; unfamiliar inputs can still receive a high score.")
