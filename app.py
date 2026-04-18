"""
FreshScan — Fresh/Rotten Fruit Classifier
Streamlit Web App v5 — Balanced Layout
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import plotly.graph_objects as go
import cv2
import io
import base64
import time

# ===========================================================================
# Configuration
# ===========================================================================

CLASS_NAMES = [
    "freshapples", "freshbanana", "freshoranges",
    "rottenapples", "rottenbanana", "rottenoranges"
]
CLASS_DISPLAY = {
    "freshapples"  : ("Apple",  "Fresh",  "fresh"),
    "freshbanana"  : ("Banana", "Fresh",  "fresh"),
    "freshoranges" : ("Orange", "Fresh",  "fresh"),
    "rottenapples" : ("Apple",  "Rotten", "rotten"),
    "rottenbanana" : ("Banana", "Rotten", "rotten"),
    "rottenoranges": ("Orange", "Rotten", "rotten"),
}
GRADCAM_LAYERS = {
    "MobileNetV2"   : "out_relu",
    "EfficientNetB0": "top_activation",
}
IMG_SIZE = (224, 224)

# ===========================================================================
# Page Config
# ===========================================================================

st.set_page_config(
    page_title="FreshScan",
    page_icon="F",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Kanit:wght@400;600;800&family=Sarabun:wght@400;500&display=swap');
    html, body, [class*="css"] { font-family: 'Sarabun', sans-serif; }
    [data-testid="collapsedControl"], section[data-testid="stSidebar"] { display: none; }

    /* expand container width */
    .block-container { max-width: 1100px !important; padding: 2rem 3rem !important; }

    .main-title {
        font-family: 'Kanit', sans-serif;
        font-size: 2.6rem; font-weight: 800; text-align: center;
        background: linear-gradient(135deg, #1a9c3e, #f39c12, #e74c3c);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title { text-align:center; color:#7f8c8d; font-size:0.95rem; margin-bottom:1.2rem; }

    /* settings box */
    .settings-row {
        background: #f5f7fa;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
    }

    .card-fresh {
        background: linear-gradient(135deg, #eafaf1, #d5f5e3);
        border-left: 5px solid #2ecc71; border-radius: 12px;
        padding: 1rem 1.4rem; margin: 0.5rem 0;
    }
    .card-rotten {
        background: linear-gradient(135deg, #fef9e7, #fadbd8);
        border-left: 5px solid #e74c3c; border-radius: 12px;
        padding: 1rem 1.4rem; margin: 0.5rem 0;
    }
    .card-recommend-yes {
        background: #eafaf1; border: 2px dashed #2ecc71; border-radius: 10px;
        padding: 0.6rem 1rem; margin-top: 0.7rem;
        text-align: center; font-size: 0.92rem; font-weight: 600; color: #1a7a3a;
    }
    .card-recommend-no {
        background: #fdf2f8; border: 2px dashed #e74c3c; border-radius: 10px;
        padding: 0.6rem 1rem; margin-top: 0.7rem;
        text-align: center; font-size: 0.92rem; font-weight: 600; color: #922b21;
    }
    .result-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    }
    .img-caption {
        font-family: 'Kanit', sans-serif; font-size: 0.82rem;
        font-weight: 600; color: #777; text-align: center; margin-bottom: 4px;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        font-family: 'Kanit', sans-serif; font-size: 1rem;
        font-weight: 700; border-radius: 10px; width: 100%;
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        font-size: 0.82rem; border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# Session State
# ===========================================================================

for k, v in {
    "img_bytes"    : None,
    "show_uploader": True,
    "analysis_done": False,
    "result"       : None,
    "batch_results": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ===========================================================================
# Load Models
# ===========================================================================

@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    with tf.device('/CPU:0'):
        for name, path in {
            "MobileNetV2"   : "models/best_mobilenetv2.h5",
            "EfficientNetB0": "models/best_efficientnetb0.h5",
        }.items():
            try:
                models[name] = keras.models.load_model(path, compile=False)
            except Exception as e:
                st.warning(f"Failed to load {name}: {e}")
    return models

models = load_models()
if models:
    st.toast(f"Models loaded: {', '.join(models.keys())}")

# ===========================================================================
# Core Functions
# ===========================================================================

def preprocess(img):
    arr = np.array(img.convert("RGB").resize(IMG_SIZE)) / 255.0
    return tf.cast(np.expand_dims(arr, axis=0), tf.float32)

def predict_single(model, img_tensor):
    with tf.device('/CPU:0'):
        probs = model.predict(img_tensor, verbose=0)[0]
    return CLASS_NAMES[int(np.argmax(probs))], float(np.max(probs)), probs

def make_gradcam_heatmap(img_array, model, model_name, pred_index=None):
    try:
        base_model      = model.get_layer(index=1)
        last_conv_layer = base_model.get_layer(GRADCAM_LAYERS[model_name])
        conv_model      = keras.Model(inputs=base_model.input, outputs=last_conv_layer.output)

        with tf.device('/CPU:0'):
            with tf.GradientTape() as tape:
                conv_out = conv_model(img_array, training=False)
                tape.watch(conv_out)
                x = conv_out
                for layer in model.layers[2:]:
                    try:    x = layer(x, training=False)
                    except: x = layer(x)
                if pred_index is None:
                    pred_index = int(tf.argmax(x[0]))
                score = x[:, pred_index]
            grads   = tape.gradient(score, conv_out)
            pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.nn.relu(tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])).numpy()

        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap
    except Exception as e:
        st.warning(f"Grad-CAM error: {type(e).__name__}")
        return np.zeros((7, 7))

def overlay_gradcam(img, heatmap, alpha=0.45):
    w, h    = img.size
    hm      = cv2.applyColorMap(np.uint8(255 * cv2.resize(heatmap, (w, h))), cv2.COLORMAP_JET)
    hm      = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    blended = (np.array(img.convert("RGB")) * (1 - alpha) + hm * alpha).astype(np.uint8)
    return Image.fromarray(blended)

def prob_chart(probs):
    fig = go.Figure(go.Bar(
        x    = [p * 100 for p in probs],
        y    = [f"{CLASS_DISPLAY[c][0]} ({CLASS_DISPLAY[c][1]})" for c in CLASS_NAMES],
        orientation  = 'h',
        marker_color = ["#2ecc71" if "fresh" in c else "#e74c3c" for c in CLASS_NAMES],
        text         = [f"{p*100:.1f}%" for p in probs],
        textposition = 'outside',
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 118], title="Probability (%)"),
        height=250, margin=dict(l=10, r=55, t=10, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def img_to_b64(img: Image.Image, max_size: int = 400) -> str:
    """ PIL Image base64 string HTML"""
    img = img.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()

def fixed_img_html(img: Image.Image, height: int = 220) -> str:
    """ HTML <img> fixed object-fit: contain"""
    b64 = img_to_b64(img)
    return (
        f"<div style='width:100%;height:{height}px;background:rgba(255,255,255,0.05);"
        f"border-radius:10px;overflow:hidden;display:flex;"
        f"align-items:center;justify-content:center;margin-bottom:6px;'>"
        f"<img src='data:image/jpeg;base64,{b64}' "
        f"style='max-width:100%;max-height:{height}px;"
        f"object-fit:contain;'/></div>"
    )

def scroll_down():
    components.html("""<script>
        window.parent.document.querySelector('section.main').scrollTo(
            {top: 99999, behavior: 'smooth'});
    </script>""", height=0)

# ===========================================================================
# Header
# ===========================================================================

st.markdown('<div class="main-title">FreshScan</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">AI-powered Fruit Freshness Classifier · Apple · Banana · Orange</div>',
    unsafe_allow_html=True
)
st.divider()

# ===========================================================================
# Tabs
# ===========================================================================

tab_single, tab_batch = st.tabs([
    "Single Mode",
    "Batch Mode",
])

# ============================================================
# TAB 1: SINGLE MODE
# ============================================================

with tab_single:

    # ── 1. UPLOAD ─────────────────────────────────────────────────────────
    if st.session_state.show_uploader:
        up = st.file_uploader(
            "Upload fruit image (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            key="single_upload"
        )
        if up:
            st.session_state.img_bytes     = up.read()
            st.session_state.show_uploader = False
            st.session_state.analysis_done = False
            st.session_state.result        = None
            st.rerun()

    # ── 2. ──────────────────────────────────────────────────────
    if st.session_state.img_bytes:
        img = Image.open(io.BytesIO(st.session_state.img_bytes))

        # () | Settings ()
        col_img, col_settings = st.columns([1, 1.1], gap="large")

        with col_img:
            st.markdown('<div class="img-caption">Uploaded Image</div>', unsafe_allow_html=True)
            st.image(img, use_container_width=True)
            # —
            _, btn_col, _ = st.columns([1, 2, 1])
            with btn_col:
                if st.button("Remove & Upload New", key="btn_del", use_container_width=True):
                    st.session_state.img_bytes     = None
                    st.session_state.show_uploader = True
                    st.session_state.analysis_done = False
                    st.session_state.result        = None
                    st.rerun()

        with col_settings:
            st.markdown("#### Settings")
            model_choice = st.selectbox("Model", list(models.keys()), key="model_sel")
            show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True, key="gcam")
            gradcam_alpha = st.slider(
                "Heatmap Intensity", 0.2, 0.8, 0.45, 0.05,
                disabled=not show_gradcam, key="alpha"
            )
            if show_gradcam:
                st.caption("Red = high focus · Blue = low focus")

            st.markdown("<br>", unsafe_allow_html=True)

            # — settings
            _, btn_center, _ = st.columns([1, 3, 1])
            with btn_center:
                clicked = st.button("Analyze", type="primary", key="btn_go", use_container_width=True)

        if clicked:
            model      = models[model_choice]
            img_tensor = preprocess(img)

            with st.spinner("Analyzing..."):
                t0 = time.time()
                pred_class, confidence, all_probs = predict_single(model, img_tensor)
                pred_idx   = CLASS_NAMES.index(pred_class)
                elapsed_ms = (time.time() - t0) * 1000
                cam_img    = overlay_gradcam(img,
                                make_gradcam_heatmap(img_tensor, model, model_choice, pred_idx),
                                alpha=gradcam_alpha) if show_gradcam else None

            st.session_state.result = {
                "pred_class": pred_class, "confidence": confidence,
                "all_probs" : all_probs,  "elapsed_ms": elapsed_ms,
                "cam_img"   : cam_img,    "model_name": model_choice,
            }
            st.session_state.analysis_done = True
            st.rerun()

    # ── 5. ────────────────────────────────────────────────────────
    if st.session_state.analysis_done and st.session_state.result:
        r = st.session_state.result
        fruit_emoji, status_th, state = CLASS_DISPLAY[r["pred_class"]]
        is_fresh     = state == "fresh"
        card_class   = "card-fresh"  if is_fresh else "card-rotten"
        status_icon  = "[FRESH]"    if is_fresh else "[ROTTEN]"
        status_color = "#1a7a3a"     if is_fresh else "#922b21"

        st.divider()

        # | Grad-CAM
        if r["cam_img"]:
            c_orig, c_cam = st.columns(2, gap="medium")
            with c_orig:
                st.markdown('<div class="img-caption">Original Image</div>', unsafe_allow_html=True)
                st.image(img, use_container_width=True)
            with c_cam:
                st.markdown('<div class="img-caption">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                st.image(r["cam_img"], use_container_width=True)
        else:
            _, cm, _ = st.columns([1, 2, 1])
            with cm:
                st.markdown('<div class="img-caption">Original Image</div>', unsafe_allow_html=True)
                st.image(img, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # | Probability
        c_res, c_chart = st.columns(2, gap="medium")

        with c_res:
            # 1 — (HTML div + )
            bg_color     = "#eafaf1" if is_fresh else "#fef9e7"
            border_color = "#2ecc71" if is_fresh else "#e74c3c"
            st.markdown(f"""
                <div style='background:{bg_color};border:1px solid {border_color};
                            border-left:5px solid {border_color};border-radius:12px;
                            padding:1rem 1.2rem;margin-bottom:0.6rem;'>
                    <div style='font-size:0.78rem;color:#888;margin-bottom:4px;'>
                        {r['model_name']} &nbsp;·&nbsp;
                        <code>{r['pred_class']}</code> &nbsp;·&nbsp; {r['elapsed_ms']:.0f} ms
                    </div>
                    <div style='font-family:Kanit,sans-serif;font-size:2rem;
                                font-weight:800;color:{status_color};'>
                        {fruit_emoji} {status_th}
                    </div>
                </div>""", unsafe_allow_html=True)

            # 2 — Confidence (HTML div + custom progress bar)
            conf_pct = r['confidence'] * 100
            bar_bg   = "#2ecc71" if is_fresh else "#e74c3c"
            st.markdown(f"""
                <div style='background:{bg_color};border:1px solid {border_color};
                            border-left:5px solid {border_color};border-radius:12px;
                            padding:1rem 1.2rem;margin-bottom:0.6rem;'>
                    <div style='font-size:0.82rem;color:#888;margin-bottom:2px;'>
                        Confidence Score
                    </div>
                    <div style='font-family:Kanit,sans-serif;font-size:1.8rem;
                                font-weight:700;color:{status_color};margin-bottom:8px;'>
                        {conf_pct:.1f}%
                    </div>
                    <div style='background:#e0e0e0;border-radius:99px;height:10px;width:100%;'>
                        <div style='background:{bar_bg};width:{conf_pct:.1f}%;
                                    height:10px;border-radius:99px;
                                    transition:width 0.5s ease;'>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

            # 3 — (HTML div + )
            recommend_text = "Recommended for harvest / sale" if is_fresh else "Not recommended for harvest / sale"
            rec_bg     = "#eafaf1" if is_fresh else "#fdf2f8"
            rec_border = "#2ecc71" if is_fresh else "#e74c3c"
            st.markdown(f"""
                <div style='background:{rec_bg};border:2px dashed {rec_border};
                            border-radius:10px;padding:0.8rem 1rem;margin-top:0.4rem;
                            text-align:center;'>
                    <span style='font-family:Kanit,sans-serif;font-size:1rem;
                                 font-weight:700;color:{status_color};'>
                        {recommend_text}
                    </span>
                </div>""", unsafe_allow_html=True)

        with c_chart:
            with st.container(border=True):
                st.markdown("**Probability by Class**")
                st.plotly_chart(prob_chart(r["all_probs"]), use_container_width=True)

        scroll_down()

# ============================================================
# TAB 2: BATCH MODE
# ============================================================

with tab_batch:

    # Session state init batch
    if "batch_show_uploader" not in st.session_state:
        st.session_state.batch_show_uploader = True
    if "batch_files" not in st.session_state:
        st.session_state.batch_files = []

    # ── Uploader ─────────────────────────────────────────────────
    if st.session_state.batch_show_uploader:
        up_batch = st.file_uploader(
            "Upload multiple images (Ctrl/Cmd + click)",
            type=["jpg","jpeg","png"],
            accept_multiple_files=True,
            key="batch_up"
        )
        if up_batch:
            st.session_state.batch_files = [
                {"name": f.name, "bytes": f.read()} for f in up_batch
            ]
            st.session_state.batch_show_uploader = False
            st.session_state.batch_results = None
            st.rerun()

    # ── ────────────────────────────────────────────────
    batch_files = st.session_state.get("batch_files", [])
    if batch_files:
        images = [Image.open(io.BytesIO(f["bytes"])) for f in batch_files]
        n_imgs = len(images)

        col_grid, col_settings = st.columns([1.6, 1], gap="large")

        with col_grid:
            st.markdown('<div class="img-caption">Uploaded Image</div>', unsafe_allow_html=True)
            n_cols    = min(n_imgs, 4)
            grid_cols = st.columns(n_cols, gap="small")
            for i, img in enumerate(images):
                with grid_cols[i % n_cols]:
                    st.markdown(fixed_img_html(img, height=180), unsafe_allow_html=True)
                    fname = batch_files[i]["name"]
                    st.markdown(
                        f"<div style='text-align:center;font-size:0.72rem;color:#aaa;"
                        f"margin-top:-4px;overflow:hidden;text-overflow:ellipsis;"
                        f"white-space:nowrap;'>{fname}</div>",
                        unsafe_allow_html=True
                    )
            st.markdown("<br>", unsafe_allow_html=True)
            _, del_col, _ = st.columns([1, 2, 1])
            with del_col:
                if st.button("Remove & Upload New", key="btn_batch_del", use_container_width=True):
                    st.session_state.batch_files = []
                    st.session_state.batch_show_uploader = True
                    st.session_state.batch_results = None
                    st.rerun()

        with col_settings:
            st.markdown("#### Settings")
            batch_model       = st.selectbox("Model", list(models.keys()), key="bm")
            batch_show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True, key="batch_gcam")
            batch_gradcam_alpha = st.slider(
                "Heatmap Intensity", 0.2, 0.8, 0.45, 0.05,
                disabled=not batch_show_gradcam, key="batch_alpha"
            )
            if batch_show_gradcam:
                st.caption("Red = high focus · Blue = low focus")
            st.markdown(
                f"<div style='font-size:0.88rem;color:#888;margin-top:0.4rem;'>"
                f"Selected: <strong>{n_imgs} image(s)</strong></div>",
                unsafe_allow_html=True
            )
            st.markdown("<br>", unsafe_allow_html=True)
            _, btn_col, _ = st.columns([1, 3, 1])
            with btn_col:
                clicked_batch = st.button(
                    "Analyze", type="primary",
                    key="btn_b", use_container_width=True
                )

        # ── ─────────────────────────────────────────────
        if clicked_batch:
            model   = models[batch_model]
            results = []
            bar     = st.progress(0, text="Processing...")
            for i, (img, f) in enumerate(zip(images, batch_files)):
                t0             = time.time()
                img_tensor     = preprocess(img)
                pc, conf, probs = predict_single(model, img_tensor)
                pred_idx       = CLASS_NAMES.index(pc)
                ms             = (time.time() - t0) * 1000
                fe, st_th, state = CLASS_DISPLAY[pc]

                cam_img = None
                if batch_show_gradcam:
                    heatmap = make_gradcam_heatmap(img_tensor, model, batch_model, pred_idx)
                    cam_img = overlay_gradcam(img, heatmap, alpha=batch_gradcam_alpha)

                results.append({
                    "File": f["name"], "Fruit": fe, "Status": st_th,
                    "Class": pc, "Confidence (%)": round(conf*100, 2),
                    "Time (ms)": round(ms, 1),
                    "Recommendation": "Recommended" if state=="fresh" else "Not Recommended",
                    "_state": state, "_conf": conf,
                    "_probs": probs.tolist(), "_cam": cam_img,
                })
                bar.progress((i+1)/n_imgs, text=f"Processing {i+1}/{n_imgs}...")
            bar.empty()
            st.session_state.batch_results = results
            st.toast(f"Done! {n_imgs} images analyzed.")
            st.rerun()

        # ── ────────────────────────────────────────────────
        if st.session_state.batch_results:
            results = st.session_state.batch_results
            st.divider()
            st.markdown("#### Results per Image")

            for i, (img, r) in enumerate(zip(images, results)):
                is_f     = r["_state"] == "fresh"
                bg       = "#eafaf1" if is_f else "#fef9e7"
                border_c = "#2ecc71" if is_f else "#e74c3c"
                text_c   = "#1a7a3a" if is_f else "#922b21"
                rec_bg   = "#eafaf1" if is_f else "#fdf2f8"
                rec      = "Recommended" if is_f else "Not Recommended"
                bar_w    = r["_conf"] * 100
                probs    = r["_probs"]
                cam_img  = r["_cam"]

                with st.container(border=True):
                    st.markdown(f"**{r['File']}**")

                    # Row 1: Original | Grad-CAM
                    if cam_img:
                        c_orig, c_cam = st.columns(2, gap="medium")
                        with c_orig:
                            st.markdown('<div class="img-caption">Original Image</div>', unsafe_allow_html=True)
                            st.image(img, use_container_width=True)
                        with c_cam:
                            st.markdown('<div class="img-caption">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                            st.image(cam_img, use_container_width=True)
                    else:
                        _, cm, _ = st.columns([1, 2, 1])
                        with cm:
                            st.image(img, use_container_width=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    # Row 2: Result cards | Probability chart
                    c_res, c_chart = st.columns(2, gap="medium")

                    with c_res:
                        # Card 1 — Result
                        st.markdown(
                            f"<div style='background:{bg};border:1px solid {border_c};"
                            f"border-left:5px solid {border_c};border-radius:12px;"
                            f"padding:0.8rem 1rem;margin-bottom:0.5rem;'>"
                            f"<div style='font-size:0.75rem;color:#888;'>{r['Class']}</div>"
                            f"<div style='font-family:Kanit,sans-serif;font-size:1.6rem;"
                            f"font-weight:800;color:{text_c};'>{r['Fruit']} — {r['Status']}</div>"
                            f"</div>", unsafe_allow_html=True
                        )
                        # Card 2 — Confidence
                        st.markdown(
                            f"<div style='background:{bg};border:1px solid {border_c};"
                            f"border-left:5px solid {border_c};border-radius:12px;"
                            f"padding:0.8rem 1rem;margin-bottom:0.5rem;'>"
                            f"<div style='font-size:0.75rem;color:#888;'>Confidence Score</div>"
                            f"<div style='font-family:Kanit,sans-serif;font-size:1.6rem;"
                            f"font-weight:700;color:{text_c};margin-bottom:6px;'>{bar_w:.1f}%</div>"
                            f"<div style='background:#e0e0e0;border-radius:99px;height:8px;'>"
                            f"<div style='background:{border_c};width:{bar_w:.1f}%;"
                            f"height:8px;border-radius:99px;'></div></div></div>",
                            unsafe_allow_html=True
                        )
                        # Card 3 — Recommendation
                        st.markdown(
                            f"<div style='background:{rec_bg};border:2px dashed {border_c};"
                            f"border-radius:10px;padding:0.6rem 1rem;text-align:center;'>"
                            f"<span style='font-family:Kanit,sans-serif;font-size:0.9rem;"
                            f"font-weight:700;color:{text_c};'>{rec}</span></div>",
                            unsafe_allow_html=True
                        )

                    with c_chart:
                        st.markdown("**Probability by Class**")
                        st.plotly_chart(prob_chart(probs), use_container_width=True, key=f"chart_{i}")

            st.divider()
            st.markdown("#### Summary Table")
            df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
            st.dataframe(df, use_container_width=True, hide_index=True,
                column_config={"Confidence (%)": st.column_config.ProgressColumn(
                    "Confidence (%)", min_value=0, max_value=100, format="%.1f%%")})

            total = len(df)
            nf    = (df["Status"]=="Fresh").sum()
            nr    = total - nf
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Total", f"{total} images")
            m2.metric("Fresh",  f"{nf} images", f"{nf/total*100:.0f}%")
            m3.metric("Rotten", f"{nr} images", f"{nr/total*100:.0f}%", delta_color="inverse")
            m4.metric("Avg Speed", f"{df['Time (ms)'].mean():.0f} ms/image")

            buf = io.StringIO()
            df.to_csv(buf, index=False, encoding="utf-8-sig")
            _, dl_col, _ = st.columns([1, 2, 1])
            with dl_col:
                st.download_button(
                    "Download Results as CSV",
                    buf.getvalue().encode("utf-8-sig"),
                    f"freshscan_batch_{batch_model.lower()}.csv",
                    "text/csv", type="primary", use_container_width=True
                )
            scroll_down()

