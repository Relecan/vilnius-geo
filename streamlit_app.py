"""Kur čia? — Streamlit app. Guess the Vilnius district from a street photo.

CPU-only inference, no Mapillary token, no network calls.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parent
GEOJSON_PATH = ROOT / "data" / "districts_app.geojson"
METRICS_PATH = ROOT / "results" / "metrics.json"
SAMPLES = ROOT / "samples"
GITHUB_URL = "https://github.com/Relecan/vilnius-geo"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NOT_SURE = 0.35

st.set_page_config(page_title="Kur čia?", page_icon="📍", layout="centered")


# --------------------------------------------------------------------------- model
ARCH_NAME = {"resnet18": "ResNet-18 CNN", "convnext_t": "ConvNeXt-T CNN", "swin_t": "Swin-T transformer"}
METRIC_KEY = {"resnet18": "cnn_resnet18", "convnext_t": "cnn", "swin_t": "transformer"}


@st.cache_resource
def load_model(arch: str):
    import torchvision

    ckpt = torch.load(ROOT / "models" / f"{arch}_vilnius.pt", map_location="cpu", weights_only=False)
    n = len(ckpt["classes"])
    if arch == "swin_t":
        net = torchvision.models.swin_t(weights=None)
        net.head = torch.nn.Linear(net.head.in_features, n)
    elif arch == "convnext_t":
        net = torchvision.models.convnext_tiny(weights=None)
        net.classifier[2] = torch.nn.Linear(net.classifier[2].in_features, n)
    else:
        net = torchvision.models.resnet18(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, n)
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    net.eval()
    return net, ckpt


@st.cache_data
def load_geojson():
    if GEOJSON_PATH.exists():
        return json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def preprocess(img: Image.Image, size) -> torch.Tensor:
    """Same as training: squeeze the whole photo to [height, width]."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    h, w = size
    img = img.resize((w, h), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return torch.tensor(a.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)


def grad_cam(net, x, class_idx):
    acts, grads = {}, {}

    def fwd(m, i, o):
        acts["v"] = o.detach()

    def bwd(m, gi, go):
        grads["v"] = go[0].detach()

    # last (B, C, H, W) feature map: ResNet layer4 / ConvNeXt features / Swin permute
    layer = net.layer4 if hasattr(net, "layer4") else net.features if hasattr(net, "classifier") else net.permute
    h1 = layer.register_forward_hook(fwd)
    h2 = layer.register_full_backward_hook(bwd)
    net.zero_grad()
    out = net(x)
    out[0, class_idx].backward()
    h1.remove(); h2.remove()
    w = grads["v"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["v"]).sum(1, keepdim=True))[0, 0].numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay(img: Image.Image, cam, size: int):
    import matplotlib.cm as cm

    base = ImageOps.exif_transpose(img).convert("RGB").resize((size, size))
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize((size, size), Image.BILINEAR)
    heat = (cm.jet(np.asarray(cam_img) / 255.0)[:, :, :3] * 255).astype("uint8")
    blend = (np.asarray(base) * 0.55 + heat * 0.45).astype("uint8")
    return Image.fromarray(blend)


def district_map(classes, probs):
    import pydeck as pdk

    gj = load_geojson()
    if gj is None:
        return None
    pmap = {c: float(p) for c, p in zip(classes, probs)}
    for feat in gj["features"]:
        name = feat["properties"].get("short", "")
        p = pmap.get(name)
        if p is None:
            feat["properties"]["fill"] = [200, 200, 200, 40]
        else:
            feat["properties"]["fill"] = [220, 20, 60, int(40 + 180 * p)]
        feat["properties"]["label"] = f"{name}: {p:.0%}" if p is not None else name
    layer = pdk.Layer(
        "GeoJsonLayer", gj, pickable=True, stroked=True, filled=True,
        get_fill_color="properties.fill",
        get_line_color=[80, 80, 80], line_width_min_pixels=0.5,
    )
    view = pdk.ViewState(latitude=54.687, longitude=25.28, zoom=10)
    return pdk.Deck(layers=[layer], initial_view_state=view,
                    tooltip={"text": "{label}"}, map_style=None)


# --------------------------------------------------------------------------- UI
st.title("Kur čia? 📍 Which Vilnius district is this?")
st.caption("Show it a photo of a Vilnius street and it guesses which district (seniūnija) "
           "it was taken in — among 8 districts it was trained on.")

metrics = load_metrics()
arch = metrics.get("app_model", "resnet18")  # the model with the best validation score
if not (ROOT / "models" / f"{arch}_vilnius.pt").exists():
    st.error("Model file not found. Train the model first (src/p6_train.py).")
    st.stop()

net, ckpt = load_model(arch)
classes = ckpt["classes"]
img_size = ckpt.get("img_size", 224)

tab_upload, tab_camera = st.tabs(["⬆️ Upload / 🎲 Random", "📷 Camera"])
image = None
true_label = None

with tab_upload:
    up = st.file_uploader("Upload a street photo (jpg, png, heic)",
                          type=["jpg", "jpeg", "png", "heic"])
    if up is not None:
        image = Image.open(up)
    if st.button("🎲 Random test photo"):
        labels_csv = SAMPLES / "labels.csv"
        if labels_csv.exists():
            import csv
            rows = list(csv.DictReader(labels_csv.open(encoding="utf-8")))
            pick = random.choice(rows)
            image = Image.open(SAMPLES / pick["file"])
            true_label = pick["district"]
            st.session_state["true_label"] = true_label
        else:
            st.warning("No bundled samples found.")

with tab_camera:
    cam_img = st.camera_input("Take a photo")
    if cam_img is not None:
        image = Image.open(cam_img)

if image is not None:
    st.image(ImageOps.exif_transpose(image), caption="Your photo", width="stretch")
    x = preprocess(image, img_size)
    with torch.no_grad():
        probs = torch.softmax(net(x), 1)[0].numpy()
    order = np.argsort(-probs)
    top1 = order[0]

    st.subheader("Guess")
    if probs[top1] < NOT_SURE:
        st.info("Not sure — could be any of these three.")
    for i in order[:3]:
        st.write(f"**{classes[i]}** — {probs[i]:.0%}")
        st.progress(float(probs[i]))

    if true_label or st.session_state.get("true_label"):
        tl = true_label or st.session_state.get("true_label")
        ok = "✅" if classes[top1] == tl else "❌"
        st.write(f"True answer: **{tl}** {ok}")

    deck = district_map(classes, probs)
    if deck is not None:
        st.subheader("Map (redder = more likely)")
        st.pydeck_chart(deck)

    if st.toggle("Show what the model looked at (Grad-CAM)"):
        cam = grad_cam(net, x, int(top1))
        st.image(overlay(image, cam, 320), caption="Grad-CAM heatmap",
                 width="stretch")

# --------------------------------------------------------------------------- footer
test_top1 = metrics.get(METRIC_KEY[arch], {}).get("test", {}).get("test_top1")
foot = f"{ARCH_NAME[arch]} fine-tuned on Vilnius."
if test_top1:
    foot += f" Test top-1 accuracy: {test_top1:.0%}."
st.divider()
st.caption(foot)
st.caption("Street-level imagery © Mapillary contributors, CC BY-SA 4.0. "
           "District borders © OpenStreetMap contributors.")
st.caption(f"[GitHub]({GITHUB_URL})")
