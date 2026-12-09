"""Kur čia? — Streamlit app. Guess the Vilnius district from a street photo.

CPU-only inference, no Mapillary token, no server-side network calls.
Theme (colours, fonts) lives in .streamlit/config.toml.
"""
from __future__ import annotations

import csv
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
SURE = 0.60       # top guess at or above this -> "Confident"
NOT_SURE = 0.35   # below this -> "Not sure"

ACCENT = (168, 35, 43)     # same red as primaryColor in config.toml
PALE = (246, 232, 214)     # low end of the map colour ramp

st.set_page_config(page_title="Kur čia? · Vilnius districts", page_icon="📍", layout="wide")

CSS = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1080px; padding-top: 2.2rem;}
[data-testid="stImage"] img {border-radius: 1rem;}
.eyebrow {font-size: .78rem; letter-spacing: .16em; text-transform: uppercase;
          color: #A8232B; font-weight: 600;}
.hero-title {font-family: 'Fraunces', serif; font-weight: 600; font-size: 3.6rem;
             line-height: 1.02; margin: .25rem 0 .5rem; color: #1F1B16;}
.hero-sub {color: #5C554B; font-size: 1.08rem; max-width: 42rem; margin: 0;}
.stats {display: flex; gap: .6rem; flex-wrap: wrap; margin: 1.2rem 0 1.4rem;}
.stat {background: #FFFDF9; border: 1px solid #E0D8CA; border-radius: .8rem; padding: .5rem .95rem;}
.stat b {display: block; font-family: 'Fraunces', serif; font-size: 1.3rem; font-weight: 600;}
.stat span {font-size: .76rem; color: #8A8174;}
.card {background: #FFFDF9; border: 1px solid #E0D8CA; border-radius: 1rem; padding: 1.4rem 1.5rem;}
.label {font-size: .74rem; letter-spacing: .14em; text-transform: uppercase;
        color: #8A8174; font-weight: 600;}
.guess-name {font-family: 'Fraunces', serif; font-size: 2.7rem; font-weight: 600;
             line-height: 1.08; color: #1F1B16; margin: .2rem 0 .45rem;}
.chip {display: inline-block; padding: .2rem .7rem; border-radius: 999px;
       font-size: .8rem; font-weight: 600;}
.chip-sure {background: #E3EFE5; color: #245C36;}
.chip-mid {background: #F6EAD0; color: #7A5410;}
.chip-unsure {background: #EEE8DD; color: #5C554B;}
.bars {margin-top: 1.3rem;}
.bar-row {margin: .7rem 0;}
.bar-head {display: flex; justify-content: space-between; font-size: .95rem;}
.bar-head span {color: #5C554B; font-variant-numeric: tabular-nums;}
.bar-track {height: .5rem; background: #EEE8DD; border-radius: 999px; overflow: hidden; margin-top: .3rem;}
.bar-fill {height: 100%; background: #A8232B; border-radius: 999px;}
.bar-fill.dim {background: #D9A6A2;}
.truth {margin-top: 1.2rem; padding-top: 1rem; border-top: 1px dashed #E0D8CA; font-size: .95rem;}
.ok {color: #245C36; font-weight: 600;}
.miss {color: #A8232B; font-weight: 600;}
.empty {border: 1.5px dashed #D8CFBF; border-radius: 1rem; padding: 2.4rem 1.5rem;
        text-align: center; color: #8A8174; background: #FBF9F5;}
.foot {color: #8A8174; font-size: .8rem; line-height: 1.6;}
.foot a {color: #8A8174;}
</style>
"""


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


@st.cache_data
def load_samples() -> list[dict]:
    labels_csv = SAMPLES / "labels.csv"
    if not labels_csv.exists():
        return []
    with labels_csv.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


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


# "inferno"-like colour stops (black → purple → red → orange → pale yellow); no matplotlib needed
HEAT_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
HEAT_RGB = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=np.float32)


def overlay(img: Image.Image, cam, width: int = 720):
    """Heatmap on the photo at its own aspect ratio; cold areas stay see-through."""
    base = ImageOps.exif_transpose(img).convert("RGB")
    height = round(width * base.height / base.width)
    base = np.asarray(base.resize((width, height)), dtype=np.float32)
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize((width, height), Image.BILINEAR)
    c = np.asarray(cam_img, dtype=np.float32) / 255.0
    heat = np.stack([np.interp(c, HEAT_STOPS, HEAT_RGB[:, k]) for k in range(3)], axis=-1)
    alpha = (0.1 + 0.65 * c)[..., None]
    return Image.fromarray((base * (1 - alpha) + heat * alpha).astype("uint8"))


# --------------------------------------------------------------------------- map
def ramp(t: float, alpha: int) -> list[int]:
    return [round(PALE[k] + (ACCENT[k] - PALE[k]) * t) for k in range(3)] + [alpha]


def district_map(classes, probs):
    import pydeck as pdk

    gj = load_geojson()
    if gj is None:
        return None
    pmap = {c: float(p) for c, p in zip(classes, probs)}
    top, pmax = max(pmap, key=pmap.get), max(pmap.values())
    features = []
    for feat in gj["features"]:
        name = feat["properties"].get("short", "")
        p = pmap.get(name)
        props = {"label": name, "fill": [210, 204, 194, 35], "line": [150, 140, 128, 160], "lw": 10}
        if p is not None:
            props.update(label=f"{name}: {p:.0%}", fill=ramp(p / pmax, int(70 + 150 * p / pmax)),
                         line=[90, 20, 25, 230] if name == top else [150, 140, 128, 180],
                         lw=200 if name == top else 15)  # metres, clamped to 0.6-3 px below
        features.append({**feat, "properties": props})
    polygons = pdk.Layer(
        "GeoJsonLayer", {"type": "FeatureCollection", "features": features},
        pickable=True, stroked=True, filled=True,
        get_fill_color="properties.fill", get_line_color="properties.line",
        get_line_width="properties.lw", line_width_min_pixels=0.6, line_width_max_pixels=3,
    )
    view = pdk.ViewState(latitude=54.712, longitude=25.262, zoom=10.9)
    return pdk.Deck(layers=[polygons], initial_view_state=view,
                    map_provider="carto", map_style="light", tooltip={"text": "{label}"})


# --------------------------------------------------------------------------- UI pieces
def hero(arch: str, metrics: dict, n_classes: int):
    test = metrics.get(METRIC_KEY[arch], {}).get("test", {})
    stats = [(str(n_classes), "districts")]
    if test.get("test_top1"):
        stats.append((f"{test['test_top1']:.0%}", "right on first guess"))
    if test.get("test_top3"):
        stats.append((f"{test['test_top3']:.0%}", "right within top 3"))
    stats.append((ARCH_NAME[arch].split()[0], ARCH_NAME[arch].split()[-1]))
    tiles = "".join(f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats)
    st.markdown(
        '<div class="eyebrow">Vilnius · street-photo geolocation</div>'
        '<div class="hero-title">Kur čia?</div>'
        '<p class="hero-sub">Show it a photo of a Vilnius street and it guesses which district '
        "(seniūnija) it was taken in — from just the buildings, trees and roads in the picture.</p>"
        f'<div class="stats">{tiles}</div>',
        unsafe_allow_html=True,
    )


def draw_sample():
    rows = load_samples()
    current = st.session_state.get("pick")
    st.session_state["pick"] = random.choice([r for r in rows if r != current] or rows)


def pick_photo():
    """Returns (PIL image or None, true district or None)."""
    modes = ["🎲  Random test photo", "⬆️  Upload", "📷  Camera"]
    mode = st.segmented_control("Photo source", modes, default=modes[0],
                                label_visibility="collapsed") or modes[0]
    if mode == modes[1]:
        up = st.file_uploader("Upload a street photo", type=["jpg", "jpeg", "png", "heic"],
                              label_visibility="collapsed")
        return (Image.open(up) if up else None), None
    if mode == modes[2]:
        shot = st.camera_input("Take a photo", label_visibility="collapsed")
        return (Image.open(shot) if shot else None), None
    if not load_samples():
        st.warning("No bundled sample photos found.")
        return None, None
    if "pick" not in st.session_state:
        draw_sample()
    st.button("🎲  Another photo", on_click=draw_sample, type="primary")
    pick = st.session_state["pick"]
    return Image.open(SAMPLES / pick["file"]), pick["district"]


def guess_card(classes, probs, order, true_label):
    top = order[0]
    p = probs[top]
    if p >= SURE:
        chip = '<span class="chip chip-sure">Confident</span>'
    elif p >= NOT_SURE:
        chip = '<span class="chip chip-mid">Fairly sure</span>'
    else:
        chip = '<span class="chip chip-unsure">Not sure — could be any of the top three</span>'
    rows = "".join(
        f'<div class="bar-row"><div class="bar-head"><b>{classes[i]}</b><span>{probs[i]:.0%}</span></div>'
        f'<div class="bar-track"><div class="bar-fill{"" if rank == 0 else " dim"}" '
        f'style="width:{probs[i] * 100:.1f}%"></div></div></div>'
        for rank, i in enumerate(order[:3])
    )
    truth = ""
    if true_label:
        verdict = ('<span class="ok">✓ correct</span>' if classes[top] == true_label
                   else '<span class="miss">missed</span>')
        truth = f'<div class="truth">Actually taken in <b>{true_label}</b> &nbsp;{verdict}</div>'
    st.markdown(
        f'<div class="card"><div class="label">Best guess</div>'
        f'<div class="guess-name">{classes[top]}</div>{chip}'
        f'<div class="bars"><div class="label">Top 3</div>{rows}</div>{truth}</div>',
        unsafe_allow_html=True,
    )


def footer(arch: str):
    st.divider()
    st.markdown(
        f'<div class="foot">{ARCH_NAME[arch]} fine-tuned on Vilnius street photos · '
        f'<a href="{GITHUB_URL}">GitHub</a><br>'
        "Street-level imagery © Mapillary contributors, CC BY-SA 4.0. "
        "District borders © OpenStreetMap contributors. Basemap © CARTO.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- page
st.html(CSS)

metrics = load_metrics()
arch = metrics.get("app_model", "resnet18")  # the model with the best validation score
if not (ROOT / "models" / f"{arch}_vilnius.pt").exists():
    st.error("Model file not found. Train the model first (src/p6_train.py).")
    st.stop()

net, ckpt = load_model(arch)
classes = ckpt["classes"]
img_size = ckpt.get("img_size", 224)
if isinstance(img_size, int):
    img_size = (img_size, img_size)

hero(arch, metrics, len(classes))
image, true_label = pick_photo()

if image is None:
    st.markdown('<div class="empty">Add a street photo above — it works best outdoors, '
                "at street level, with buildings in view.</div>", unsafe_allow_html=True)
else:
    x = preprocess(image, img_size)
    with torch.no_grad():
        probs = torch.softmax(net(x), 1)[0].numpy()
    order = np.argsort(-probs)

    col_photo, col_guess = st.columns([1.3, 1], gap="large")
    with col_photo:
        st.image(ImageOps.exif_transpose(image), width="stretch")
    with col_guess:
        guess_card(classes, probs, order, true_label)

    deck = district_map(classes, probs)
    if deck is not None:
        st.subheader("Where it thinks you are")
        st.caption("Darker red = more likely. Hover a district for its exact score.")
        st.pydeck_chart(deck, height=460)

    st.subheader("What the model looked at")
    if st.toggle("Show Grad-CAM heatmap"):
        col_cam, col_note = st.columns([1.3, 1], gap="large")
        col_cam.image(overlay(image, grad_cam(net, x, int(order[0]))), width="stretch")
        col_note.caption(f"Brighter areas mattered more for the guess **{classes[order[0]]}**. "
                         "Often it is building fronts, roofs or the street itself — "
                         "not cars or people.")

footer(arch)
