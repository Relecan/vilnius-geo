"""Shared utilities: paths, classes, device, seeding, transforms, model, Grad-CAM."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SAMPLES = ROOT / "samples"
DOCS = ROOT / "docs"

for _p in (DATA, RAW, RAW / "tiles", IMAGES, MODELS, RESULTS, RESULTS / "failures", SAMPLES, DOCS):
    _p.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS / "resnet18_vilnius.pt"
METRICS_PATH = RESULTS / "metrics.json"
MANIFEST_PATH = DATA / "manifest.csv"

# ---------------------------------------------------------------------------
# Classes — the final list is written by Phase 2 to results/classes.json.
# Fall back to the 8 target classes until then.
# ---------------------------------------------------------------------------
TARGET_CLASSES = [
    "Senamiestis", "Naujamiestis", "Žvėrynas", "Šnipiškės",
    "Antakalnis", "Žirmūnai", "Fabijoniškės", "Pašilaičiai",
]
_CLASSES_FILE = RESULTS / "classes.json"


def get_classes() -> list[str]:
    if _CLASSES_FILE.exists():
        return json.loads(_CLASSES_FILE.read_text())["classes"]
    return list(TARGET_CLASSES)


def set_classes(classes: list[str]) -> None:
    _CLASSES_FILE.write_text(json.dumps({"classes": list(classes)}, ensure_ascii=False, indent=2))


CLASSES = get_classes()

# Geocoded demo venue (Cyber City, Švitrigailos g. 34). Verified in Phase 3.
CYBER_CITY_LATLON = (54.6745, 25.2637)

# Projections
CRS_WGS84 = "EPSG:4326"
CRS_LKS94 = "EPSG:3346"  # metric, Lithuania

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device(log: bool = True):
    import torch

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if log:
        print(f"[common] device = {dev}")
    return dev


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def train_transforms(img_size: int = IMG_SIZE):
    from torchvision import transforms as T

    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.3, 0.3, 0.3, 0.05),
        T.RandomGrayscale(p=0.05),
        T.RandomApply([T.GaussianBlur(5)], p=0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transforms(img_size: int = IMG_SIZE):
    from torchvision import transforms as T

    return T.Compose([
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(num_classes: int, pretrained: bool = True):
    import torch.nn as nn
    from torchvision import models

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_trained_model(path: Path = MODEL_PATH, device=None):
    """Load the trained checkpoint. Returns (model, meta dict)."""
    import torch

    device = device or get_device(log=False)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt


# ---------------------------------------------------------------------------
# Grad-CAM (last conv block of ResNet = layer4). ~30 lines, hooks only.
# ---------------------------------------------------------------------------
class GradCAM:
    def __init__(self, model, target_layer=None):
        import torch  # noqa: F401

        self.model = model
        self.target_layer = target_layer or model.layer4
        self.activations = None
        self.gradients = None
        self._fh = self.target_layer.register_forward_hook(self._fwd)
        self._bh = self.target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.activations = out.detach()

    def _bwd(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        """input_tensor: (1,3,H,W). Returns (cam HxW in [0,1], class_idx, probs)."""
        import torch
        import torch.nn.functional as F

        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # GAP over grads
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs

    def close(self):
        self._fh.remove()
        self._bh.remove()


def overlay_cam(pil_img, cam, alpha: float = 0.45):
    """Overlay a Grad-CAM heatmap (HxW in [0,1]) on a PIL image. Returns a PIL image."""
    import matplotlib.cm as cm
    import numpy as np
    from PIL import Image

    img = pil_img.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype("uint8")).resize(img.size, Image.BILINEAR)
    heat = (cm.jet(np.asarray(cam_img) / 255.0)[:, :, :3] * 255).astype("uint8")
    blended = (np.asarray(img) * (1 - alpha) + heat * alpha).astype("uint8")
    return Image.fromarray(blended)


def load_env_token() -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    tok = os.environ.get("MLY_TOKEN", "")
    if not tok or not tok.startswith("MLY|"):
        raise RuntimeError("MLY_TOKEN missing or malformed in .env")
    return tok
