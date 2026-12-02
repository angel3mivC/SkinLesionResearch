"""
Modelo B (SimCLR + fine-tuning, MEL vs NV) con explicaciones TCAV por imagen.

Ejecutar:  python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""
import base64
import io
import pickle
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import resnet50

from image_processing import preprocess_pil_image

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "model_b_simclr_finetuned_full.pth"
CAV_PATH = BASE / "models" / "trained_cavs.pkl"

TCAV_LAYER_INDEX = 6          # encoder.features[6] == layer3 de ResNet50 (1024 canales)
MIN_CAV_ACCURACY = 0.70       # mismo umbral que el notebook de TCAV
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MEL_INDEX = 1                 # labels: {'NV': 0, 'MEL': 1}

CONCEPT_LABELS_ES = {
    "pigment_network": "Red pigmentada",
    "blue_whitish_veil": "Velo azul-blanquecino",
    "vascular_structures": "Estructuras vasculares",
    "streaks": "Estrías (streaks)",
    "dots_and_globules": "Puntos y glóbulos",
    "pigmentation": "Pigmentación",
    "regression_structures": "Estructuras de regresión",
}


# --- Misma arquitectura que en el entrenamiento (las llaves del .pth dependen de esto) ---
class ResNet50Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet50(weights=None)
        self.features = nn.Sequential(*list(base.children())[:-1])  # hasta avgpool
        self.out_dim = base.fc.in_features

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


class LinearClassifier(nn.Module):
    def __init__(self, encoder, num_classes=2, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, num_classes))

    def forward(self, x):
        return self.classifier(self.encoder(x))


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = LinearClassifier(ResNet50Encoder(), num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(DEVICE).eval()


def load_cavs():
    with open(CAV_PATH, "rb") as f:
        raw = pickle.load(f)
    cavs = {}
    for name, item in raw.items():
        vec = np.asarray(item["cav"], dtype=np.float32).reshape(-1)
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        cavs[name] = {
            "vec": torch.from_numpy(vec).to(DEVICE),
            "accuracy": float(item["accuracy"]),
        }
    return cavs


model = load_model()
cavs = load_cavs()
assert all(c["vec"].numel() == 1024 for c in cavs.values()), "Los CAV deben ser de layer3 (1024 dims)."

_holder = {}
model.encoder.features[TCAV_LAYER_INDEX].register_forward_hook(lambda m, i, o: _holder.__setitem__("act", o))
_lock = threading.Lock()  # el hook comparte estado: una inferencia a la vez

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

app = FastAPI(title="Modelo B - MEL vs NV con TCAV")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {
        "ok": True,
        "device": str(DEVICE),
        "concepts": list(cavs),
        "preprocessing": ["shades_of_gray", "dull_razor", "resize_224", "imagenet_norm"],
    }


def _encode_data_url(img: Image.Image, max_side: int = 900) -> str:
    """Codifica una imagen PIL a Data URL JPEG para mostrar la comparativa en el navegador."""
    out = img.copy()
    if max(out.size) > max_side:
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.post("/predict")
async def predict(file: UploadFile = File(...), apply_processing: bool = Form(True)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "La imagen pesa más de 15 MB.")
    try:
        raw_img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "No se pudo leer la imagen. Usa JPG o PNG.")

    if apply_processing:
        model_img, proc_meta = preprocess_pil_image(raw_img)
        proc_meta["applied"] = True
        processed_data_url = _encode_data_url(model_img)
    else:
        model_img = raw_img
        proc_meta = {
            "applied": False,
            "shades_of_gray_p": None,
            "dull_razor_kernel": None,
            "dull_razor_threshold": None,
            "hair_removed_pct": 0.0,
        }
        processed_data_url = None

    x = preprocess(model_img).unsqueeze(0).to(DEVICE)

    with _lock, torch.enable_grad():
        logits = model(x)
        acts = _holder["act"]                                   # (1, 1024, 14, 14)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu()
        p_nv, p_mel = float(probs[0]), float(probs[1])
        pred_idx = MEL_INDEX if p_mel >= 0.5 else 0
        grad_mel = torch.autograd.grad(logits[0, MEL_INDEX], acts, retain_graph=(pred_idx != MEL_INDEX))[0]
        grad_pred = grad_mel if pred_idx == MEL_INDEX else torch.autograd.grad(logits[0, pred_idx], acts)[0]
        g = grad_mel.mean(dim=(2, 3))[0].detach()               # (1024,) igual que el notebook TCAV
        weights = grad_pred.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))[0].detach().cpu().numpy()

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam = cam / cam_max
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    g_norm = float(g.norm()) + 1e-12

    concepts = []
    for name, c in cavs.items():
        deriv = float(g @ c["vec"])                             # derivada direccional del logit MEL
        concepts.append({
            "id": name,
            "label": CONCEPT_LABELS_ES.get(name, name),
            "derivative": deriv,
            "alignment": deriv / g_norm,                        # en [-1, 1]
            "pushes_to": "MEL" if deriv > 0 else "NV",
            "cav_accuracy": c["accuracy"],
            "reliable": c["accuracy"] >= MIN_CAV_ACCURACY,
        })
    concepts.sort(key=lambda d: abs(d["alignment"]), reverse=True)

    return {
        "prediction": "MEL" if p_mel >= 0.5 else "NV",
        "prob_mel": p_mel,
        "prob_nv": p_nv,
        "concepts": concepts,
        "heatmap": np.round(cam, 4).tolist(),
        "heatmap_target": "MEL" if pred_idx == MEL_INDEX else "NV",
        "processed_image": processed_data_url,
        "preprocessing": proc_meta,
    }
