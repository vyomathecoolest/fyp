"""Chest X-ray research demo (Flask). Image-only EfficientNet-B0 trained on NIH ChestX-ray14.
Research prototype only: not a medical device, not for diagnosis."""
import base64, io, os, sys
import numpy as np
import cv2
import torch, torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from flask import Flask, jsonify, render_template, request

DISEASES = ['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax',
            'Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia']
RARE = {'Hernia','Pneumonia','Fibrosis','Emphysema'}
WEIGHTS = os.environ.get('MODEL_PATH', os.path.join(os.path.dirname(__file__), 'model.pth'))
MAX_MB = 15

class Net(nn.Module):                         # identical to the training script, image-only variant
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        self.backbone.classifier = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 14))
    def forward(self, x): return self.head(self.backbone(x))

TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
model, load_error = None, None
def load():
    global model, load_error
    load_error = None
    if not os.path.exists(WEIGHTS):
        load_error = f"Model file not found: {WEIGHTS}. Put the trained model.pth next to app.py."; return
    try:
        m = Net(); m.load_state_dict(torch.load(WEIGHTS, map_location='cpu')); m.eval(); model = m
    except Exception as e:
        load_error = f"Could not load model weights: {e}"
load()


BILINEAR = getattr(Image, 'Resampling', Image).BILINEAR
def degrade(gray, s):
    """Simulated degradation on a 224x224 grayscale uint8 array. s in [0,1]; s=1 equals the project's experiments
    (contrast 0.6, 5-px line blur, noise sd 0.05, JPEG quality 30)."""
    if s <= 0: return gray
    rng = np.random.RandomState(1234)
    x = gray.astype(np.float32) / 255.0
    x = 0.5 + (x - 0.5) * (1 - 0.4 * s)
    L = 1 + int(round(4 * s))
    k = np.zeros((L, L), np.float32); k[L // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), float(rng.choice([0, 45, 90, 135])), 1.0)
    k = cv2.warpAffine(k, M, (L, L)); k /= max(float(k.sum()), 1e-6)
    x = cv2.filter2D(x, -1, k)
    x = np.clip(x + rng.normal(0, 0.05 * s, x.shape).astype(np.float32), 0, 1)
    q = int(round(100 - 70 * s))
    ok, enc = cv2.imencode('.jpg', (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

def restore(gray):
    """Classical restoration used in the project: non-local-means denoising, CLAHE, unsharp mask."""
    x = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    x = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(x)
    return cv2.addWeighted(x, 1.5, cv2.GaussianBlur(x, (0, 0), 1.5), -0.5, 0)

def to_tensor(gray):
    return TF(Image.fromarray(gray).convert('RGB')).unsqueeze(0)

def png_b64(img):
    b = io.BytesIO(); img.save(b, 'PNG'); return base64.b64encode(b.getvalue()).decode()

def jet(v):                                    # v in [0,1] -> RGB, no matplotlib needed
    r = np.clip(1.5 - np.abs(4*v - 3), 0, 1); g = np.clip(1.5 - np.abs(4*v - 2), 0, 1); b = np.clip(1.5 - np.abs(4*v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)

def gradcams(x, base):
    """Grad-CAM for every disease on the last convolutional block."""
    store = {}
    layer = model.backbone.features[-1]
    h = layer.register_forward_hook(lambda m, i, o: store.__setitem__('a', o))
    logits = model(x); h.remove()
    probs = torch.sigmoid(logits)[0].detach().numpy()
    acts = store['a']; out = []
    for k in range(14):
        g, = torch.autograd.grad(logits[0, k], acts, retain_graph=True)
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts).sum(1))[0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)) / 255.0
        heat = Image.fromarray(jet(cam)); ov = Image.blend(base.convert('RGB'), heat, 0.45)
        out.append(png_b64(ov))
    return probs, out

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_MB * 1024 * 1024

@app.route('/')
def index(): return render_template('index.html', load_error=load_error)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None: return jsonify(error=load_error), 503
    f = request.files.get('image')
    if not f: return jsonify(error='No image uploaded.'), 400
    try:
        img = Image.open(f.stream); img.load(); img = img.convert('L')
    except Exception:
        return jsonify(error='That file could not be read as an image. Use PNG or JPEG.'), 400
    try:
        sev = float(request.form.get('severity', 0)); sev = min(max(sev, 0.0), 1.0)
    except ValueError:
        sev = 0.0
    do_restore = request.form.get('restore') == '1'
    gray = np.array(img.resize((224, 224), BILINEAR))
    with torch.no_grad():
        clean = torch.sigmoid(model(to_tensor(gray)))[0].numpy()
    proc = degrade(gray, sev)
    if do_restore and sev > 0: proc = restore(proc)
    base = Image.fromarray(proc).resize((448, 448), BILINEAR).convert('RGB')
    with torch.enable_grad():
        probs, cams = gradcams(to_tensor(proc), base)
    rows = [dict(disease=d.replace('_', ' '), p=float(p), clean=float(c), rare=d in RARE, cam=cam)
            for d, p, c, cam in zip(DISEASES, probs, clean, cams)]
    return jsonify(rows=rows, severity=sev, restored=bool(do_restore and sev > 0))

if __name__ == '__main__':
    app.run(host=os.environ.get('HOST','127.0.0.1'), port=int(os.environ.get('PORT', 5000)), debug=False)
