# main.py
# ─────────────────────────────────────────────────────────────────
#  Brain Tumor Classification — Web Interface
#  With Smart MRI Validation Filter
#  Direct Custom Objects Patch Loading (Fast Start)
# ─────────────────────────────────────────────────────────────────

import os
import json
import tempfile
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Importing TensorFlow takes 10-30 s (longer on the first run after a reboot).
# Say so first, so the launcher log is not silent while it happens.
print("[..] Importing TensorFlow (10-30 seconds) ...", flush=True)
import numpy as np
from flask import Flask, render_template_string, request, jsonify
import tensorflow as tf
print("[OK] TensorFlow imported", flush=True)
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────
BASE_DIR           = os.path.dirname(os.path.abspath(__file__))
MODEL_JSON_PATH    = os.path.join(BASE_DIR, "models", "class_labels.json")
MODEL_WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "brain_tumor_model.h5")
UPLOAD_FOLDER      = os.path.join(BASE_DIR, "uploads")

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# ─────────────────────────────────────────────────────────────────
#  MRI FILTER SETTINGS
# ─────────────────────────────────────────────────────────────────
ENABLE_MRI_FILTER        = True
MRI_MAX_COLOR_DIFF       = 18.0
MRI_MIN_STD_DEV          = 15.0
MRI_MAX_STD_DEV          = 120.0
MRI_MIN_DARK_RATIO       = 0.08
MRI_MAX_BRIGHT_RATIO     = 0.75
MRI_MIN_EDGE_DENSITY     = 0.02
MRI_MAX_EDGE_DENSITY     = 0.55
MRI_DARK_PIXEL_THRESHOLD = 30.0
MRI_EDGE_PIXEL_THRESHOLD = 30.0
MRI_BLANK_STD_THRESHOLD  = 5.0
CONFIDENCE_THRESHOLD     = 50.0
BAD_IMAGE_MSG            = "Could not read this image. Please upload a valid JPG or PNG file."


# ─────────────────────────────────────────────────────────────────
#  READ CONFIG
# ─────────────────────────────────────────────────────────────────
def load_config():
    try:
        with open(MODEL_JSON_PATH, 'r') as f:
            cfg = json.load(f)
    except FileNotFoundError:
        print(f"[WARN] Config file not found at {MODEL_JSON_PATH}, using defaults")
        cfg = {}
    except json.JSONDecodeError as e:
        print(f"[WARN] Config file is invalid JSON: {e}, using defaults")
        cfg = {}

    classes  = cfg.get('classes', ['glioma', 'meningioma', 'notumor', 'pituitary'])
    img_size = cfg.get('img_size', 224)

    if isinstance(img_size, int):
        img_size = (img_size, img_size)
    else:
        img_size = tuple(img_size)

    print(f"[OK] Classes   : {classes}")
    print(f"[OK] Image size: {img_size}")
    return classes, img_size


# ─────────────────────────────────────────────────────────────────
#  CUSTOM OBJECTS — Fix Keras version mismatch
# ─────────────────────────────────────────────────────────────────
class CompatDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

class CompatConv2D(tf.keras.layers.Conv2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

class CompatDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

class CompatBatchNormalization(tf.keras.layers.BatchNormalization):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        kwargs.pop('synchronized', None)
        super().__init__(*args, **kwargs)

class CompatRescaling(tf.keras.layers.Rescaling):
    def __init__(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

CUSTOM_OBJECTS = {
    'Dense'             : CompatDense,
    'Conv2D'            : CompatConv2D,
    'DepthwiseConv2D'   : CompatDepthwiseConv2D,
    'BatchNormalization': CompatBatchNormalization,
    'Rescaling'         : CompatRescaling,
}


# ─────────────────────────────────────────────────────────────────
#  LOAD MODEL — Direct Custom Objects Patch (No wasted attempts)
# ─────────────────────────────────────────────────────────────────
def load_model():
    try:
        print("[..] Loading model with custom objects patch ...")
        # compile=False: the app only predicts, so skip rebuilding the
        # optimizer and loss used in training (faster load, same results).
        m = tf.keras.models.load_model(
            MODEL_WEIGHTS_PATH,
            custom_objects=CUSTOM_OBJECTS,
            compile=False
        )
        print(f"[OK] Loaded (Custom objects patch)  in:{m.input_shape}  out:{m.output_shape}")
        return m
    except Exception as e:
        print(f"[ERR] Model load failed: {e}")
        print("[TIP] Try: pip install --upgrade tensorflow")
        return None


CLASS_LABELS, IMG_SIZE = load_config()
model                  = load_model()

DISPLAY = {
    'glioma'    : 'Glioma',
    'meningioma': 'Meningioma',
    'notumor'   : 'No Tumor',
    'pituitary' : 'Pituitary',
}


# ─────────────────────────────────────────────────────────────────
#  GRAD-CAM — Explainable AI
# ─────────────────────────────────────────────────────────────────
# The model is Sequential([ResNet50V2 base, pooling/dense head]). In Keras 3 a
# Sequential loaded from .h5 has no symbolic `model.output`, so Grad-CAM runs the
# nested base (a Functional model) to get its last conv feature map, then feeds
# that through the head layers by hand inside the GradientTape.
def split_base_and_head(model):
    for i, layer in enumerate(model.layers):
        if hasattr(layer, 'layers'):
            return layer, model.layers[i + 1:]
    return None, []

GRADCAM_BASE, GRADCAM_HEAD = split_base_and_head(model) if model else (None, [])
if GRADCAM_BASE is not None:
    print(f"[OK] Grad-CAM feature layer: {GRADCAM_BASE.name} output {GRADCAM_BASE.output.shape}")
else:
    print("[WARN] No nested base model found for Grad-CAM")


def generate_gradcam(img_array, model):
    if GRADCAM_BASE is None:
        return None
    try:
        x = tf.convert_to_tensor(img_array, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_out = GRADCAM_BASE(x, training=False)
            tape.watch(conv_out)
            preds = conv_out
            for layer in GRADCAM_HEAD:
                preds = layer(preds, training=False)
            pred_idx = tf.argmax(preds[0])
            class_channel = preds[:, pred_idx]
        grads = tape.gradient(class_channel, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"  [WARN] Grad-CAM failed: {e}")
        return None


def apply_heatmap(orig_img_array, heatmap, alpha=0.4):
    import io, base64
    heatmap_resized = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (orig_img_array.shape[1], orig_img_array.shape[0]), Image.BILINEAR
        )
    ) / 255.0
    colored = plt.cm.jet(heatmap_resized)[:, :, :3]
    overlay = (1 - alpha) * (orig_img_array / 255.0) + alpha * colored
    overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


# ─────────────────────────────────────────────────────────────────
#  SMART MRI VALIDATION FILTER
# ─────────────────────────────────────────────────────────────────
IMG_CHECK_SIZE = 224

def validate_mri(img_path):
    try:
        with Image.open(img_path) as im:   # close the file even if it is damaged
            pil_img = im.convert("RGB")
        resized = pil_img.resize((IMG_CHECK_SIZE, IMG_CHECK_SIZE))
        arr     = np.array(resized, dtype=np.float32)

        # CHECK 1: Grayscale-like (R ≈ G ≈ B)
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
        diff_rg = np.mean(np.abs(r - g))
        diff_gb = np.mean(np.abs(g - b))
        diff_rb = np.mean(np.abs(r - b))
        color_diff = (diff_rg + diff_gb + diff_rb) / 3.0
        is_grayscale = color_diff < MRI_MAX_COLOR_DIFF

        # CHECK 2: Contrast (standard deviation)
        gray    = np.mean(arr, axis=2)
        std_dev = float(np.std(gray))
        has_good_contrast = MRI_MIN_STD_DEV < std_dev < MRI_MAX_STD_DEV

        # CHECK 3: Dark pixel ratio
        total_pixels = gray.size
        dark_pixels  = np.sum(gray < MRI_DARK_PIXEL_THRESHOLD)
        dark_ratio   = dark_pixels / total_pixels
        has_dark_regions = dark_ratio > MRI_MIN_DARK_RATIO

        # CHECK 4: Bright pixel ratio
        bright_pixels = np.sum(gray > 230)
        bright_ratio  = bright_pixels / total_pixels
        not_too_bright = bright_ratio < MRI_MAX_BRIGHT_RATIO

        # CHECK 5: Edge density
        gray_pil     = resized.convert("L")
        edges        = gray_pil.filter(ImageFilter.FIND_EDGES)
        edge_arr     = np.array(edges, dtype=np.float32)
        edge_pixels  = np.sum(edge_arr > MRI_EDGE_PIXEL_THRESHOLD)
        edge_density = edge_pixels / total_pixels
        has_medical_edges = MRI_MIN_EDGE_DENSITY < edge_density < MRI_MAX_EDGE_DENSITY

        # CHECK 6: Not blank
        is_not_blank = std_dev > MRI_BLANK_STD_THRESHOLD

        # SCORING
        checks = {
            "grayscale"     : (is_grayscale,      3),
            "contrast"      : (has_good_contrast,  2),
            "dark_regions"  : (has_dark_regions,   2),
            "not_too_bright": (not_too_bright,     2),
            "medical_edges" : (has_medical_edges,  1),
            "not_blank"     : (is_not_blank,       2),
        }

        score     = sum(w for passed, w in checks.values() if passed)
        max_score = sum(w for _, w in checks.values())

        is_valid = (score >= 8) and is_grayscale

        # Rejection reason
        reason = ""
        if not is_valid:
            if not is_grayscale:
                reason = "This image appears to be a color photograph, not an MRI scan. MRI images are grayscale. Please upload a valid MRI image."
            elif not has_good_contrast:
                reason = "This image lacks the contrast pattern typical of MRI scans. Please upload a valid brain MRI image."
            elif not has_dark_regions:
                reason = "This image is missing the dark background regions typical of MRI scans. Please upload a valid MRI image."
            elif not not_too_bright:
                reason = "This image is too bright to be an MRI scan. It may be a document or screenshot. Please upload a valid MRI image."
            else:
                reason = "This image does not match MRI scan characteristics. Please upload a valid brain MRI image."

        print(f"  [MRI] score:{score}/{max_score}  valid:{is_valid}  color:{color_diff:.1f}  std:{std_dev:.1f}  dark:{dark_ratio:.3f}  bright:{bright_ratio:.3f}  edges:{edge_density:.3f}")

        return is_valid, reason, arr / 255.0

    except Exception as e:
        print(f"  [MRI] could not read image: {e}")
        return False, BAD_IMAGE_MSG, None


# ─────────────────────────────────────────────────────────────────
#  PREDICTION
# ─────────────────────────────────────────────────────────────────
def predict_tumor(img_path, enable_filter=None, conf_threshold=None):
    if enable_filter is None:
        enable_filter = ENABLE_MRI_FILTER
    if conf_threshold is None:
        conf_threshold = CONFIDENCE_THRESHOLD

    # Step 1: MRI Validation (also returns preprocessed array)
    if enable_filter:
        is_valid, reason, img_arr = validate_mri(img_path)
        if not is_valid:
            return None, None, None, reason, None, None
    else:
        img_arr = None

    # Step 2: Load image for model
    if img_arr is not None:
        arr = np.expand_dims(img_arr, axis=0)
        orig_for_cam = (img_arr * 255).astype(np.uint8)
    else:
        img = image.load_img(img_path, target_size=IMG_SIZE)
        img_arr = image.img_to_array(img) / 255.0
        arr = np.expand_dims(img_arr, axis=0)
        orig_for_cam = (img_arr * 255).astype(np.uint8)

    preds = model.predict(arr, verbose=0)[0]
    idx   = int(np.argmax(preds))

    raw_label  = CLASS_LABELS[idx]
    label      = DISPLAY.get(raw_label, raw_label.title())
    confidence = float(preds[idx]) * 100

    probs = {
        DISPLAY.get(CLASS_LABELS[i], CLASS_LABELS[i].title()):
        round(float(preds[i]) * 100, 2)
        for i in range(len(CLASS_LABELS))
    }

    # Step 3: Grad-CAM
    gradcam_b64 = None
    if model is not None:
        heatmap = generate_gradcam(arr, model)
        if heatmap is not None:
            gradcam_b64 = apply_heatmap(orig_for_cam, heatmap)

    # Step 4: Confidence check
    if confidence < conf_threshold:
        return None, None, probs, (
            f"The model is not confident enough ({confidence:.1f}%). "
            f"This may not be a clear brain MRI. Please upload a high-quality brain MRI image."
        ), probs, gradcam_b64

    return label, confidence, probs, None, None, gradcam_b64


# ─────────────────────────────────────────────────────────────────
#  HTML TEMPLATE
# ─────────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Brain Tumor Classification</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --p:#6366f1;--pd:#4f46e5;--pl:#818cf8;
  --sec:#0ea5e9;--ok:#10b981;--err:#ef4444;--warn:#f59e0b;
  --bg:#0f0f23;--card:#1a1a2e;
  --txt:#e2e8f0;--txt2:#94a3b8;--bdr:#2d2d50;
  --gp:rgba(99,102,241,.28);--gs:rgba(16,185,129,.28);
}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--txt);min-height:100vh;overflow-x:hidden}

.bg{position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none}
.bg span{position:absolute;border-radius:50%;animation:blob 22s infinite ease-in-out}
.bg span:nth-child(1){width:640px;height:640px;top:-220px;left:-120px;background:radial-gradient(circle,var(--gp),transparent 70%)}
.bg span:nth-child(2){width:420px;height:420px;top:55%;right:-110px;animation-delay:-7s;background:radial-gradient(circle,rgba(14,165,233,.13),transparent 70%)}
.bg span:nth-child(3){width:520px;height:520px;bottom:-160px;left:35%;animation-delay:-13s;background:radial-gradient(circle,rgba(16,185,129,.09),transparent 70%)}
@keyframes blob{
  0%,100%{transform:translate(0,0)scale(1)}
  25%{transform:translate(55px,-55px)scale(1.12)}
  50%{transform:translate(-35px,35px)scale(.94)}
  75%{transform:translate(45px,22px)scale(1.06)}
}
.wrap{position:relative;z-index:1;max-width:1024px;margin:0 auto;padding:28px 18px}
.hdr{text-align:center;margin-bottom:36px;animation:dn .7s ease-out}
@keyframes dn{from{opacity:0;transform:translateY(-28px)}to{opacity:1;transform:translateY(0)}}
.hdr .ico{font-size:52px;display:inline-block;margin-bottom:10px;background:linear-gradient(135deg,var(--p),var(--sec));-webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:pulse 2.8s ease-in-out infinite}
@keyframes pulse{0%,100%{transform:scale(1)}50%{transform:scale(1.07)}}
.hdr h1{font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#e2e8f0,var(--pl));-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:6px}
.hdr p{color:var(--txt2);font-size:.95rem}
.card{background:var(--card);border:1px solid var(--bdr);border-radius:20px;padding:30px;margin-bottom:22px;animation:up .7s ease-out both;transition:border-color .35s}
.card:hover{border-color:rgba(99,102,241,.4)}
@keyframes up{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:translateY(0)}}
.ct{font-size:1.1rem;font-weight:700;margin-bottom:18px;display:flex;align-items:center;gap:10px}
.ct i{color:var(--pl);width:22px;text-align:center}

.status{display:flex;align-items:center;gap:10px;padding:10px 16px;border-radius:10px;margin-bottom:18px;font-size:.85rem;font-weight:500}
.status.ok{background:rgba(16,185,129,.09);border:1px solid rgba(16,185,129,.28);color:#6ee7b7}
.status.err{background:rgba(239,68,68,.09);border:1px solid rgba(239,68,68,.28);color:#fca5a5}
.pills{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:18px}
.pill{padding:3px 12px;border-radius:20px;font-size:.76rem;font-weight:600;background:rgba(99,102,241,.11);border:1px solid rgba(99,102,241,.28);color:var(--pl)}
.pill.fon{background:rgba(16,185,129,.11);border:1px solid rgba(16,185,129,.28);color:#6ee7b7}

/* Settings */
.st{display:flex;align-items:center;gap:8px;margin-bottom:14px;cursor:pointer;color:var(--txt2);font-size:.83rem;font-weight:600;user-select:none;transition:color .2s}
.st:hover{color:var(--pl)}
.st i{transition:transform .3s}.st.open i{transform:rotate(180deg)}
.spn{display:none;padding:16px 18px;background:rgba(99,102,241,.04);border:1px solid var(--bdr);border-radius:12px;margin-bottom:18px;gap:18px;flex-wrap:wrap}
.spn.show{display:flex;animation:fade .3s ease}
.sg{display:flex;align-items:center;gap:10px}
.sg label{font-size:.82rem;color:var(--txt2);white-space:nowrap}
.sg input[type=range]{width:130px;accent-color:var(--p);cursor:pointer}
.sg .sv{font-size:.82rem;font-weight:700;color:var(--pl);min-width:36px;text-align:right}
.tog{position:relative;width:40px;height:22px;background:var(--bdr);border-radius:11px;cursor:pointer;transition:background .3s;flex-shrink:0}
.tog.on{background:var(--p)}
.tog::after{content:'';position:absolute;top:3px;left:3px;width:16px;height:16px;background:#fff;border-radius:50%;transition:transform .3s}
.tog.on::after{transform:translateX(18px)}

/* Dropzone */
.dz{border:2px dashed var(--bdr);border-radius:14px;padding:40px 22px;text-align:center;cursor:pointer;transition:all .3s;background:rgba(99,102,241,.02)}
.dz:hover,.dz.over{border-color:var(--p);background:rgba(99,102,241,.07);transform:scale(1.01)}
.dz-ico{font-size:40px;color:var(--pl);margin-bottom:10px}
.dz h3{font-size:1.02rem;font-weight:600;margin-bottom:5px}
.dz p{color:var(--txt2);font-size:.85rem}
.bb{display:inline-block;margin-top:12px;padding:8px 24px;background:linear-gradient(135deg,var(--p),var(--pd));color:#fff;border:none;border-radius:9px;font-weight:600;font-size:.87rem;cursor:pointer;transition:all .3s}
.bb:hover{transform:translateY(-2px);box-shadow:0 6px 18px var(--gp)}
#fi{display:none}

/* Preview */
.pw{display:none;margin-top:18px;text-align:center}.pw.show{display:block;animation:fade .4s ease}
@keyframes fade{from{opacity:0}to{opacity:1}}
.pw .img-wrap{display:flex;gap:14px;justify-content:center;flex-wrap:wrap}
.imgb{position:relative;display:inline-block;border-radius:12px;overflow:hidden;box-shadow:0 6px 24px rgba(0,0,0,.38);border:2px solid var(--bdr)}
.imgb img{max-width:280px;max-height:280px;display:block;object-fit:cover}
.imgb .rm{position:absolute;top:6px;right:6px;background:rgba(239,68,68,.88);color:#fff;border:none;width:28px;height:28px;border-radius:50%;cursor:pointer;font-size:12px;display:flex;align-items:center;justify-content:center;transition:all .3s}
.imgb .rm:hover{background:var(--err);transform:scale(1.12)}
.finf{margin-top:8px;color:var(--txt2);font-size:.78rem}

/* Grad-CAM toggle */
.gct{display:none;margin-top:10px;font-size:.8rem;color:var(--pl);cursor:pointer;font-weight:600}
.gct.show{display:inline-block}.gct i{margin-right:5px}

/* Queue */
.qu-area{margin-top:16px;display:none}.qu-area.show{display:block}
.qu-h{display:flex;align-items:center;gap:8px;font-size:.82rem;color:var(--txt2);margin-bottom:8px;cursor:pointer}
.qu-h i{transition:transform .3s}.qu-h.open i{transform:rotate(180deg)}
.qu-l{list-style:none;max-height:120px;overflow-y:auto;padding:4px;display:none;gap:6px;flex-direction:column}
.qu-l.show{display:flex}
.qu-li{display:flex;align-items:center;gap:10px;padding:6px 10px;background:rgba(99,102,241,.04);border-radius:8px;font-size:.78rem}
.qu-li .qn{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.qu-li .qs{font-size:.7rem;color:var(--txt2);min-width:30px;text-align:right}
.qu-li .qr{color:var(--err);cursor:pointer;font-size:.7rem}

.em{display:none;background:rgba(239,68,68,.09);border:1px solid rgba(239,68,68,.28);color:#fca5a5;padding:12px 16px;border-radius:10px;margin-top:12px;font-size:.85rem;text-align:center;line-height:1.6}
.em.show{display:flex;align-items:center;justify-content:center;gap:10px;animation:fade .3s ease}
.em i{font-size:1.1rem;flex-shrink:0}

/* Rejection */
.rejc{display:none;background:linear-gradient(135deg,rgba(239,68,68,.08),rgba(239,68,68,.03));border:1px solid rgba(239,68,68,.3);border-radius:16px;padding:26px;margin-bottom:22px;text-align:center;animation:up .5s ease-out}
.rejc.show{display:block}
.rejc .ri{font-size:46px;margin-bottom:10px;color:#ef4444}
.rejc h3{color:#fca5a5;font-size:1.08rem;margin-bottom:8px;font-weight:700}
.rejc p{color:var(--txt2);font-size:.87rem;line-height:1.7;max-width:500px;margin:0 auto}
.rejc .tip{margin-top:16px;padding:12px 18px;border-radius:10px;background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.2);color:var(--pl);font-size:.8rem;text-align:left;display:inline-block}
.rejc .tip ul{margin:6px 0 0 18px;list-style:disc}
.rejc .tip li{margin-bottom:3px}
.rej-probs{display:none;max-width:520px;margin:20px auto 4px;text-align:left}
.rej-probs.show{display:block}
.rejc .try-btn{display:inline-block;margin-top:16px;padding:9px 26px;background:linear-gradient(135deg,var(--p),var(--pd));color:#fff;border:none;border-radius:10px;font-weight:600;font-size:.87rem;cursor:pointer;transition:all .3s}
.rejc .try-btn:hover{transform:translateY(-2px);box-shadow:0 6px 18px var(--gp)}

/* Buttons row */
.br{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:18px}
.cb{padding:11px 36px;background:linear-gradient(135deg,var(--ok),#059669);color:#fff;border:none;border-radius:11px;font-size:1rem;font-weight:700;cursor:pointer;transition:all .3s;display:none;align-items:center;gap:10px}
.cb.show{display:inline-flex;animation:fade .4s ease}.cb:hover{transform:translateY(-2px);box-shadow:0 6px 18px var(--gs)}.cb:disabled{opacity:.5;cursor:not-allowed;transform:none;box-shadow:none}
.sb{display:none;padding:11px 20px;background:rgba(99,102,241,.12);color:var(--pl);border:1px solid rgba(99,102,241,.3);border-radius:11px;font-size:.88rem;font-weight:600;cursor:pointer;transition:all .3s}
.sb.show{display:inline-flex;align-items:center;gap:8px}.sb:hover{background:rgba(99,102,241,.2)}
.db{display:none;padding:11px 20px;background:rgba(99,102,241,.12);color:var(--pl);border:1px solid rgba(99,102,241,.3);border-radius:11px;font-size:.88rem;font-weight:600;cursor:pointer;transition:all .3s}
.db.show{display:inline-flex;align-items:center;gap:8px}.db:hover{background:rgba(99,102,241,.2)}

.sp{display:none;width:18px;height:18px;border:3px solid rgba(255,255,255,.3);border-top:3px solid #fff;border-radius:50%;animation:rot .8s linear infinite}
.sp.show{display:inline-block}
@keyframes rot{to{transform:rotate(360deg)}}
.rc{display:none}.rc.show{display:block}

/* Results grid */
.rg{display:grid;grid-template-columns:1fr 1fr;gap:22px}
@media(max-width:700px){.rg{grid-template-columns:1fr}}
.badge{text-align:center;padding:26px 30px;background:linear-gradient(135deg,rgba(99,102,241,.13),rgba(14,165,233,.07));border:1px solid var(--p);border-radius:16px;margin-bottom:22px}
.badge .lbl{font-size:.75rem;color:var(--txt2);text-transform:uppercase;letter-spacing:1.5px;font-weight:600;margin-bottom:7px}
.badge .tn{font-size:2rem;font-weight:800;margin-bottom:6px}
.badge .cf{font-size:.95rem;color:var(--ok);font-weight:600}
.c-glioma{color:#ef4444}.c-meningioma{color:#f59e0b}.c-pituitary{color:#8b5cf6}.c-notumor{color:#10b981}

.infobox{padding:16px 20px;border-radius:11px;margin-bottom:22px;border-left:4px solid;font-size:.88rem;line-height:1.7;display:none}
.infobox h4{font-size:.9rem;margin-bottom:6px;display:flex;align-items:center;gap:7px}
.infobox.glioma{background:rgba(239,68,68,.07);border-color:#ef4444}.infobox.meningioma{background:rgba(245,158,11,.07);border-color:#f59e0b}
.infobox.pituitary{background:rgba(139,92,246,.07);border-color:#8b5cf6}.infobox.notumor{background:rgba(16,185,129,.07);border-color:#10b981}
.wb{display:flex;align-items:flex-start;gap:10px;padding:12px 16px;border-radius:10px;margin-bottom:22px;background:rgba(245,158,11,.08);border:1px solid rgba(245,158,11,.3);color:#fcd34d;font-size:.82rem;line-height:1.5}
.wb i{margin-top:2px;flex-shrink:0}
.gcam-wrap{text-align:center;margin-bottom:22px}
.gcam-wrap img{max-width:100%;border-radius:12px;border:2px solid var(--bdr);box-shadow:0 4px 20px rgba(0,0,0,.3)}
.gcam-wrap .gc-label{font-size:.75rem;color:var(--txt2);margin-bottom:6px;font-weight:600;text-transform:uppercase;letter-spacing:1px}

.bars{display:grid;gap:12px}
.barr{display:flex;align-items:center;gap:10px}
.brl{min-width:105px;font-weight:600;font-size:.85rem}
.brt{flex:1;height:26px;background:rgba(255,255,255,.04);border-radius:13px;overflow:hidden}
.brf{height:100%;border-radius:13px;transition:width 1.1s cubic-bezier(.4,0,.2,1);display:flex;align-items:center;justify-content:flex-end;padding-right:8px;font-size:.74rem;font-weight:700;color:#fff}
.brf.glioma{background:linear-gradient(90deg,#dc2626,#ef4444)}
.brf.meningioma{background:linear-gradient(90deg,#d97706,#f59e0b)}
.brf.pituitary{background:linear-gradient(90deg,#7c3aed,#8b5cf6)}
.brf.notumor{background:linear-gradient(90deg,#059669,#10b981)}
.brp{min-width:50px;text-align:right;font-weight:700;font-size:.86rem}

/* History */
.hc{display:none}.hc.show{display:block}
.hl{display:flex;flex-direction:column;gap:8px;max-height:260px;overflow-y:auto}
.hentry{display:flex;align-items:center;gap:12px;padding:10px 14px;background:rgba(99,102,241,.03);border:1px solid var(--bdr);border-radius:10px;transition:background .2s;cursor:pointer}
.hentry:hover{background:rgba(99,102,241,.07)}
.hp-img{width:40px;height:40px;border-radius:6px;object-fit:cover;border:1px solid var(--bdr)}
.hp-info{flex:1;min-width:0}
.hp-name{font-size:.82rem;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hp-result{font-size:.74rem;color:var(--txt2);display:flex;gap:8px;flex-wrap:wrap}
.hp-result .hp-c{font-weight:700}.hp-result .hp-p{color:var(--ok)}
.h-empt{text-align:center;padding:20px;color:var(--txt2);font-size:.82rem}
.h-clr{font-size:.72rem;color:var(--err);cursor:pointer;padding:4px 8px;border-radius:6px;transition:background .2s;white-space:nowrap}
.h-clr:hover{background:rgba(239,68,68,.12)}

.divider{height:1px;background:var(--bdr);margin:22px 0}
.footer{text-align:center;margin-top:38px;padding:16px;color:var(--txt2);font-size:.78rem}
.footer p+p{margin-top:4px}
.kb{font-size:.72rem;color:var(--txt2);text-align:center;margin-top:8px;opacity:.6}

@media(max-width:600px){
  .hdr h1{font-size:1.5rem}.card{padding:18px}.badge .tn{font-size:1.4rem}.brl{min-width:75px;font-size:.78rem}
  .spn{flex-direction:column;gap:10px}.sg input[type=range]{width:100px}
}
</style>
</head>
<body>
<div class="bg"><span></span><span></span><span></span></div>
<div class="wrap">

  <div class="hdr">
    <div class="ico"><i class="fas fa-brain"></i></div>
    <h1>Brain Tumor Classification</h1>
    <p>Upload a brain MRI scan &mdash; AI classifies the tumor type with explainable heatmaps</p>
  </div>

  <!-- Upload Card -->
  <div class="card" id="up-card">
    <div class="ct"><i class="fas fa-cloud-upload-alt"></i> Upload MRI Scan</div>
    <div class="status {{ 'ok' if model_ok else 'err' }}">
      <i class="fas {{ 'fa-check-circle' if model_ok else 'fa-times-circle' }}"></i>
      {% if model_ok %}Model ready &middot; {{ img_size[0] }}&times;{{ img_size[1] }} px &middot; {{ classes|length }} classes
      {% else %}Model failed &mdash; run: <strong>pip install --upgrade tensorflow</strong>{% endif %}
    </div>
    <div class="pills">
      {% for c in classes %}<span class="pill">{{ c }}</span>{% endfor %}
      <span class="pill">{{ img_size[0] }}&times;{{ img_size[1] }}</span>
      {% if filter_on %}<span class="pill fon"><i class="fas fa-shield-alt" style="font-size:.65rem"></i> MRI Filter ON</span>{% endif %}
    </div>

    <!-- Settings -->
    <div class="st" id="st" onclick="toggleSettings()"><i class="fas fa-cog"></i> Settings <i class="fas fa-chevron-down" style="margin-left:auto"></i></div>
    <div class="spn" id="spn">
      <div class="sg"><label>MRI Filter</label><div class="tog on" id="filter-tog" onclick="toggleFilter()"></div></div>
      <div class="sg"><label>Min Confidence</label><input type="range" id="conf-slider" min="0" max="100" value="50" oninput="updateConf(this.value)"><span class="sv" id="conf-val">50%</span></div>
    </div>

    <!-- Drop Zone -->
    <div class="dz" id="dz">
      <div class="dz-ico"><i class="fas fa-file-medical-alt"></i></div>
      <h3>Drag &amp; Drop MRI image here</h3>
      <p>JPG / PNG &middot; Max 16 MB &middot; Grayscale MRI scans only</p>
      <button class="bb" type="button" onclick="document.getElementById('fi').click()"><i class="fas fa-folder-open"></i>&nbsp; Browse Files</button>
      <input type="file" id="fi" accept=".jpg,.jpeg,.png" multiple>
    </div>

    <!-- Preview -->
    <div class="pw" id="pw">
      <div class="img-wrap">
        <div class="imgb"><img id="pi" src="" alt="Preview"><button class="rm" onclick="removeImg()"><i class="fas fa-times"></i></button></div>
      </div>
      <div class="finf" id="finf"></div>
    </div>

    <!-- Queue -->
    <div class="qu-area" id="qu-area">
      <div class="qu-h" onclick="toggleQueue()"><i class="fas fa-chevron-down"></i> Queue (<span id="qcount">0</span>)</div>
      <div class="qu-l" id="qu-l"></div>
    </div>

    <!-- Error -->
    <div class="em" id="em"><i class="fas fa-exclamation-circle"></i><span id="etxt"></span></div>

    <!-- Action Buttons -->
    <div class="br">
      <button class="cb" id="cb" onclick="doClassify()"><i class="fas fa-microscope"></i><span id="bt">Classify</span><div class="sp" id="sp"></div></button>
      <button class="sb" id="sb" onclick="doClassifyAll()"><i class="fas fa-layer-group"></i> Classify All</button>
      <button class="db" id="db" onclick="downloadReport()"><i class="fas fa-download"></i> Report</button>
    </div>
  </div>

  <!-- Rejection -->
  <div class="rejc" id="rejc">
    <div class="ri"><i class="fas fa-times-circle"></i></div>
    <h3 id="rejtitle">Not a Valid MRI Image</h3>
    <p id="rejmsg"></p>
    <div class="rej-probs" id="rej-probs">
      <div class="ct" style="font-size:.92rem;margin-bottom:14px;justify-content:center"><i class="fas fa-chart-bar" style="color:var(--sec)"></i> What the model saw</div>
      <div class="bars" id="rej-bars"></div>
    </div>
    <div class="tip"><strong><i class="fas fa-lightbulb"></i> Tips:</strong>
      <ul><li>Upload a brain MRI scan (T1, T2, FLAIR, contrast-enhanced)</li><li>MRI images are grayscale</li><li>Avoid screenshots, selfies, or non-medical images</li><li>Use clear, high-quality MRI scans</li></ul>
    </div>
    <button class="try-btn" onclick="removeImg()"><i class="fas fa-redo"></i>&nbsp; Try Another Image</button>
  </div>

  <!-- Results -->
  <div class="card rc" id="rc">
    <div class="ct"><i class="fas fa-chart-pie" style="color:var(--ok)"></i> Classification Results</div>
    <div class="rg">
      <div>
        <div class="badge">
          <div class="lbl">AI Diagnosis</div>
          <div class="tn" id="tn">&mdash;</div>
          <div class="cf" id="cf">&mdash;</div>
        </div>
        <div class="infobox" id="ib"></div>
        <div class="gcam-wrap" id="gcam-wrap" style="display:none">
          <div class="gc-label"><i class="fas fa-fire"></i> Grad-CAM Heatmap</div>
          <img id="gcam-img" src="" alt="Grad-CAM">
        </div>
        <div class="wb"><i class="fas fa-exclamation-triangle"></i><span><strong>Disclaimer:</strong> Research &amp; educational use only. Consult a medical professional for clinical decisions.</span></div>
      </div>
      <div>
        <div class="ct" style="font-size:.92rem;margin-bottom:14px"><i class="fas fa-chart-bar" style="color:var(--sec)"></i> Probabilities</div>
        <div class="bars" id="bars"></div>
      </div>
    </div>
  </div>

  <!-- History -->
  <div class="card hc" id="hc">
    <div class="ct"><i class="fas fa-history" style="color:var(--sec)"></i> Classification History <span style="font-size:.72rem;font-weight:400;color:var(--txt2);margin-left:auto" id="hcount"></span></div>
    <div class="hl" id="hl"></div>
  </div>

  <div class="footer">
    <p>🧠 Brain Tumor Classification &middot; TensorFlow &middot; Grad-CAM Explainable AI</p>
    <p>Glioma &middot; Meningioma &middot; No Tumor &middot; Pituitary</p>
    <p class="kb">⌨ Ctrl+O Open &middot; Enter Classify &middot; Esc Clear &middot; D Download Report</p>
  </div>
</div>

<script>
const INFO={
  'Glioma':{cls:'glioma',icon:'⚠️',txt:'<strong>Glioma</strong> originates from glial cells. Ranges from slow-growing (Grade I) to aggressive (Grade IV / Glioblastoma). Treatment: surgery, radiation, chemotherapy.'},
  'Meningioma':{cls:'meningioma',icon:'🔶',txt:'<strong>Meningioma</strong> arises from meninges. ~90% benign and slow-growing. Treatment: monitoring, surgery, or radiosurgery.'},
  'No Tumor':{cls:'notumor',icon:'✅',txt:'<strong>No abnormal mass detected.</strong> MRI shows no visible tumor. Always consult a doctor for full evaluation.'},
  'Pituitary':{cls:'pituitary',icon:'🟣',txt:'<strong>Pituitary tumor</strong> grows in the pituitary gland. Most are benign adenomas. Can disrupt hormones. Treatment: medication, surgery, or radiation.'}
};

let selFile=null, queue=[], history=[], lastClassified=null;
let filterOn=true, confThreshold=50;
const dz=document.getElementById('dz'), fi=document.getElementById('fi');
const pw=document.getElementById('pw'), pi=document.getElementById('pi'), finf=document.getElementById('finf');
const em=document.getElementById('em'), etxt=document.getElementById('etxt');
const cb=document.getElementById('cb'), bt=document.getElementById('bt'), sp=document.getElementById('sp');
const sb=document.getElementById('sb'), db=document.getElementById('db');
const rc=document.getElementById('rc'), rejc=document.getElementById('rejc');
const hc=document.getElementById('hc'), hl=document.getElementById('hl'), hcount=document.getElementById('hcount');
const gcamWrap=document.getElementById('gcam-wrap'), gcamImg=document.getElementById('gcam-img');

/* ---- Drag / Drop / File ---- */
['dragenter','dragover'].forEach(e=>dz.addEventListener(e,ev=>{ev.preventDefault();dz.classList.add('over')}));
['dragleave','drop'].forEach(e=>dz.addEventListener(e,ev=>{ev.preventDefault();dz.classList.remove('over')}));
dz.addEventListener('drop',e=>{
  e.preventDefault();dz.classList.remove('over');
  for(const f of e.dataTransfer.files)handleFile(f);
});
fi.addEventListener('change',e=>{for(const f of e.target.files)handleFile(f)});

function handleFile(f){
  if(!['image/jpeg','image/jpg','image/png'].includes(f.type)){showErr('Upload JPG or PNG only.');return}
  if(f.size>16*1024*1024){showErr('File too large! Max 16 MB.');return}
  hideErr();hideRej();
  if(!selFile){setFile(f);return}
  addToQueue(f);
}

function setFile(f){
  selFile=f;const r=new FileReader();
  r.onload=e=>{
    pi.src=e.target.result;pw.classList.add('show');
    finf.textContent=f.name+'  —  '+(f.size/1024).toFixed(1)+' KB';
    cb.classList.add('show');sb.classList.add('show');db.classList.remove('show');
    dz.style.display='none';rc.classList.remove('show');rejc.classList.remove('show');
  };
  r.readAsDataURL(f);
}

function addToQueue(f){
  queue.push(f);updateQueue();
  sb.classList.add('show');db.classList.remove('show');
}

function updateQueue(){
  const qa=document.getElementById('qu-area'), ql=document.getElementById('qu-l');
  document.getElementById('qcount').textContent=queue.length;
  if(queue.length){
    qa.classList.add('show');ql.innerHTML='';
    queue.forEach((f,i)=>{
      const li=document.createElement('div');li.className='qu-li';
      li.innerHTML='<span class="qn">'+(i+1)+'. '+f.name+'</span><span class="qs">'+(f.size/1024).toFixed(0)+'KB</span><span class="qr" onclick="removeFromQueue('+i+')"><i class="fas fa-times"></i></span>';
      ql.appendChild(li);
    });
    ql.classList.add('show');
  } else {qa.classList.remove('show');ql.classList.remove('show');ql.innerHTML='';}
}

function removeFromQueue(i){queue.splice(i,1);updateQueue();}
function toggleQueue(){
  document.getElementById('qu-l').classList.toggle('show');
  document.querySelector('.qu-h').classList.toggle('open');
}

function removeImg(){
  selFile=null;pw.classList.remove('show');cb.classList.remove('show');
  rc.classList.remove('show');rejc.classList.remove('show');
  fi.value='';dz.style.display='';hideErr();gcamWrap.style.display='none';
  if(!queue.length) sb.classList.remove('show');
  if(!history.length) db.classList.remove('show');
}

/* ---- Settings ---- */
function toggleSettings(){document.getElementById('spn').classList.toggle('show');document.getElementById('st').classList.toggle('open')}
function toggleFilter(){
  const t=document.getElementById('filter-tog');t.classList.toggle('on');filterOn=t.classList.contains('on');
}
function updateConf(v){document.getElementById('conf-val').textContent=v+'%';confThreshold=parseFloat(v)}

/* ---- Errors / Rejection ---- */
function showErr(m){etxt.textContent=m;em.classList.add('show')}
function hideErr(){em.classList.remove('show')}
function showRej(msg,probs){
  // Low-confidence rejections come with probabilities; MRI-filter rejections do not.
  document.getElementById('rejtitle').textContent=probs?'Low Confidence Result':'Not a Valid MRI Image';
  document.getElementById('rejmsg').textContent=msg;
  const rp=document.getElementById('rej-probs');
  if(probs){renderProbabilities(probs,'rej-bars');rp.classList.add('show')}
  else rp.classList.remove('show');
  rc.classList.remove('show');
  rejc.classList.add('show');
  setTimeout(()=>rejc.scrollIntoView({behavior:'smooth',block:'start'}),100);
}
function hideRej(){rejc.classList.remove('show')}

/* ---- Classification ---- */
async function doClassify(){
  if(!selFile)return;
  cb.disabled=true;bt.textContent='Analyzing...';sp.classList.add('show');
  hideErr();hideRej();
  const file=selFile;
  const data=await classifyFile(file);
  if(data){addHistory(file,data);lastClassified=file}   // so Report has something to download
  cb.disabled=false;bt.textContent='Classify';sp.classList.remove('show');
}

async function doClassifyAll(){
  if(!selFile&&!queue.length)return;
  sb.disabled=true;sb.innerHTML='<i class="fas fa-spinner fa-spin"></i> Processing...';
  hideErr();hideRej();
  // Skip the current image if a single Classify already added it to history.
  const all=[selFile,...queue].filter(f=>f&&f!==lastClassified);
  for(let i=0;i<all.length;i++){
    const data=await classifyFile(all[i]);
    if(data){addHistory(all[i],data);lastClassified=all[i]}
  }
  queue=[];updateQueue();
  sb.disabled=false;sb.innerHTML='<i class="fas fa-layer-group"></i> Classify All';
}

async function classifyFile(file){
  const fd=new FormData();fd.append('file',file);
  fd.append('filter',filterOn);
  fd.append('threshold',confThreshold);
  try{
    const res=await fetch('/predict',{method:'POST',body:fd});
    const data=await res.json();
    if(data.error){
      if(data.is_rejection) showRej(data.error,data.probabilities);
      else showErr(data.error);
      return null;
    }
    selFile=file;renderResults(data);
    return data;
  }catch(e){showErr('Cannot connect to server.');console.error(e);return null}
}

/* ---- Rendering ---- */
function renderProbabilities(probs,targetId){
  const bars=document.getElementById(targetId||'bars');bars.innerHTML='';
  Object.entries(probs).sort((a,b)=>b[1]-a[1]).forEach(([lbl,pct],i)=>{
    const bc=lbl.toLowerCase().replace(' ','');
    const row=document.createElement('div');row.className='barr';
    row.innerHTML='<div class="brl">'+lbl+'</div><div class="brt"><div class="brf '+bc+'" style="width:0%">'+(pct>8?pct.toFixed(1)+'%':'')+'</div></div><div class="brp">'+pct.toFixed(2)+'%</div>';
    bars.appendChild(row);
    setTimeout(()=>row.querySelector('.brf').style.width=Math.max(pct,1.5)+'%',80+i*130);
  });
}

function renderResults(data){
  rc.classList.add('show');rejc.classList.remove('show');
  db.classList.add('show');
  setTimeout(()=>rc.scrollIntoView({behavior:'smooth',block:'start'}),100);

  const tn=document.getElementById('tn');
  const key=data.predicted_class.toLowerCase().replace(' ','');
  tn.textContent=data.predicted_class;tn.className='tn c-'+key;
  document.getElementById('cf').textContent='Confidence: '+data.confidence.toFixed(2)+'%';

  const inf=INFO[data.predicted_class];
  const ib=document.getElementById('ib');
  if(inf){ib.innerHTML='<h4>'+inf.icon+' About this Diagnosis</h4><p>'+inf.txt+'</p>';ib.className='infobox '+inf.cls;ib.style.display='block'}

  if(data.gradcam){
    gcamImg.src='data:image/png;base64,'+data.gradcam;
    gcamWrap.style.display='block';
  } else gcamWrap.style.display='none';

  renderProbabilities(data.probabilities);
}

/* ---- History ---- */
function addHistory(file,data){
  history.push({name:file.name,size:file.size,data:data,time:new Date().toLocaleTimeString()});
  renderHistory();
}

function renderHistory(){
  hc.classList.add('show');hcount.textContent=history.length+' entries';
  hl.innerHTML='';
  if(!history.length){hl.innerHTML='<div class="h-empt">No classifications yet</div>';return}
  [...history].reverse().forEach((h,i)=>{
    const idx=history.length-1-i;
    const d=h.data;const key=d.predicted_class.toLowerCase().replace(' ','');
    const el=document.createElement('div');el.className='hentry';
    el.innerHTML='<div class="hp-info"><div class="hp-name">'+h.name+'</div><div class="hp-result"><span class="hp-c c-'+key+'">'+d.predicted_class+'</span><span class="hp-p">'+(d.confidence||0).toFixed(1)+'%</span><span style="color:var(--txt2)">'+h.time+'</span></div></div><span class="h-clr" onclick="event.stopPropagation();removeHistory('+idx+')">Remove</span>';
    el.onclick=()=>{renderResults(d);rc.scrollIntoView({behavior:'smooth',block:'start'})};
    hl.appendChild(el);
  });
}

function removeHistory(i){history.splice(i,1);renderHistory();if(!history.length)db.classList.remove('show')}

/* ---- Download Report ---- */
function downloadReport(){
  if(!history.length)return;
  let txt='Brain Tumor Classification Report\\n'+'='.repeat(50)+'\\n';
  txt+='Generated: '+new Date().toLocaleString()+'\\n\\n';
  history.forEach((h,i)=>{
    txt+='--- Classification #'+(i+1)+' ---\\n';
    txt+='File: '+h.name+'\\n';
    txt+='Time: '+h.time+'\\n';
    txt+='Diagnosis: '+h.data.predicted_class+'\\n';
    txt+='Confidence: '+(h.data.confidence||0).toFixed(2)+'%\\n';
    txt+='Probabilities:\\n';
    if(h.data.probabilities) Object.entries(h.data.probabilities).forEach(([l,p])=>{txt+='  '+l+': '+p.toFixed(2)+'%\\n'});
    txt+='\\n';
  });
  txt+='='.repeat(50)+'\\n';
  txt+='Disclaimer: Research & educational use only.\\n';
  const blob=new Blob([txt],{type:'text/plain'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='brain_tumor_report_'+new Date().toISOString().slice(0,10)+'.txt';
  a.click();URL.revokeObjectURL(a.href);
}

/* ---- Keyboard Shortcuts ---- */
document.addEventListener('keydown',e=>{
  if(e.ctrlKey&&e.key==='o'){e.preventDefault();fi.click()}
  else if(e.key==='Enter'&&selFile){doClassify()}
  else if(e.key==='Escape'){removeImg()}
  else if(e.key==='d'&&!e.ctrlKey&&!e.metaKey&&history.length){downloadReport()}
});
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    display_classes = [DISPLAY.get(c, c.title()) for c in CLASS_LABELS]
    return render_template_string(
        HTML,
        model_ok  = (model is not None),
        classes   = display_classes,
        img_size  = IMG_SIZE,
        filter_on = ENABLE_MRI_FILTER
    )


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.', 'is_rejection': False}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file received', 'is_rejection': False}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename', 'is_rejection': False}), 400

    enable_filter = request.form.get('filter', 'true') == 'true'
    try:
        conf_threshold = float(request.form.get('threshold', CONFIDENCE_THRESHOLD))
    except ValueError:
        return jsonify({'error': 'Min Confidence must be a number.', 'is_rejection': False}), 400

    # Unique temporary name: works for file names in any language, and two
    # uploads with the same name cannot overwrite each other.
    fd, fpath = tempfile.mkstemp(dir=app.config['UPLOAD_FOLDER'])
    os.close(fd)
    try:
        file.save(fpath)

        result = predict_tumor(fpath, enable_filter=enable_filter, conf_threshold=conf_threshold)
        pred_class, confidence, probs, err, low_conf_probs, gradcam_b64 = result

        if err:
            response = {'error': err, 'is_rejection': True}
            if low_conf_probs:
                response['probabilities'] = low_conf_probs
            if gradcam_b64:
                response['gradcam'] = gradcam_b64
            return jsonify(response), 200

        return jsonify({
            'predicted_class': pred_class,
            'confidence'     : confidence,
            'probabilities'  : probs,
            'gradcam'        : gradcam_b64
        })

    except OSError as e:          # Pillow raises this for damaged or non-image files
        print(f"  [ERROR] {e}")
        return jsonify({'error': BAD_IMAGE_MSG, 'is_rejection': False}), 400
    except Exception:             # details go to the log, not to the web page
        app.logger.exception("Prediction failed")
        return jsonify({'error': 'Something went wrong while classifying this image.',
                        'is_rejection': False}), 500
    finally:
        os.remove(fpath)          # always delete the upload, also after an error


# ─────────────────────────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  Brain Tumor Classification System")
    print("="*55)
    print(f"  Model      : {'[OK]' if model else '[FAIL]'}")
    print(f"  Classes    : {CLASS_LABELS}")
    print(f"  Img Size   : {IMG_SIZE}")
    print(f"  MRI Filter : {'[ON]' if ENABLE_MRI_FILTER else '[OFF]'}")
    print(f"  Min Conf.  : {CONFIDENCE_THRESHOLD}%")
    print("="*55)
    print("  >> http://127.0.0.1:5000")
    print("="*55 + "\n")
    # debug=False: the reloader would load the model twice and clashes with the
    # VS Code debugger; 127.0.0.1 keeps the app off the local network.
    app.run(debug=False, host='127.0.0.1', port=5000)







