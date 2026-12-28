# Brain Tumor MRI Classifier — Web App (Python)

A Flask web app that classifies a brain MRI scan into one of 4 classes and shows a Grad-CAM heatmap of where the model looked.

> Research and educational use only.

![A scan selected in the web app](docs/screenshots/scan_selected.png)

## Model

| Item | Value |
|---|---|
| Architecture | ResNet50V2 (ImageNet weights) + GlobalAveragePooling → BatchNorm → Dropout 0.5 → Dense 256 ReLU → BatchNorm → Dropout 0.3 → Dense 4 softmax |
| Parameters | 24,099,588 |
| Input | 224 × 224 RGB image, pixel values scaled to 0–1 |
| Output | 4 probabilities: glioma, meningioma, notumor, pituitary |
| Test accuracy | 95.38% on 1,600 test images (from the training notebook) |
| Best validation accuracy | 98.69% |
| Trained in | `notebooks/Train_Brain_Tumor_Model.ipynb` on Google Colab |
| Saved as | `models/brain_tumor_model.h5` (Keras HDF5, ~92 MB) |

## Results on the test images

Measured with this app on all 1,600 test images (400 per class): **95.44%** correct. The training notebook shows 95.38%.

| Class | Scans found correctly | When the app gives this answer, it is right |
|---|---|---|
| Glioma | 84.2% | 100% |
| Meningioma | 97.8% | 91.8% |
| No Tumor | 100% | 94.3% |
| Pituitary | 99.8% | 96.6% |

### Known limits

- **Glioma is the weak point.** The model missed 63 of 400 glioma scans and called 24 of them "No Tumor". A "No Tumor" answer does not prove that a scan is healthy.
- A high confidence is not proof: one picture with arrows around a ring-like area was answered "No Tumor" (97.5%).
- The MRI check only looks at colour, brightness and edges. Some grey images that are not MRI scans can pass it.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar on Kaggle, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It has 7,200 images: 1,400 per class for training and 400 per class for testing. The dataset is not included here; download it from Kaggle to train the model again.

The four scans in `data/sample_images/` are unchanged copies from its test set, renamed by class.

## Classes

| Class | Meaning |
|---|---|
| Glioma | Tumor that starts in the brain's glial (support) cells. |
| Meningioma | Tumor of the meninges, the membranes around the brain; usually benign. |
| No Tumor | No tumor visible in the scan. |
| Pituitary | Tumor of the pituitary gland at the base of the brain. |

## Libraries and versions

| Library | Version | What it is used for |
|---|---|---|
| Python | 3.13 | Language the app runs on (tested on 3.13.14, Windows). |
| tensorflow | 2.20.0 | Runs the model and computes Grad-CAM gradients. |
| keras | 3.13.2 | Loads the `.h5` model; must match the version the model was saved with. |
| numpy | 2.1.3 | Image arrays and the MRI-check math. |
| Pillow | 13.0.0 | Opens, resizes and edge-filters uploaded images. |
| matplotlib | 3.11.2 | Provides the "jet" colour map for the heatmap. |
| flask | 3.1.3 | Web server and routes. |
| werkzeug | 3.1.9 | Handles web requests and uploads (comes with Flask). |
| h5py | 3.16.0 | Reads the `.h5` model file. |

Training (Colab only, not needed to run the app) also uses scikit-learn and seaborn for the report and the confusion matrix.

## Files

| File | What it contains |
|---|---|
| `run.py` | One-click launcher window: sets up `.venv`, installs libraries, starts `main.py`, opens the browser. |
| `main.py` | The whole web app: model loading, MRI check, prediction, Grad-CAM, the HTML page and the routes. |
| `requirements.txt` | Exact library versions to install. |
| `models/brain_tumor_model.h5` | The trained ResNet50V2 model. |
| `models/class_labels.json` | Class names in model output order and the input size (224). |
| `notebooks/Train_Brain_Tumor_Model.ipynb` | The notebook that trained the shipped ResNet50V2 model, with its outputs. |
| `scripts/train_model_colab.py` | Older EfficientNetB0 training script; it did **not** produce the shipped model. |
| `scripts/check_environment.py` | Prints the installed TensorFlow and Keras versions. |
| `docs/DIST.md` | Instructions for sharing the project with others. |
| `docs/screenshots/` | Pictures of the web app. |
| `data/sample_images/` | Four MRI scans, one per class, for a quick test. |
| `uploads/` | Temporary folder; each upload is deleted right after it is used, also when there is an error. |
| `.venv/` | Local virtual environment; never copy it to another computer, rebuild it there. |

## Functions in `main.py`

| Function / route | What it does |
|---|---|
| `load_config()` | Reads class names and image size from `class_labels.json`. |
| `Compat*` classes | Drop unknown settings so the model loads on newer Keras versions. |
| `load_model()` | Loads `brain_tumor_model.h5`; returns `None` if it fails. |
| `split_base_and_head()` | Splits the model into the ResNet50V2 base and the classification head, for Grad-CAM. |
| `generate_gradcam()` | Builds a 7×7 heatmap of the image regions that drove the prediction. |
| `apply_heatmap()` | Resizes the heatmap, colours it and overlays it on the image as a PNG. |
| `validate_mri()` | Runs 6 checks to reject images that are not MRI scans. |
| `predict_tumor()` | MRI check → prediction → Grad-CAM → confidence check; returns the result. |
| `GET /` | Serves the web page. |
| `POST /predict` | Takes an uploaded image and returns the prediction as JSON. |

## MRI check (`validate_mri`)

| Check | Passes when | Points |
|---|---|---|
| Grayscale | Average R/G/B difference < 18 (**required**) | 3 |
| Contrast | Brightness std. deviation between 15 and 120 | 2 |
| Dark regions | More than 8% of pixels are darker than 30 | 2 |
| Not too bright | Less than 75% of pixels are brighter than 230 | 2 |
| Edges | Edge density between 2% and 55% | 1 |
| Not blank | Brightness std. deviation > 5 | 2 |

An image is accepted when it scores **8 or more out of 12** and passes the grayscale check.

## Run (easiest): `run.py`

Double-click **`run.py`**, or run `python run.py`, then press **Start**.

| Step in the window | What happens |
|---|---|
| Python environment | Creates `.venv`, or rebuilds it if it was made on another computer. |
| Libraries | Installs `requirements.txt` if anything is missing (first time: ~400 MB download). |
| AI model | Starts `main.py` and waits for the model to load (10–30 seconds). |
| Web app | Opens **http://127.0.0.1:5000** in your browser when ready. |

**Stop** or closing the window shuts the app down; **Show details** shows the full log if something fails.

## Run (manual)

```powershell
git clone https://github.com/Aashir721/brain-tumor-mri-classifier.git
cd brain-tumor-mri-classifier
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

**VS Code:** select the interpreter in `.venv`, open `main.py` and press **F5**.

On the web page, upload a JPG/PNG MRI (max 16 MB) and click **Classify**.

## Settings on the page

| Setting | What it does |
|---|---|
| MRI Filter | Turns the 6-check MRI validation on or off (default on). |
| Min Confidence | Rejects predictions below this confidence (default 50%). |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No Python at ...` | The `.venv` was made on another computer; start the app with `run.py`, which rebuilds it. |
| `No module named tensorflow` | The wrong interpreter is selected; pick `.venv` in VS Code. |
| Port 5000 already in use | Stop the other server, or change `port=5000` at the bottom of `main.py`. |
| Image rejected as "not an MRI" | Use a grayscale MRI scan, or turn the MRI Filter off in Settings. |
