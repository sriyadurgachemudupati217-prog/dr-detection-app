# RetinaScope — Diabetic Retinopathy Detection

A Flask web application that screens retinal fundus photographs for
diabetic retinopathy (DR), using an EfficientNetB0 transfer-learning
model. Upload a fundus image and get back a predicted DR stage,
a confidence score, and the full probability breakdown across all
five stages.

> **RetinaScope is a screening aid, not a diagnostic device.** Results
> do not replace assessment by an ophthalmologist or qualified
> eye-care professional.

## Features

- Upload a retinal fundus photograph (JPG/PNG)
- Predicts one of five DR stages: **No DR, Mild, Moderate, Severe,
  Proliferative DR**
- Shows a confidence score and the full probability distribution
  across all stages
- Displays the uploaded image alongside the result
- Clean, responsive Bootstrap 5 UI
- Two-stage EfficientNetB0 transfer learning (frozen-base head
  training, then fine-tuning)
- Dataset-agnostic training pipeline — works with any dataset that
  matches the folder structure below, with no code changes

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| Model | TensorFlow / Keras, EfficientNetB0 |
| Frontend | HTML, CSS, Bootstrap 5, vanilla JS |
| Testing | pytest |

## Project Structure

```
dr-detection-app/
├── app/
│   ├── __init__.py            # Flask app factory
│   ├── config.py              # Environment-driven configuration
│   ├── routes.py              # Routes: /, /predict, /health, error handlers
│   ├── model/
│   │   ├── architecture.py    # EfficientNetB0 model definition
│   │   ├── predictor.py       # Model loading + inference
│   │   └── labels.py          # Class names + display metadata
│   ├── utils/
│   │   ├── image_utils.py     # Image saving + preprocessing
│   │   └── validators.py      # Upload validation
│   ├── static/
│   │   ├── css/style.css
│   │   ├── js/script.js
│   │   └── uploads/            # Uploaded images (gitignored)
│   └── templates/
│       ├── base.html, index.html, 404.html, 500.html
│       └── partials/result_card.html
├── training/
│   ├── train.py                # Training entry point (CLI)
│   └── data_generator.py       # Dataset-agnostic data pipeline
├── tests/                       # pytest test suite
├── models/                      # Trained model weights (not committed)
├── requirements.txt
├── run.py                       # App entry point
└── .env.example
```

## Getting Started

### 1. Clone and install dependencies

```bash
git clone <your-fork-url>
cd dr-detection-app
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` as needed — the defaults work for local development.
See [Configuration](#configuration) below for what each variable does.

### 3. Train a model (or provide your own)

The app expects a trained model at `models/dr_effnet_model.h5`
(configurable via `MODEL_PATH`). See [Training](#training) below.

### 4. Run the app

```bash
python run.py
```

Visit `http://localhost:5000`. If no trained model is present yet,
the upload form still works — you'll get a clear warning message
instead of a prediction.

## Training

### Dataset structure

The training pipeline is dataset-agnostic: it works with any dataset
laid out like this, with **no code changes**:

```
dataset/
├── train/
│   ├── No_DR/
│   ├── Mild/
│   ├── Moderate/
│   ├── Severe/
│   └── Proliferative_DR/
└── validation/
    ├── No_DR/
    ├── Mild/
    ├── Moderate/
    ├── Severe/
    └── Proliferative_DR/
```

Each subfolder should contain the fundus images for that class. This
works as-is with APTOS 2019, EyePACS, Messidor, or a custom dataset —
class names are discovered from the folder names at runtime.

### Run training

```bash
python training/train.py --dataset_dir dataset --epochs_head 10 --epochs_finetune 10
```

Training runs in two stages:

1. **Head training** — EfficientNetB0's convolutional base is frozen;
   only the new classification head trains (fast, stabilizes the head
   before touching pretrained features).
2. **Fine-tuning** — the top layers of the base unfreeze and the whole
   model trains further at a much lower learning rate.

Useful flags:

| Flag | Default | Description |
|---|---|---|
| `--dataset_dir` | `dataset` | Path to the dataset root |
| `--output_model_path` | `models/dr_effnet_model.h5` | Where the best checkpoint is saved |
| `--image_size` | `224` | Input image size |
| `--batch_size` | `32` | Training batch size |
| `--epochs_head` | `10` | Epochs for Stage 1 |
| `--epochs_finetune` | `10` | Epochs for Stage 2 |
| `--lr_head` | `1e-3` | Learning rate for Stage 1 |
| `--lr_finetune` | `1e-5` | Learning rate for Stage 2 |
| `--unfreeze_layers` | `20` | Top base layers unfrozen in Stage 2 |
| `--use_class_weights` | `True` | Weight classes inversely to frequency (helps with imbalanced datasets) |

During training:

- **ModelCheckpoint** saves only the best-performing weights (by
  validation loss) to `--output_model_path`.
- **EarlyStopping** halts training when validation loss stops
  improving, restoring the best weights.
- **ReduceLROnPlateau** shrinks the learning rate when progress
  stalls.
- **TensorBoard** logs are written to `training/logs/` — view with
  `tensorboard --logdir training/logs`.

## Running Tests

```bash
pip install pytest  # included in requirements.txt
pytest
```

The suite covers upload validation, image preprocessing, the
inference layer, and the Flask routes (including the full
upload → validate → predict → render flow), using a mocked model so
tests don't require a real trained `.h5` file.

## Configuration

All configuration is environment-driven (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `SECRET_KEY` | *(dev key)* | Flask session/flash secret — **must** be set to a real secret in production |
| `MODEL_PATH` | `models/dr_effnet_model.h5` | Path to the trained model |
| `IMAGE_SIZE` | `224` | Model input size — must match training |
| `UPLOAD_FOLDER` | `app/static/uploads` | Where uploaded images are saved |
| `MAX_CONTENT_LENGTH_MB` | `10` | Maximum upload size |
| `HOST` / `PORT` | `0.0.0.0` / `5000` | Server bind address |

## Deployment

For production, run behind a real WSGI server rather than Flask's
development server:

```bash
gunicorn "run:app" --bind 0.0.0.0:5000 --workers 2 --timeout 120
```

Set `FLASK_ENV=production` and a strong `SECRET_KEY` — the app raises
an error at startup if `SECRET_KEY` is left at its development
default while `FLASK_ENV=production`.

## API Routes

| Route | Method | Description |
|---|---|---|
| `/` | GET | Upload form + result display |
| `/predict` | POST | Accepts `image` (multipart form), returns rendered result |
| `/health` | GET | JSON liveness check — `{"status": "ok"}` |

## License

This project is provided as-is for educational and research purposes.
Add a `LICENSE` file (e.g. MIT) before publishing, and confirm your
chosen license permits any dataset and pretrained weights you use.
