"""
Generate a DUMMY (untrained) EfficientNetB0 DR model, saved to
models/dr_effnet_model.h5 — for exercising the full app pipeline
(upload -> validate -> preprocess -> predict -> render) without
training on a real dataset.

IMPORTANT: This model's classification head is randomly initialized.
Its predictions are meaningless — do not use its output for anything
beyond confirming the app loads a model, runs inference, and renders
a result correctly. Replace it with a real model trained via
training/train.py before using this for anything resembling a real
prediction.

Usage (run from the project root):
    python scripts/generate_dummy_model.py

This reuses app.model.architecture.build_model() directly (rather than
redefining the architecture here) so the saved model is guaranteed to
match what app/model/predictor.py expects to load — same input shape,
same layer structure, same 5-class softmax output order.
"""

import sys
from pathlib import Path

# Allow running as `python scripts/generate_dummy_model.py` from the
# project root by adding the root to sys.path so `app.*` imports resolve.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.model.architecture import build_model
from app.model.labels import CLASS_NAMES

OUTPUT_PATH = PROJECT_ROOT / "models" / "dr_effnet_model.h5"
IMAGE_SIZE = 224


def main() -> None:
    print(f"Building EfficientNetB0 model for {len(CLASS_NAMES)} classes: {CLASS_NAMES}")

    # freeze_base=True mirrors Stage 1 of real training (see training/train.py) —
    # irrelevant for a dummy model's predictions, but keeps the saved
    # architecture identical to a genuinely trained checkpoint.
    model = build_model(
        num_classes=len(CLASS_NAMES),
        image_size=IMAGE_SIZE,
        freeze_base=True,
    )

    # Compiling isn't required for inference-only loading, but it mirrors
    # what train.py does and avoids any "uncompiled model" warnings later.
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(OUTPUT_PATH)

    print(f"\nDummy model saved to: {OUTPUT_PATH}")
    print(
        "\nWARNING: this model has random weights in its classification head. "
        "Its predictions are meaningless and must not be used for anything "
        "beyond verifying the app's upload -> predict -> render pipeline works."
    )


if __name__ == "__main__":
    main()