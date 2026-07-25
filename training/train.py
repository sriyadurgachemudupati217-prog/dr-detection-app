"""
Training script for the Diabetic Retinopathy classifier.

Two-stage transfer learning:
    Stage 1 (head training):  EfficientNetB0 base frozen; only the newly
        added classification head trains. This lets the randomly
        initialized head converge without corrupting the pretrained
        ImageNet features early on with large gradients.
    Stage 2 (fine-tuning):    The top N layers of the base are unfrozen
        and the whole model trains further at a much lower learning
        rate, letting EfficientNet adapt its higher-level features to
        fundus images specifically.

Usage:
    python training/train.py --dataset_dir dataset --epochs_head 10 --epochs_finetune 10

The dataset must follow the structure documented in data_generator.py.
Requires no code changes for different datasets — only --dataset_dir.
"""

import argparse
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.optimizers import Adam

# Allow running this script directly (`python training/train.py`) by adding
# the project root to sys.path so `app.*` imports resolve.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model.architecture import build_model, unfreeze_top_layers
from training.data_generator import (
    DataConfig,
    build_train_generator,
    build_validation_generator,
    compute_class_weights,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an EfficientNetB0 Diabetic Retinopathy classifier."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="dataset",
        help="Path to the dataset root, containing train/ and validation/ subfolders.",
    )
    parser.add_argument(
        "--output_model_path",
        type=str,
        default="models/dr_effnet_model.h5",
        help="Where to save the best model checkpoint.",
    )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--epochs_head", type=int, default=10, help="Epochs for Stage 1 (frozen base)."
    )
    parser.add_argument(
        "--epochs_finetune", type=int, default=10, help="Epochs for Stage 2 (fine-tuning)."
    )
    parser.add_argument(
        "--lr_head", type=float, default=1e-3, help="Learning rate for Stage 1."
    )
    parser.add_argument(
        "--lr_finetune", type=float, default=1e-5, help="Learning rate for Stage 2."
    )
    parser.add_argument(
        "--unfreeze_layers",
        type=int,
        default=20,
        help="Number of top EfficientNetB0 layers to unfreeze in Stage 2.",
    )
    parser.add_argument(
        "--use_class_weights",
        action="store_true",
        default=True,
        help="Apply class weighting to counteract dataset imbalance.",
    )
    parser.add_argument(
        "--log_dir", type=str, default="training/logs", help="TensorBoard log directory."
    )
    return parser.parse_args()


def build_callbacks(output_model_path: str, log_dir: str) -> list:
    """Assemble the shared callback set used in both training stages.

    - ModelCheckpoint: persists only the best-performing weights (by
      validation loss) to disk, so the final saved model is never worse
      than an earlier epoch even if later epochs overfit.
    - EarlyStopping: halts training once validation loss stops improving,
      restoring the best weights — saves compute and prevents overfitting.
    - ReduceLROnPlateau: shrinks the learning rate when progress stalls,
      often squeezing out further gains before EarlyStopping would kick in.
    - TensorBoard: enables visual inspection of loss/accuracy curves.
    """
    Path(output_model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    return [
        ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-7,
            mode="min",
            verbose=1,
        ),
        TensorBoard(log_dir=log_dir),
    ]


def main() -> None:
    args = parse_args()

    data_config = DataConfig(
        dataset_dir=args.dataset_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
    )

    print(f"Loading dataset from '{args.dataset_dir}' ...")
    train_gen = build_train_generator(data_config)
    val_gen = build_validation_generator(data_config)

    num_classes = train_gen.num_classes
    class_indices = train_gen.class_indices
    print(f"Discovered {num_classes} classes: {class_indices}")

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_gen)
        print(f"Using class weights: {class_weights}")

    callbacks = build_callbacks(args.output_model_path, args.log_dir)

    # ---------------- Stage 1: train the classification head ----------------
    print("\n=== Stage 1: training classification head (base frozen) ===")
    model = build_model(
        num_classes=num_classes, image_size=args.image_size, freeze_base=True
    )
    model.compile(
        optimizer=Adam(learning_rate=args.lr_head),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    model.summary()

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs_head,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # ---------------- Stage 2: fine-tune top layers ----------------
    print(f"\n=== Stage 2: fine-tuning top {args.unfreeze_layers} layers ===")
    model = unfreeze_top_layers(model, num_layers=args.unfreeze_layers)
    model.compile(
        optimizer=Adam(learning_rate=args.lr_finetune),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    model.summary()

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs_finetune,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    print(f"\nTraining complete. Best model saved to: {args.output_model_path}")


if __name__ == "__main__":
    main()
