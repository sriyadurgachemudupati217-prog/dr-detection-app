"""
Model architecture definition — EfficientNetB0 transfer learning.

This module defines the network topology only. It is imported by both the
training pipeline (training/train.py) and, later, the inference layer, so
the exact same architecture is used to build the model before loading
trained weights — keeping training and serving in sync.
"""

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

# EfficientNetB0's native input resolution. Using a different size is
# possible but loses the benefit of ImageNet-pretrained weights being
# tuned for this scale.
DEFAULT_IMAGE_SIZE = 224
NUM_CHANNELS = 3


def build_model(
    num_classes: int,
    image_size: int = DEFAULT_IMAGE_SIZE,
    dropout_rate: float = 0.3,
    freeze_base: bool = True,
) -> models.Model:
    """Build an EfficientNetB0-based transfer learning classifier.

    Architecture:
        EfficientNetB0 (ImageNet weights, no top)
          -> GlobalAveragePooling2D
          -> Dropout
          -> Dense(256, relu)
          -> Dropout
          -> Dense(num_classes, softmax)

    Args:
        num_classes: Number of output classes (5 for DR staging).
        image_size: Square input image side length in pixels.
        dropout_rate: Dropout applied after pooling and before the final
            classification layer, to reduce overfitting on a typically
            small/imbalanced medical imaging dataset.
        freeze_base: If True, EfficientNetB0's convolutional base is
            frozen so only the newly-added classification head trains
            (Stage 1 of two-stage transfer learning). Set to False when
            fine-tuning (Stage 2).

    Returns:
        An uncompiled tf.keras.Model. The caller is responsible for
        compiling it with an optimizer/loss appropriate to the training
        stage (see training/train.py).
    """
    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size, image_size, NUM_CHANNELS),
        pooling=None,
    )
    base_model.trainable = not freeze_base

    inputs = layers.Input(shape=(image_size, image_size, NUM_CHANNELS), name="image_input")
    x = base_model(inputs, training=False if freeze_base else None)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.BatchNormalization(name="head_batch_norm")(x)
    x = layers.Dropout(dropout_rate / 2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name="dr_efficientnet_b0")
    return model


def unfreeze_top_layers(model: models.Model, num_layers: int = 20) -> models.Model:
    """Unfreeze the top N layers of the EfficientNetB0 base for fine-tuning.

    Used in Stage 2 of training: after the classification head has
    converged with a frozen base, selectively unfreezing the top
    (most task-specific) convolutional blocks and re-training at a low
    learning rate typically improves accuracy further without the
    instability of unfreezing the entire network at once.

    Args:
        model: A model built by build_model(), already trained in Stage 1.
        num_layers: How many of the base model's top-most layers to
            unfreeze. BatchNormalization layers are kept frozen
            regardless, since re-training their running statistics on a
            small batch size tends to hurt rather than help.

    Returns:
        The same model instance, mutated in place (trainable flags set),
        for convenient chaining.
    """
    base_model = model.get_layer("efficientnetb0")
    base_model.trainable = True

    # Refreeze everything except the last num_layers, and always keep
    # BatchNorm frozen to preserve stable ImageNet-derived statistics.
    freeze_until = len(base_model.layers) - num_layers
    for i, layer in enumerate(base_model.layers):
        if i < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return model
