"""
utils.py

Utility functions and classes for model construction, training, evaluation,
and data augmentation for semantic segmentation tasks.
"""

import config  
import fusion
from custom_models.segmentation.middle_unet import MiddleUnet
from custom_models.segmentation.middle_xnet import MiddleXnet
from custom_models.segmentation.xnet import Xnet
from cbam import attach_attention_module

import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
import tensorflow.keras as keras
import segmentation_models as sm
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
import logging
logging.basicConfig(level=logging.INFO)

from config import BACKBONE, TL, STRATEGY, ATTENTION

preprocess_input = sm.get_preprocessing(BACKBONE)


def rgb_positions(channel_names):
    """Positions of B04, B03, B02 (red, green, blue) in an input, or None if it lacks any of them."""
    if channel_names and all(b in channel_names for b in ("B04", "B03", "B02")):
        return [list(channel_names).index(b) for b in ("B04", "B03", "B02")]
    return None


def load_model(fusion_type, N, M, model_path=None, transfer_learning=None, input_channels=None, strategy=None,
               attention=None, backbone=None):
    """
    Load and return a segmentation model based on fusion type and other settings.

    Args:
        fusion_type (str): 'early', 'middle', or 'late' fusion model type.
        N (int): Number of input channels for input2.
        M (int): Number of input channels for input1.
        strategy (str, optional): middle / late fusion: 'concat' or 'average'; None = config.STRATEGY.
        attention (bool, optional): middle / late fusion: CBAM after the fusion; None = config.ATTENTION.
        model_path (str, optional): Path to load saved weights.
        transfer_learning (bool, optional): ImageNet weights for the encoder(s); None = config.TL.
            See custom_models/pretrained.py (RGB filters on B04/B03/B02, zeros on the other channels).
        input_channels (list, optional): channel names of each input, e.g. dataset.inputs from data_utils;
            needed to put the ImageNet RGB filters on B04/B03/B02.
        backbone (str, optional): encoder of early fusion, 'resnet50', 'resnet34' or 'resnet18';
            None = config.BACKBONE.

    Returns:
        keras.Model: Constructed and optionally preloaded model.
    """
    tl = TL if transfer_learning is None else transfer_learning
    strategy = STRATEGY if strategy is None else strategy
    attention = ATTENTION if attention is None else attention
    backbone = BACKBONE if backbone is None else backbone
    if backbone != BACKBONE and fusion_type != 'early':
        raise ValueError(f"backbone {backbone} is only set up for early fusion")
    rgb = [rgb_positions(names) for names in input_channels] if input_channels else [None, None]
    if len(rgb) == 1:
        rgb = rgb + [None]

    if fusion_type == 'early':
        #model = sm.Unet(
        model = Xnet(
            backbone,
            encoder_weights=None,
            classes=1,
            activation=config.activation,
            input_shape=(None, None, N),
            transfer_learning=tl,
            rgb_idx=rgb[0]
        )
    elif fusion_type == 'middle':   
        model = MiddleXnet(
            'midresnet50',
            'resnet50',
            encoder_weights=None,
            classes=1,
            activation=config.activation,
            input_shape1=(None, None, M),
            input_shape2=(None, None, N),
            strategy=strategy,
            attention=attention,
            transfer_learning=tl,
            rgb_idx1=rgb[0],
            rgb_idx2=rgb[1]
        )
    elif fusion_type == 'late':
        model = construct_late_unet(M, N, transfer_learning=tl, rgb_idx=rgb, strategy=strategy, attention=attention)
    else:
        raise ValueError("Fusion type not recognized.")
    
    
    # Load saved weights if provided, for testing purposes
    if model_path:
        model.load_weights(model_path)

    return model


def construct_late_unet(M, N, encoder_weights=None, transfer_learning=TL, rgb_idx=(None, None), strategy=STRATEGY,
                        attention=ATTENTION):
    """
    Construct a U-Net model using a late fusion strategy.

    Args:
        M (int): Number of input channels for first input.
        N (int): Number of input channels for second input.
        strategy (str): Fusion strategy ('concat', 'average').
        attention (bool): CBAM after the fusion (on the fused feature map).
        encoder_weights (str, optional): Encoder weights ('imagenet' or None).

    Returns:
        keras.Model: A compiled Keras model with late fusion.
    """
    #model1 = sm.Unet(BACKBONE, encoder_weights=encoder_weights,classes = 1, activation=config.activation, input_shape=(None, None, M))
    #model2 = sm.Unet(BACKBONE, encoder_weights=encoder_weights,classes = 1, activation=config.activation, input_shape=(None, None, N))

    model1 = Xnet(BACKBONE, encoder_weights=None,classes = 1, activation=config.activation, input_shape=(None, None, M), transfer_learning=transfer_learning, rgb_idx=rgb_idx[0])
    model2 = Xnet(BACKBONE, encoder_weights=None,classes = 1, activation=config.activation, input_shape=(None, None, N), transfer_learning=transfer_learning, rgb_idx=rgb_idx[1])


    input1 = Input(shape=(None, None, M))  # S1
    input2 = Input(shape=(None, None, N))  # S2

    model1_truncated = Model(inputs=model1.input, outputs=model1.layers[-3].output)  # -3 because we want the layer before the final conv
    model2_truncated = Model(inputs=model2.input, outputs=model2.layers[-3].output)

    features1 = model1_truncated(input1)
    features2 = model2_truncated(input2)

    x = [features1, features2]
    if strategy == 'concat':
        fusion_output = layers.Concatenate(axis=-1, name="concat_features")(x)
    elif strategy == 'average':
        fusion_output = fusion.WeightedAverage(n_output=len(x))(x)
    elif strategy == 'gated':   # features1 = Sentinel-1 + DEM (added through a gate), features2 = Sentinel-2 (main)
        fusion_output = fusion.GatedResidualFusion(features2.shape[-1])(x)
    else:
        raise ValueError(f"unknown fusion strategy {strategy!r} (use 'concat', 'average' or 'gated')")

    # Attention (CBAM) AFTER the fusion: with concat it sees both sensors' features together
    if attention:
        print('With Attention (after fusion)')
        fusion_output = attach_attention_module(fusion_output)

    output = layers.Conv2D(
        filters=1, 
        kernel_size=(3, 3),
        padding='same',
        use_bias=True,
        kernel_initializer='glorot_uniform',
        name='final_conv'
    )(fusion_output)

    output = layers.Activation(config.activation)(output)

    return Model(inputs=[input1, input2], outputs=output)


def plot_history(history):
    """
    Plot training and validation metrics from a training history.

    Args:
        history (keras.callbacks.History): The history object from model.fit().

    """
    #print("Available metrics in history:", history.history.keys())
    
    # Extract metric names
    metric_1 = list(history.history.keys())[0]  # First metric (binary iou)
    metric_2 = list(history.history.keys())[1]  # loss
    
    val_metric_1 = list(history.history.keys())[2]  # Validation for the first metric
    val_metric_2 = list(history.history.keys())[3]  # Validation for the second metric
    
    plt.figure(figsize=(30, 5))
    
    plt.subplot(121)
    plt.plot(history.history[metric_1])
    plt.plot(history.history[val_metric_1])
    plt.title(metric_1)
    plt.ylabel(metric_1)
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.subplot(122)
    plt.plot(history.history[metric_2])
    plt.plot(history.history[val_metric_2])
    plt.title(metric_2)
    plt.ylabel(metric_2)
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.show()

def f_score(y_true, y_pred):
    """
    Compute the F1 score.

    Args:
        y_true (tf.Tensor): Ground truth binary labels.
        y_pred (tf.Tensor): Predicted binary labels.

    Returns:
        tf.Tensor: Computed F1 score.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1 - y_pred))
    return tp / (tp + 0.5 * (fp + fn))


# AUGMENTATION            

def round_clip_0_1(x, **kwargs):
    return x.round().clip(0, 1)

train_transform = [
        A.HorizontalFlip(p=0.5),        # Randomly flip images horizontally
        A.VerticalFlip(p=0.5),          # Randomly flip images vertically
        A.RandomRotate90(p=0.5),        # Randomly rotate images by multiples of 90°
    ]

def get_training_augmentation(train_transform=train_transform):
    """
    Compose and return a training augmentation pipeline. Including a second image if provided by dataloader.

    Args:
        train_transform (list): List of Albumentations transforms.

    Returns:
        A.Compose: Albumentations pipeline.
    """
    return A.Compose(train_transform, additional_targets={'image2': 'image'})

def get_preprocessing(preprocessing_fn):
    """Construct preprocessing transform
    
    Args:
        preprocessing_fn (callable): Preprocessing function for a given model backbone.

    Return:
        transform: albumentations.Compose
    
    """
    _transform = [
        A.Lambda(image=preprocessing_fn),
    ]
    return A.Compose(_transform)

class RandomChoice(A.BasicTransform):
    """
    Apply one of several random transformations to the input.

    Args:
        transforms (list): List of Albumentations transforms to choose from.
        always_apply (bool): Whether to always apply this transform.
        p (float): Probability of applying the transformation.
    """
    def __init__(self, transforms, always_apply=False, p=1.0):
        super().__init__(always_apply, p)
        self.transforms = transforms

    def apply(self, image, **params):
        transform = np.random.choice(self.transforms)
        return transform(image=image)['image']

    def __call__(self, imgs):
        transform = np.random.choice(self.transforms)
        return [transform(image=img)['image'] for img in imgs]

    def get_transform_init_args_names(self):
        return ('transforms',)

# CUSTOM LOSS
'''
alpha = 0.9
gamma = 2.0
ignore_index = 0  # nodata value in your masks

def masked_total_loss(y_true, y_pred, input_image):
    # Mask valid pixels based on image
    mask = tf.cast(tf.not_equal(input_image, 0), tf.float32)
    mask = tf.reduce_max(mask, axis=-1, keepdims=True)  # collapse channels

    # Compute losses
    focal = sm.losses.BinaryFocalLoss(alpha=alpha, gamma=gamma)(y_true, y_pred) * mask
    dice = sm.losses.DiceLoss()(y_true, y_pred) * mask

    # Normalize by number of valid pixels
    total = (tf.reduce_sum(focal) + tf.reduce_sum(dice)) / (tf.reduce_sum(mask) + 1e-8)
    return total

def masked_focal_dice_loss(y_true, y_pred):
    """
    Compute Binary Focal Loss + Dice Loss, masking nodata pixels (0 in y_true).
    """
    # Mask valid pixels
    mask = tf.cast(tf.not_equal(y_true, ignore_index), tf.float32)

    # Compute focal loss
    focal = sm.losses.BinaryFocalLoss(alpha=alpha, gamma=gamma)(y_true, y_pred)
    focal = focal * mask

    # Compute dice loss
    dice = sm.losses.DiceLoss()(y_true, y_pred)
    dice = dice * mask

    # Normalize by number of valid pixels
    total_loss = (tf.reduce_sum(focal) + tf.reduce_sum(dice)) / (tf.reduce_sum(mask) + 1e-8)
    return total_loss
'''