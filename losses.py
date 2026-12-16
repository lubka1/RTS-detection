"""Training losses, chosen with train.py --loss.

    focal_dice   binary focal loss (alpha, gamma from config.py) + Dice loss - the default, used in all thesis runs
    bce          binary cross-entropy
    lovasz       Lovasz hinge (Berman et al., 2018): a convex surrogate of the IoU (Jaccard) loss
    lovasz_bce   Lovasz hinge + binary cross-entropy

The models end in a sigmoid, so every loss gets probabilities p. The Lovasz hinge needs scores (logits); they are
recovered as log(p / (1 - p)) with p clipped to [1e-7, 1 - 1e-7], the same clipping Keras uses for cross-entropy.

Lovasz hinge, binary case, following the reference implementation of Berman et al.
(github.com/bermanmaxim/LovaszSoftmax, tensorflow/lovasz_losses_tf.py), computed per image and averaged over the batch:
    errors e_i = 1 - z_i * s_i      (z_i logit, s_i = +1 for slump, -1 for background)
    sort the errors in decreasing order, g = gradient of the Jaccard loss along that order (lovasz_grad)
    loss = sum_i relu(e_sorted_i) * g_i
"""
import tensorflow as tf
import tensorflow.keras as keras

import config

EPS = 1e-7


def lovasz_grad(gt_sorted):
    """Gradient of the Lovasz extension of the Jaccard loss w.r.t. the sorted errors (Berman et al., Alg. 1)."""
    gts = tf.reduce_sum(gt_sorted)
    intersection = gts - tf.cumsum(gt_sorted)
    union = gts + tf.cumsum(1.0 - gt_sorted)
    jaccard = 1.0 - intersection / union
    return tf.concat([jaccard[:1], jaccard[1:] - jaccard[:-1]], axis=0)


def lovasz_hinge_flat(logits, labels):
    """Lovasz hinge of one image; logits and labels are flat float vectors."""
    signs = 2.0 * labels - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = tf.nn.top_k(errors, k=tf.shape(errors)[0])
    gt_sorted = tf.gather(labels, perm)
    grad = tf.stop_gradient(lovasz_grad(gt_sorted))
    return tf.tensordot(tf.nn.relu(errors_sorted), grad, axes=1)


def lovasz_hinge(y_true, y_pred):
    """Keras loss: y_true (B, H, W, 1) in {0, 1}, y_pred (B, H, W, 1) sigmoid probabilities. Mean over the images."""
    p = tf.clip_by_value(tf.cast(y_pred, tf.float32), EPS, 1.0 - EPS)
    logits = tf.math.log(p) - tf.math.log1p(-p)
    batch = tf.shape(logits)[0]
    logits = tf.reshape(logits, [batch, -1])
    labels = tf.reshape(tf.cast(y_true, tf.float32), [batch, -1])
    per_image = tf.map_fn(lambda t: lovasz_hinge_flat(t[0], t[1]), (logits, labels),
                          fn_output_signature=tf.float32)
    return tf.reduce_mean(per_image)


def get_loss(name):
    """Loss by name (see the module docstring)."""
    bce = keras.losses.BinaryCrossentropy()
    if name == "focal_dice":
        return config.total_loss
    if name == "bce":
        return bce
    if name == "lovasz":
        return lovasz_hinge
    if name == "lovasz_bce":
        return lambda y_true, y_pred: lovasz_hinge(y_true, y_pred) + bce(y_true, y_pred)
    raise ValueError(f"unknown loss {name!r} (focal_dice, bce, lovasz, lovasz_bce)")


LOSSES = ("focal_dice", "bce", "lovasz", "lovasz_bce")
