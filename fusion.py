import tensorflow as tf
from tensorflow.keras import layers, Model

class WeightedAverage(layers.Layer):
    """
    Weighted average fusion of multiple input tensors.
    Averages the features from different sources using a learnable softmax weight: one weight per source,
    the same for all channels and pixels. Starts as an equal average (all weights 0 -> softmax 1/n).

    Args:
        n_output (int): Number of inputs (sources) to average.
    """
    def __init__(self, n_output, **kwargs):
        super(WeightedAverage, self).__init__(**kwargs)
        # add_weight (not a plain tf.Variable): only then is the weight trained and saved in Keras 3
        self.W = self.add_weight(shape=(1, 1, n_output), initializer="zeros", trainable=True, name="fusion_weights")

    def call(self, inputs):
        inputs = [tf.expand_dims(i, -1) for i in inputs]    # inputs: list of tensors of shape [(n_batch, n_feat), ..., (n_batch, n_feat)]
        inputs = layers.Concatenate(axis=-1)(inputs)        # Shape: (n_batch, n_feat, n_inputs)
        weights = tf.nn.softmax(self.W, axis=-1)            # Shape: (1, 1, n_inputs)
        return tf.reduce_sum(weights * inputs, axis=-1)





class GatedResidualFusion(layers.Layer):
    """
    Gated residual fusion of an auxiliary stream into a main stream (same number of channels):

        fused = x_main + gate * proj(x_aux),   gate = sigmoid(conv1x1([x_main, x_aux]))

    Here x_main = Sentinel-2 features and x_aux = Sentinel-1 + DEM features. The gate is learned per pixel and channel
    from both streams, so the network decides where the radar / terrain features should correct the optical ones.
    proj is initialised with zeros: the fusion starts as the Sentinel-2 features alone and adds Sentinel-1 + DEM only
    as far as training finds it useful.

    Args:
        channels (int): number of channels of both inputs (and of the output).
    """
    def __init__(self, channels, **kwargs):
        super(GatedResidualFusion, self).__init__(**kwargs)
        self.gate = layers.Conv2D(channels, 1, activation="sigmoid", name="gate")
        self.proj = layers.Conv2D(channels, 1, kernel_initializer="zeros", name="proj")

    def call(self, inputs):
        x_aux, x_main = inputs
        gate = self.gate(tf.concat([x_main, x_aux], axis=-1))
        return x_main + gate * self.proj(x_aux)


class ResidualCorrectionNet(Model):
    """
    Refines fused features using a residual structure of convolutions.

    Args:
        in_channels (int): Number of input channels (from concatenated feature maps).
        num_classes (int): Number of output channels/classes.
    
    Adapted from Audebert et al.:https://arxiv.org/pdf/1609.06846 , https://arxiv.org/pdf/1711.08681v1 .
    """
    def __init__(self, in_channels, num_classes=1):
        super(ResidualCorrectionNet, self).__init__()
        self.conv1 = layers.Conv2D(64, kernel_size=3, padding='same', input_shape=(None, None, in_channels))
        self.conv2 = layers.Conv2D(64, kernel_size=3, padding='same')
        self.conv3 = layers.Conv2D(num_classes, kernel_size=1)

    def call(self, feature_map1, feature_map2):
        x = tf.concat([feature_map1, feature_map2], axis=-1)
        x = tf.nn.relu(self.conv1(x))
        x = tf.nn.relu(self.conv2(x))
        correction_map = self.conv3(x)
        return correction_map
