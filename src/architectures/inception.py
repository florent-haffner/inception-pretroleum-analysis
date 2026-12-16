"""Building blocks shared by the Inception-style architectures (IPA, DeepSpectra)."""
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, LeakyReLU


class BasicConv1D(tf.keras.layers.Layer):
    # Keras 3 changed the default slope from 0.3 to 0.2; keep the published value.
    def __init__(self, filters, kernel_size, strides=1, activation_slope=0.3, **kwargs):
        super(BasicConv1D, self).__init__()
        self.conv = Conv1D(filters, kernel_size=kernel_size, strides=strides, **kwargs)
        self.activation = LeakyReLU(negative_slope=activation_slope)

    def call(self, x):
        x = self.conv(x)
        x = self.activation(x)
        return x


class InceptionModule(tf.keras.layers.Layer):
    """Applies four branches to the same input and concatenates their outputs.

    Subclasses define `branch1` to `branch4`.
    """

    def call(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        out = tf.concat([branch1, branch2, branch3, branch4], axis=1)
        return out
