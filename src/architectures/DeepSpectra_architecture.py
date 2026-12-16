import tensorflow as tf
from tensorflow.keras import Model, initializers
from tensorflow.keras.regularizers import L2
from tensorflow.keras.layers import MaxPooling1D, Flatten
from tensorflow.keras.layers import Dropout, BatchNormalization, Dense, Input

from src.architectures.inception import BasicConv1D, InceptionModule

KERNEL_SIZE_1 = 9
KERNEL_SIZE_3 = 7
STRIDE_1 = 5
STRIDE_2 = 3


class Module_35x35(InceptionModule):
    def __init__(self, regularization_factor: float, seed_value: int):
        super(Module_35x35, self).__init__()
        self.branch1 = tf.keras.Sequential([
            MaxPooling1D(pool_size=2),
            BasicConv1D(filters=4,
                        kernel_size=1,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value))
        ])
        self.branch2 = tf.keras.Sequential([
            BasicConv1D(filters=4,
                        kernel_size=1,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value)),
            BasicConv1D(filters=4,
                        kernel_size=KERNEL_SIZE_3,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value)),
        ])
        self.branch3 = tf.keras.Sequential([
            BasicConv1D(filters=4,
                        kernel_size=1,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value)),
            BasicConv1D(filters=4,
                        kernel_size=KERNEL_SIZE_3,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value)),
        ])
        self.branch4 = tf.keras.Sequential([
            BasicConv1D(filters=4,
                        kernel_size=1,
                        strides=STRIDE_2,
                        kernel_regularizer=L2(regularization_factor),
                        kernel_initializer=initializers.VarianceScaling(seed=seed_value)),
        ])


class DeepSpectra(tf.keras.Model):
    def __init__(self,
                 seed_value,
                 # model_name,
                 regularization_factor,
                 dropout_rate=0.2):
        super(DeepSpectra, self).__init__()
        self.hello = BasicConv1D(filters=8,
                                 kernel_size=KERNEL_SIZE_1,
                                 strides=STRIDE_1,
                                 kernel_regularizer=L2(regularization_factor),
                                 kernel_initializer=initializers.VarianceScaling(seed=seed_value))
        self.module_35x35 = Module_35x35(regularization_factor=regularization_factor,
                                         seed_value=seed_value)
        self.flatten = Flatten()
        self.dropout = Dropout(rate=dropout_rate)
        self.regressor_1 = Dense(16)
        self.regressor_2 = Dense(1)

    def call(self, x):
        out = self.hello(x)
        out = self.module_35x35(out)
        out = self.flatten(out)
        out = self.dropout(out)
        out = self.regressor_1(out)
        out = self.regressor_2(out)
        return out
