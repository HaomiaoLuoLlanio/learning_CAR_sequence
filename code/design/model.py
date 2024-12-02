import tensorflow as tf
from tensorflow import keras as K
from tensorflow.keras import layers, regularizers, utils
from tensorflow import raw_ops as ops
import numpy as np
import pandas as pd
import sklearn

def log_normal_pdf(sample, mean, logvar, raxis=1):
  log2pi = tf.math.log(2. * np.pi)
  return tf.reduce_sum(
      -.5 * ((sample - mean) ** 2. * tf.exp(-logvar) + logvar + log2pi),
      axis=raxis)

class Sampling(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seed_generator = K.random.SeedGenerator(2000)

    def call(self, input):
        z_mean, z_log_sigma = input
        batch = ops.shape(z_mean)[0]
        dimension = ops.shape(z_mean)[1]
        epsilon = K.random.normal(shape=(batch, dimension), seed=self.seed_generator)
        return z_mean + ops.exp(0.5 * z_log_sigma) * epsilon


class Encoder(K.Model):
    def __init__(self, input_size, latent_size):
        super().__init__()
        set_size, seq_length, aa_length = input_size
        self.input_size = (seq_length, aa_length)
        self.latent_dim = latent_size[0]

        self.encoder_layer = tf.keras.Sequential([
            layers.Input(shape=self.input_size),
            layers.Conv1D(128, 3, activation='relu', padding='same'),
            #layers.BatchNormalization(),
            #layers.MaxPooling1D(pool_size=2, strides=2, padding='same'),
            layers.MaxPooling1D(pool_size=2, strides=2),
            layers.Conv1D(64, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            #layers.MaxPooling1D(pool_size=2, strides=2, padding='same'),
            layers.MaxPooling1D(pool_size=2, strides=2),
            layers.Conv1D(32, 3, activation='relu', padding='same'),
            #layers.BatchNormalization(),
            #layers.MaxPooling1D(pool_size=2, strides=2, padding='same'),
            layers.MaxPooling1D(pool_size=2, strides=2),
            layers.Flatten(),
        ])
        self.mean_layer = layers.Dense(self.latent_dim, name="z_mean")
        self.logvar_layer = layers.Dense(self.latent_dim, name="z_log_var")
        self.encoder_layer.summary()

    def call(self, inputs, **kwargs):
        x = self.encoder_layer(inputs)
        z_mean = self.mean_layer(x)
        z_log_sigma = self.logvar_layer(x)
        return z_mean, z_log_sigma

class Decoder(K.Model):
    def __init__(self, input_size, latent_size):
        super().__init__()
        batch_size, seq_length, aa_length = input_size
        latent_dim = latent_size[0]
        start_size = round(seq_length/2**3)

        self.decoder_layer = tf.keras.Sequential([
            layers.Input(shape=latent_size),
            layers.Dense(start_size * 32, activation='relu', name='decoding_gate'),
            layers.Reshape((start_size, 32), name='resizing'),
            layers.BatchNormalization(),
            layers.Conv1D(32, 3, activation='relu', padding='same', name='decoder_conv_1'),
            #layers.UpSampling1D(2, padding='same', name='decoder_max1'),
            layers.UpSampling1D(2, name='decoder_max1'),
            layers.Conv1D(64, 3, activation='relu', padding='same', name='decoder_conv_2'),
            #layers.BatchNormalization(),
            #layers.UpSampling1D(2, padding='same', name='decoder_max2'),
            layers.UpSampling1D(2, name='decoder_max2'),
            layers.Conv1D(128, 3, activation='relu', padding='same', name='decoder_conv_3'),
            #layers.BatchNormalization(),
            #layers.UpSampling1D(2, padding='same', name='decoder_max3'),
            layers.UpSampling1D(2, name='decoder_max3'),
            #layers.Flatten(),
            layers.Conv1D(aa_length, 3, activation='sigmoid', padding='same', name='output'),
        ])
        self.decoder_layer.summary()

    def call(self, inputs, **kwargs):
        reconstructed = self.decoder_layer(inputs)
        return reconstructed

class CARVae(K.Model):
    """Convolutional Variational Autoencoder"""
    def __init__(self, size_of_inputs, latent_size, **kwargs):
        super().__init__(**kwargs)
        self.vae_encoder = Encoder(size_of_inputs, latent_size)
        self.vae_decoder = Decoder(size_of_inputs, latent_size)

    def call(self, inputs, **kwargs):
        z_mean, z_log_sigma = self.vae_encoder(inputs)
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        z = z_mean + tf.exp(0.5 * z_log_sigma) * epsilon
        reconstruction = self.vae_decoder(z)
        cross_ent = tf.nn.sigmoid_cross_entropy_with_logits(logits=reconstruction, labels=inputs)
        logpx_z = tf.reduce_sum(cross_ent, axis=[1, 2])
        logpz = log_normal_pdf(z, 0.0, 0.0)
        logqz_x = log_normal_pdf(z, z_mean, z_log_sigma)
        vaeloss = - tf.reduce_mean(logpx_z + logpz - logqz_x)

        #reconstruction = tf.squeeze(reconstruction, axis=-1)
        # reconstruction = tf.squeeze(reconstruction)
        # reconstruction_loss = K.backend.mean(
        #     K.backend.sum(
        #         K.losses.binary_crossentropy(inputs, reconstruction), ))
        # kl_loss = 1 + z_log_sigma - K.backend.square(z_mean) - K.backend.exp(z_log_sigma)
        # kl_loss = K.backend.sum(kl_loss, axis=-1)
        # kl_loss *= -0.5
        # vaeloss = K.backend.mean(reconstruction_loss + kl_loss)
        self.add_loss(vaeloss)
        return reconstruction
