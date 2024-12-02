import tensorflow as tf
import keras
from keras.backend import shape, exp
from keras import layers, Model
import numpy 

class Sampling(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seed_generator = keras.random.SeedGenerator(1984)

    def call(self, input):
        z_mean, z_log_sigma = input
        batch = shape(z_mean)[0]
        dimension = shape(z_mean)[1]
        epsilon = keras.random.normal(shape=(batch, dimension), seed=self.seed_generator)
        return z_mean + exp(0.5 * z_log_sigma) * epsilon

class Encoder(Model):
    """A convolutional encoder"""
    def __init__(self, conv1_node, conv2_node, filters, input_dim, pool_size, latent_dim):
        super().__init__()
        self.conv1 = layers.Conv1D(conv1_node, filter=filters, activation='relu', padding='same')
        self.conv2 = layers.Conv1D(conv2_node, filter=filters, activation='relu', padding='same')
        self.maxpool = layers.MaxPool1D(pool_size=pool_size, padding='same')

        def call(self, inputs):
            self.input = K.Input(shape=(input_dim, ))
            x = self.conv1(16, (3, 3), activation='relu', padding='same')(self.input)
            x = layers.MaxPooling2D((2, 2), padding='same')(x)
            x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)
            x = layers.MaxPooling2D((2, 2), padding='same')(x)
            x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)
            x = layers.MaxPooling2D((2, 2), padding='same')(x)
            encoded = layers.Flatten()(x)
            z_mean = layers.Dense(latent_dim)(encoded)
            z_log_sigma = layers.Dense(latent_dim)(encoded)
            z = Sampling()([z_mean, z_log_sigma])
            conv_encoder = Model(inputs, [z_mean, z_log_sigma, z], name='encoder')


class Decoder(K.Model):
    """A convolutional decoder"""

class CARVAE(K.Model):
    """A variational autoencoder for CAR motifs"""
    def __init__(self, dim, latent_dim):
        super().__init__()
        self.input_dim = dim
        self.latent_dim = latent_dim
        self.encoder = Encoder(self.input_dim, self.latent_dim)
        self.decoder = Decoder(self.latent_dim)

    def call(self, inputs):
        z_mean, z_log_sigma, z = self.encoder(inputs)
        reconstruction = self.decoder(z)
        reconstruction = tf.squeeze(reconstruction, axis=-1)
        reconstruction_loss = ops.mean(
            ops.sum(
                K.losses.binary_crossentropy(inputs, reconstruction), ))
        kl_loss = 1 + z_log_sigma - ops.square(z_mean) - ops.exp(z_log_sigma)
        kl_loss = ops.sum(kl_loss, axis=-1)
        kl_loss *= -0.5
        vaeloss = ops.mean(reconstruction_loss + kl_loss)
        self.add_loss(vaeloss)
        return reconstruction
