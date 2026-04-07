import os
import sys

import argparse

import numpy as np
import tensorflow as tf


import pandas as pd
import tensorflow.keras as K
from matplotlib import pyplot as plt


from model import CARVae

ALL_AAS = 'ACDEFGHIKLMNPQRSTUVWXY'
PADDING_CHAR = "X"
AA_INDEX = {aa: i for i, aa in enumerate(ALL_AAS)}
AA_INDEX[PADDING_CHAR] = len(ALL_AAS)

def one_hot_encoder(sequence, max_length=512):
    encoded = np.zeros((len(sequence), len(ALL_AAS) + 1), dtype=np.float32)
    for i, aa in enumerate(sequence):
        if aa in AA_INDEX:
            if i < max_length:
                index = AA_INDEX.get(aa, AA_INDEX[PADDING_CHAR])
                encoded[i, AA_INDEX[aa]] = 1
        else:
            raise ValueError(f'Invalid amino acid {aa} in sequence.')
    return encoded

def preprocessing(df, phenotype_col, max_length=512, encoding="one-hot"):
    """
    open the file and return the array of sequence
    :param df: pd.DataFrame
         sequence data
    :param batch_size: int
        sampling number of one batch
    :param encoding: str 
        the way to encode the sequence of amino acids
    :return: 
    """
    # Padding the sequence
    if (max_length % 8) == 0:
        pass
    else:
        max_length = max_length + (8 - max_length % 8)

    seqs = []; y_labels = []
    for row in range(len(df['sequence'])):
        seq = str(df.loc[row, 'sequence']).replace(' ', ''); y = df.loc[row, phenotype_col]
        if encoding == "one-hot":
            if len(seq) < max_length:
                seq += PADDING_CHAR * (max_length - len(seq))
            else:
                seq = seq[:max_length]
            encoded_seq = one_hot_encoder(seq,max_length)
            seqs.append(encoded_seq)
            y_labels.append(y)
        else:
            NotImplementedError("This block will be implemented in the future.")

    return np.array(seqs, dtype=np.float32), np.array(y_labels, dtype=np.float32)

def train(training_set,
          testing_set,
          phenotype_col,
          max_length,
          epochs,
          learning_rate,
          batch_size):
    """
        training Variational Autoencoder
    :param training_set:
    :param testing_set:
    :param phenotype_col:
    :param epochs:
    :param learning_rate:
    :param batch_size:
    :return:
    """
    # Load data from file
    train_df = pd.read_csv(training_set, encoding='unicode_escape', sep=',')
    test_df = pd.read_csv(testing_set, encoding='unicode_escape', sep=',')
    x_train, y_train = preprocessing(train_df, phenotype_col, max_length=max_length)
    x_test, y_test = preprocessing(test_df, phenotype_col, max_length=max_length)
    # Create VAE
    conv_car_vae = CARVae(size_of_inputs=x_train.shape, latent_size=(2,))
    #K.utils.plot_model(conv_car_vae, to_file='model_arch.png', show_shapes=True, show_layer_names=True)
    conv_car_vae.compile(optimizer=K.optimizers.Adam(learning_rate=learning_rate))
    history = conv_car_vae.fit(x_train,
                     x_train,
                     epochs=epochs,
                     batch_size=batch_size,
                     validation_split=0.1,
                     shuffle=True,
                     verbose=1)
    print(history.history.keys())
    # Save the model
    conv_car_vae.save('./model/vae')

    # Plot the loss of training epochs
    p1=plt.plot(history.history['loss'])
    p2=plt.plot(history.history['val_loss'])
    plt.title('Reconstruction Loss')
    plt.ylabel('loss')
    plt.xlabel('No. epoch')
    plt.yscale('log')
    plt.legend(['training', 'validation'])
    plt.show()
    plt.savefig('./figures/CARVae_training_loss.png')

    # Plot the latent space for test dataset
    x_test_encoded = conv_car_vae.vae_encoder.predict(x_test)
    plt.figure(figsize=(10, 6))
    plt.scatter(x_test_encoded[0][:, 0], x_test_encoded[0][:, 1], c=y_test, cmap='viridis')
    plt.xlabel("Latent dimension 1")
    plt.ylabel("latent dimension 2")
    plt.colorbar()
    plt.savefig('./figures/latent_space_testing.png')

    # Plot the latent space for train dataset
    x_train_encoded = conv_car_vae.vae_encoder.predict(x_train)
    plt.figure(figsize=(10, 6))
    plt.scatter(x_train_encoded[0][:, 0], x_train_encoded[0][:, 1], c=y_train, cmap='viridis')
    plt.xlabel("Latent dimension 1")
    plt.ylabel("latent dimension 2")
    plt.colorbar()
    plt.savefig('./figures/latent_space_training.png')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, required=False, default=10,
                        help='number of epochs')
    parser.add_argument('--learning_rate', type=float, required=False, default=0.001,
                        help='learning rate')
    parser.add_argument('--batch_size', type=int, required=False, default=10,
                        help='batch size')
    parser.add_argument('--max_length', type=int, required=False, default=512,
                        help='The maximum length of the sequence')
    parser.add_argument('--encoder', type=str, required=False, default='one-hot',
                        help='The maximum length of the sequence')
    parser.add_argument('--train_data_dir', type=str, required=False, default=None,
                        help='training data file')
    parser.add_argument('--valid_data_dir', type=str, required=False, default=None,
                        help='testing data file')
    parser.add_argument('--test_data_dir', type=str, required=False, default=None,
                        help='testing data file')

    parser.add_argument('--phenotype', type=str, required=True, default="cytotoxicity label",
                        help='The column name of the phenotype in the data files')
    args = parser.parse_args()

    train(args.train_data_dir,
          args.test_data_dir,
          args.phenotype,
          args.max_length,
          args.epochs,
          args.learning_rate,
          args.batch_size)

if __name__ == '__main__':
    main()
