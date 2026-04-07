import os
import argparse

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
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
                encoded[i, AA_INDEX[aa]] = 1
        else:
            raise ValueError(f'Invalid amino acid {aa} in sequence.')
    return encoded


def preprocessing(df, phenotype_col, max_length=512, encoding="one-hot"):
    """
    Preprocess a DataFrame of sequences into one-hot encoded arrays.

    :param df: pd.DataFrame with 'sequence' column and a phenotype column
    :param phenotype_col: str, column name for labels
    :param max_length: int, max sequence length (rounded up to nearest multiple of 8)
    :param encoding: str, encoding type (only 'one-hot' supported)
    :return: (np.ndarray, np.ndarray) — encoded sequences and labels
    """
    if max_length % 8 != 0:
        max_length = max_length + (8 - max_length % 8)

    seqs = []
    y_labels = []
    for row in range(len(df['sequence'])):
        seq = str(df.loc[row, 'sequence']).replace(' ', '')
        y = df.loc[row, phenotype_col]
        if encoding == "one-hot":
            if len(seq) < max_length:
                seq += PADDING_CHAR * (max_length - len(seq))
            else:
                seq = seq[:max_length]
            encoded_seq = one_hot_encoder(seq, max_length)
            seqs.append(encoded_seq)
            y_labels.append(y)
        else:
            raise NotImplementedError("This block will be implemented in the future.")

    return np.array(seqs, dtype=np.float32), np.array(y_labels, dtype=np.float32)


def train(training_set,
          testing_set,
          phenotype_col,
          max_length,
          epochs,
          learning_rate,
          batch_size):
    """
    Train a Convolutional Variational Autoencoder on amino acid sequences.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load and preprocess data
    train_df = pd.read_csv(training_set, encoding='unicode_escape', sep=',')
    test_df = pd.read_csv(testing_set, encoding='unicode_escape', sep=',')
    x_train, y_train = preprocessing(train_df, phenotype_col, max_length=max_length)
    x_test, y_test = preprocessing(test_df, phenotype_col, max_length=max_length)

    # Build tensors
    x_train_t = torch.tensor(x_train)
    x_test_t = torch.tensor(x_test)
    y_train_t = torch.tensor(y_train)
    y_test_t = torch.tensor(y_test)

    # Train/validation split (90/10)
    dataset = TensorDataset(x_train_t, y_train_t)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Build model
    conv_car_vae = CARVae(size_of_inputs=x_train.shape, latent_size=(2,)).to(device)
    optimizer = optim.Adam(conv_car_vae.parameters(), lr=learning_rate)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # Training
        conv_car_vae.train()
        running_loss = 0.0
        for x_batch, _ in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()
            _, loss = conv_car_vae(x_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x_batch.size(0)
        epoch_train_loss = running_loss / train_size

        # Validation
        conv_car_vae.eval()
        val_running_loss = 0.0
        with torch.no_grad():
            for x_batch, _ in val_loader:
                x_batch = x_batch.to(device)
                _, loss = conv_car_vae(x_batch)
                val_running_loss += loss.item() * x_batch.size(0)
        epoch_val_loss = val_running_loss / val_size

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        print(f"Epoch {epoch+1}/{epochs}  train_loss={epoch_train_loss:.4f}  val_loss={epoch_val_loss:.4f}")

    # Save model
    os.makedirs('./model', exist_ok=True)
    torch.save(conv_car_vae.state_dict(), './model/vae.pth')
    print("Model saved to ./model/vae.pth")

    # Plot training loss
    os.makedirs('./figures', exist_ok=True)
    plt.figure()
    plt.plot(train_losses, label='training')
    plt.plot(val_losses, label='validation')
    plt.title('Reconstruction Loss')
    plt.ylabel('loss')
    plt.xlabel('No. epoch')
    plt.yscale('log')
    plt.legend()
    plt.savefig('./figures/CARVae_training_loss.png')
    plt.show()

    # Encode test set and plot latent space
    conv_car_vae.eval()
    with torch.no_grad():
        z_mean_test, _ = conv_car_vae.vae_encoder(x_test_t.to(device))
        z_mean_test = z_mean_test.cpu().numpy()

    plt.figure(figsize=(10, 6))
    plt.scatter(z_mean_test[:, 0], z_mean_test[:, 1], c=y_test, cmap='viridis')
    plt.xlabel("Latent dimension 1")
    plt.ylabel("Latent dimension 2")
    plt.colorbar()
    plt.savefig('./figures/latent_space_testing.png')

    # Encode train set and plot latent space
    with torch.no_grad():
        z_mean_train, _ = conv_car_vae.vae_encoder(x_train_t.to(device))
        z_mean_train = z_mean_train.cpu().numpy()

    plt.figure(figsize=(10, 6))
    plt.scatter(z_mean_train[:, 0], z_mean_train[:, 1], c=y_train, cmap='viridis')
    plt.xlabel("Latent dimension 1")
    plt.ylabel("Latent dimension 2")
    plt.colorbar()
    plt.savefig('./figures/latent_space_training.png')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--encoder', type=str, default='one-hot')
    parser.add_argument('--train_data_dir', type=str, default=None)
    parser.add_argument('--valid_data_dir', type=str, default=None)
    parser.add_argument('--test_data_dir', type=str, default=None)
    parser.add_argument('--phenotype', type=str, required=True,
                        help='Column name of the phenotype in the data files')
    args = parser.parse_args()

    train(
        args.train_data_dir,
        args.test_data_dir,
        args.phenotype,
        args.max_length,
        args.epochs,
        args.learning_rate,
        args.batch_size,
    )


if __name__ == '__main__':
    main()
