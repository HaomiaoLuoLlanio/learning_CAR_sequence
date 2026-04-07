import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
 
 
def log_normal_pdf(sample, mean, logvar, raxis=1):
    log2pi = torch.log(torch.tensor(2.0 * np.pi))
    return torch.sum(
        -0.5 * ((sample - mean) ** 2.0 * torch.exp(-logvar) + logvar + log2pi),
        dim=raxis
    )
 
 
class Sampling(nn.Module):
    def __init__(self):
        super().__init__()
 
    def forward(self, z_mean, z_log_sigma):
        epsilon = torch.randn_like(z_mean)
        return z_mean + torch.exp(0.5 * z_log_sigma) * epsilon
 
 
class Encoder(nn.Module):
    def __init__(self, input_size, latent_size):
        super().__init__()
        set_size, seq_length, aa_length = input_size
        self.latent_dim = latent_size[0]
 
        # Conv1D in PyTorch: input shape is (batch, channels, length)
        # Input comes in as (batch, seq_length, aa_length) — we'll permute in forward()
        self.encoder_layer = nn.Sequential(
            # Conv block 1
            nn.Conv1d(aa_length, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Conv block 2
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Conv block 3
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Flatten(),
        )
 
        # Compute flattened size after 3 max-pool halvings
        flattened_size = 32 * (seq_length // 8)
        self.mean_layer = nn.Linear(flattened_size, self.latent_dim)
        self.logvar_layer = nn.Linear(flattened_size, self.latent_dim)
 
    def forward(self, x):
        # x: (batch, seq_length, aa_length) -> permute to (batch, aa_length, seq_length)
        x = x.permute(0, 2, 1)
        x = self.encoder_layer(x)
        z_mean = self.mean_layer(x)
        z_log_sigma = self.logvar_layer(x)
        return z_mean, z_log_sigma
 
 
class Decoder(nn.Module):
    def __init__(self, input_size, latent_size):
        super().__init__()
        batch_size, seq_length, aa_length = input_size
        print(input_size, latent_size)
        latent_dim = latent_size[0]
        self.start_size = round(seq_length / 2 ** 3)
        self.aa_length = aa_length
 
        self.fc = nn.Linear(latent_dim, self.start_size * 32)
 
        self.decoder_layer = nn.Sequential(
            # Upsample block 1
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2),
            # Upsample block 2
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Upsample(scale_factor=2),
            # Upsample block 3
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Upsample(scale_factor=2),
            # Output conv
            nn.Conv1d(128, aa_length, kernel_size=3, padding=1),
        )
 
    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 32, self.start_size)  # (batch, 32, start_size)
        x = self.decoder_layer(x)                    # (batch, aa_length, seq_length)
        x = x.permute(0, 2, 1)                       # (batch, seq_length, aa_length)
        return x
 
 
class CARVae(nn.Module):
    """Convolutional Variational Autoencoder"""
 
    def __init__(self, size_of_inputs, latent_size):
        super().__init__()
        self.vae_encoder = Encoder(size_of_inputs, latent_size)
        self.vae_decoder = Decoder(size_of_inputs, latent_size)
        self.sampling = Sampling()
 
    def forward(self, inputs):
        z_mean, z_log_sigma = self.vae_encoder(inputs)
        z = self.sampling(z_mean, z_log_sigma)
        reconstruction = self.vae_decoder(z)
 
        # Reconstruction loss (BCE with logits, summed over seq and aa dims)
        cross_ent = F.binary_cross_entropy_with_logits(
            reconstruction, inputs, reduction='none'
        )
        recon_loss = cross_ent.sum(dim=[1, 2])
 
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(
            1 + z_log_sigma - z_mean ** 2 - torch.exp(z_log_sigma), dim=-1
        )
 
        vae_loss = (recon_loss + 2.0 * kl_loss).mean()
        return reconstruction, vae_loss