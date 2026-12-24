"""Shared dereverberation and CTF estimation, adapted from Rec-RIR (MIT)."""

import torch
from torch import nn
from mamba_ssm import Mamba


class LinearGroup(nn.Module):
    """A separate linear map across frequency bins for each compressed channel."""

    def __init__(self, groups, bins):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(groups, bins, bins))
        self.bias = nn.Parameter(torch.zeros(groups, bins))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return torch.einsum("...gh,gkh->...gk", x, self.weight) + self.bias


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def temporal_pass(x, norm, mixer):
    """Run a temporal Mamba block independently at each frequency."""
    batch, freqs, frames, hidden = x.shape
    x = norm(x).reshape(batch * freqs, frames, hidden)
    return mixer(x).reshape(batch, freqs, frames, hidden)


class SpatialNetLayer(nn.Module):
    def __init__(self, hidden, full):
        super().__init__()

        def frequency_conv():
            return nn.Sequential(
                ChannelNorm(hidden),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding="same", groups=8),
                nn.PReLU(hidden),
            )

        self.fconv1 = frequency_conv()
        self.norm_full = nn.LayerNorm(hidden)
        self.squeeze = nn.Sequential(nn.Conv1d(hidden, 8, 1), nn.SiLU())
        self.full = full
        self.unsqueeze = nn.Sequential(nn.Conv1d(8, hidden, 1), nn.SiLU())
        self.fconv2 = frequency_conv()

        # Preserve the parameter names used by the released checkpoint.
        self.norm_mhsa = nn.LayerNorm(hidden)
        self.mhsa_f = Mamba(hidden, d_state=16, d_conv=4, expand=2)
        self.norm_tconvffn = nn.LayerNorm(hidden)
        self.tconvffn_b = Mamba(hidden, d_state=16, d_conv=4, expand=2)

    @staticmethod
    def _frequency_pass(x, *modules):
        batch, freqs, frames, hidden = x.shape
        x = x.permute(0, 2, 3, 1).reshape(batch * frames, hidden, freqs).contiguous()
        for module in modules:
            x = module(x)
        return x.reshape(batch, frames, hidden, freqs).permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        x = x + self._frequency_pass(x, self.fconv1)
        x = x + self._frequency_pass(
            self.norm_full(x), self.squeeze, self.full, self.unsqueeze
        )
        x = x + self._frequency_pass(x, self.fconv2)
        x = x + temporal_pass(x, self.norm_mhsa, self.mhsa_f)
        return x + temporal_pass(x.flip(-2), self.norm_tconvffn, self.tconvffn_b).flip(-2)


class NarrowBandLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm_mamba_t_f = nn.LayerNorm(hidden)
        self.mamba_t_f = Mamba(hidden, d_state=16, d_conv=4, expand=2)
        self.norm_mamba_t_b = nn.LayerNorm(hidden)
        self.mamba_t_b = Mamba(hidden, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        x = x + temporal_pass(x, self.norm_mamba_t_f, self.mamba_t_f)
        return x + temporal_pass(x.flip(-2), self.norm_mamba_t_b, self.mamba_t_b).flip(-2)


class FuseLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.beta = nn.Parameter(torch.tensor(0.5))

    def forward(self, reverberant, clean):
        return self.alpha * reverberant + self.beta * clean


class BiSpatialNet(nn.Module):
    """Predict a clean spectrum and a complex 60-tap response per frequency."""

    def __init__(self, bins=257, hidden=64, taps=60):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=(1, 5), padding=(0, 2)), nn.PReLU()
        )
        # Both cross-band blocks share a single full-band linear transform.
        full = LinearGroup(8, bins)
        self.noise_layers = nn.Sequential(*(SpatialNetLayer(hidden, full) for _ in range(2)))
        self.ctf_layers = nn.Sequential(*(NarrowBandLayer(hidden) for _ in range(6)))

        def projection(output_size):
            return nn.Sequential(
                nn.Linear(hidden, hidden), nn.LeakyReLU(), nn.Linear(hidden, output_size)
            )

        self.decoder_rev = projection(2)
        self.decoder_CTF = projection(2 * taps)
        self.compress_CTF = FuseLayer()
        self.weight_layer = projection(1)
        self.weight_layer.append(nn.Softmax(dim=2))

    def forward(self, spectrum):
        reverberant = self.encoder(spectrum).permute(0, 2, 3, 1)
        clean = self.noise_layers(reverberant)
        speech = self.decoder_rev(clean).permute(0, 3, 1, 2)
        features = self.ctf_layers(self.compress_CTF(reverberant, clean))
        pooled = (features * self.weight_layer(features)).sum(dim=2, keepdim=True)
        batch, bins = pooled.shape[:2]
        ctf = self.decoder_CTF(pooled).reshape(batch, bins, 2, -1)
        return ctf.permute(0, 2, 1, 3), speech
