"""STFT and inverse STFT for equal-length waveform batches."""

import torch
from torch import nn


class STFT(nn.Module):
    def __init__(self, n_fft, hop):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop

    def _window(self, waveform):
        return torch.hann_window(self.n_fft, device=waveform.device, dtype=waveform.dtype)

    def forward(self, waveforms):
        """[batch, samples] -> [batch, frames, frequencies]."""
        spec = torch.stft(
            waveforms, self.n_fft, self.hop, window=self._window(waveforms), return_complex=True
        )
        return spec.transpose(1, 2)

    def inverse(self, spectra, length):
        return torch.istft(
            spectra.transpose(1, 2), self.n_fft, self.hop,
            window=self._window(spectra.real), length=length,
        )
