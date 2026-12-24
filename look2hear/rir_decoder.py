"""Decode effective time-domain responses from DAMSEP's complex CTFs."""

import numpy as np
from scipy.signal import fftconvolve
import torch
from torch.nn.functional import pad


def _sweep_pair(sample_rate):
    """Logarithmic sweep and its inverse filter, both padded for the STFT."""
    n = int(8.192 * sample_rate)
    w1 = 2 * np.pi * 62.5 / sample_rate
    w2 = 2 * np.pi * (sample_rate / 2) / sample_rate
    t = np.arange(n, dtype=np.float64) / (n - 1)
    ratio = np.log(w2 / w1)
    sweep = np.sin(w1 * (n - 1) / ratio * (np.exp(t * ratio) - 1))
    inverse = sweep[::-1] * (w2 / w1) ** (-t)
    inverse /= np.pi * n * (w1 / w2 - 1) / (2 * (w2 - w1) * np.log(w1 / w2))
    sweep[:256] *= np.hanning(512)[:256]
    sweep[-128:] *= np.hanning(256)[:128][::-1]
    return np.pad(sweep.astype(np.float32), 512), np.pad(inverse.astype(np.float32), 512)


def decode_responses(ctf, sample_rate=8000):
    """Return one peak-aligned effective response per source, shape [sources, samples]."""
    if ctf.ndim != 4 or ctf.shape[1:3] != (2, 257):
        raise ValueError("Expected CTFs of shape [sources, 2, 257, taps]")
    sweep, inverse = _sweep_pair(sample_rate)
    # The sweep decoder uses a shorter square-root Hann window than the model.
    window = torch.hann_window(256).sqrt().to(ctf.device)
    params = dict(n_fft=512, hop_length=128, win_length=256, window=window)
    spectrum = torch.stft(
        torch.from_numpy(sweep).to(ctf.device), return_complex=True, **params
    )
    taps = ctf.size(-1)
    frames = pad(spectrum, (taps - 1, taps - 1)).unfold(1, taps, 1)
    filters = torch.complex(ctf[:, 0], ctf[:, 1]).flip(-1)
    filtered = torch.matmul(frames.unsqueeze(0), filters.unsqueeze(-1)).squeeze(-1)
    waves = torch.istft(filtered, **params).detach().cpu().numpy()

    # Retain 2.5 ms before the peak and 1 s from the peak onwards.
    lead = round(0.0025 * sample_rate)
    length = lead + sample_rate
    result = np.zeros((len(waves), length), dtype=np.float32)
    for row, wave in zip(result, waves):
        raw = fftconvolve(inverse, wave, mode="full").astype(np.float64)
        peak = int(np.argmax(np.abs(raw)))
        start = peak - lead
        clip = raw[max(0, start):start + length]
        offset = max(0, -start)
        row[offset:offset + len(clip)] = clip / max(1.0, abs(raw[peak]))
    return result
