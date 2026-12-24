"""DAMSEP inference with an SPMamba separation backbone."""

import math
from functools import partial

import torch
from mamba_ssm.modules.mamba_simple import Block, Mamba
from torch import nn
from torch.nn import functional as F
from torch.nn import init
from torch.nn.parameter import Parameter

from ..layers import STFT
from .RecRIR import BiSpatialNet


class TorchRMSNorm(nn.Module):
    """Use ordinary PyTorch ops for GPUs without compatible Triton kernels."""

    def __init__(self, hidden_size, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x):
        variance = x.float().square().mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


class MambaBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        def block():
            return Block(
                channels,
                mixer_cls=partial(Mamba, layer_idx=0, d_state=16, d_conv=4, expand=4),
                norm_cls=TorchRMSNorm,
                fused_add_norm=False,
            )

        self.forward_blocks = nn.ModuleList([block()])
        self.backward_blocks = nn.ModuleList([block()])

    def forward(self, x):
        forward, residual = self.forward_blocks[0](x)
        backward, reverse_residual = self.backward_blocks[0](x.flip(1))
        return torch.cat([forward + residual, (backward + reverse_residual).flip(1)], dim=-1)


class SPMamba(nn.Module):
    """Separate an 8 kHz mono mixture and estimate a CTF for each source."""

    def __init__(
        self, sample_rate=8000, n_srcs=2, n_fft=256, stride=64, n_layers=6,
        attn_n_head=4, attn_approx_qk_dim=512, emb_dim=16, emb_ks=8, emb_hs=1,
        eps=1e-5,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_srcs = n_srcs
        self.stft = STFT(n_fft, stride)
        self.conv = nn.Sequential(
            nn.Conv2d(2, emb_dim, kernel_size=3, padding=1),
            nn.GroupNorm(1, emb_dim, eps=eps),
        )
        self.blocks = nn.Sequential(*(
            GridNetBlock(
                emb_dim, emb_ks, emb_hs, n_fft // 2 + 1,
                n_head=attn_n_head, approx_qk_dim=attn_approx_qk_dim, eps=eps,
            )
            for _ in range(n_layers)
        ))
        self.deconv = nn.ConvTranspose2d(emb_dim, n_srcs * 2, kernel_size=3, padding=1)
        self.ctf_stft = STFT(512, 128)
        self.recrir = BiSpatialNet()

    def forward(self, mixture):
        """Input [B,T]. Return waveforms [B,S,T] and CTFs [B*S,2,257,60]."""
        if mixture.ndim == 1:
            mixture = mixture.unsqueeze(0)
        if mixture.ndim == 3 and mixture.size(1) == 1:
            mixture = mixture.squeeze(1)
        if mixture.ndim != 2:
            raise ValueError("Expected a batch of monaural waveforms")
        batch, samples = mixture.shape
        scale = mixture.std(dim=1, keepdim=True)
        spectrum = self.stft(mixture / (scale + 1e-12))
        features = torch.stack([spectrum.real, spectrum.imag], dim=1)
        estimates = self.deconv(self.blocks(self.conv(features)))
        estimates = estimates.reshape(batch * self.n_srcs, 2, *estimates.shape[-2:])
        separated = torch.complex(estimates[:, 0], estimates[:, 1])
        x_sep = self.stft.inverse(separated, samples).reshape(batch, self.n_srcs, samples)
        x_sep = x_sep * scale.unsqueeze(-1)

        # Treat sources as independent examples for the shared response estimator.
        spectrum = self.ctf_stft(x_sep.flatten(0, 1))
        features = torch.stack([spectrum.real, spectrum.imag], dim=1).transpose(2, 3).contiguous()
        ctf, speech = self.recrir(features)
        clean = torch.complex(speech[:, 0], speech[:, 1]).transpose(1, 2)
        x_derev = self.ctf_stft.inverse(clean, samples).reshape(batch, self.n_srcs, samples)
        return {"x_sep": x_sep, "x_derev": x_derev, "rir": ctf}


class GridNetBlock(nn.Module):
    def __getitem__(self, key):
        return getattr(self, key)

    def __init__(
        self,
        emb_dim,
        emb_ks,
        emb_hs,
        n_freqs,
        n_head=4,
        approx_qk_dim=512,
        eps=1e-5,
    ):
        super().__init__()

        in_channels = emb_dim * emb_ks

        self.intra_norm = LayerNormalization4D(emb_dim, eps=eps)

        self.intra_mamba = MambaBlock(in_channels)

        self.intra_linear = nn.ConvTranspose1d(
            in_channels * 2, emb_dim, emb_ks, stride=emb_hs
        )

        self.inter_norm = LayerNormalization4D(emb_dim, eps=eps)
        self.inter_mamba = MambaBlock(in_channels)

        self.inter_linear = nn.ConvTranspose1d(
            in_channels * 2, emb_dim, emb_ks, stride=emb_hs
        )

        E = math.ceil(
            approx_qk_dim * 1.0 / n_freqs
        )  # approx_qk_dim is only approximate
        assert emb_dim % n_head == 0
        for ii in range(n_head):
            self.add_module(
                "attn_conv_Q_%d" % ii,
                nn.Sequential(
                    nn.Conv2d(emb_dim, E, 1),
                    nn.PReLU(),
                    LayerNormalization4DCF((E, n_freqs), eps=eps),
                ),
            )
            self.add_module(
                "attn_conv_K_%d" % ii,
                nn.Sequential(
                    nn.Conv2d(emb_dim, E, 1),
                    nn.PReLU(),
                    LayerNormalization4DCF((E, n_freqs), eps=eps),
                ),
            )
            self.add_module(
                "attn_conv_V_%d" % ii,
                nn.Sequential(
                    nn.Conv2d(emb_dim, emb_dim // n_head, 1),
                    nn.PReLU(),
                    LayerNormalization4DCF((emb_dim // n_head, n_freqs), eps=eps),
                ),
            )
        self.add_module(
            "attn_concat_proj",
            nn.Sequential(
                nn.Conv2d(emb_dim, emb_dim, 1),
                nn.PReLU(),
                LayerNormalization4DCF((emb_dim, n_freqs), eps=eps),
            ),
        )

        self.emb_dim = emb_dim
        self.emb_ks = emb_ks
        self.emb_hs = emb_hs
        self.n_head = n_head

    def forward(self, x):
        """GridNetBlock Forward.

        Args:
            x: [B, C, T, Q]
            out: [B, C, T, Q]
        """
        B, C, old_T, old_Q = x.shape
        T = math.ceil((old_T - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        Q = math.ceil((old_Q - self.emb_ks) / self.emb_hs) * self.emb_hs + self.emb_ks
        x = F.pad(x, (0, Q - old_Q, 0, T - old_T))

        # Intra-frame processing along frequency
        input_ = x
        intra = self.intra_norm(input_)  # [B, C, T, Q]
        intra = (
            intra.transpose(1, 2).contiguous().view(B * T, C, Q)
        )  # [BT, C, Q]
        intra = F.unfold(
            intra[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1)
        )  # [BT, C*emb_ks, -1]
        intra = intra.transpose(1, 2)  # [BT, -1, C*emb_ks]
        intra = self.intra_mamba(intra)  # [BT, -1, H]
        intra = intra.transpose(1, 2)  # [BT, H, -1]
        intra = self.intra_linear(intra)  # [BT, C, Q]
        intra = intra.view([B, T, C, Q])
        intra = intra.transpose(1, 2).contiguous()  # [B, C, T, Q]
        intra = intra + input_  # [B, C, T, Q]

        # Inter-frame processing along time
        input_ = intra
        inter = self.inter_norm(input_)  # [B, C, T, F]
        inter = (
            inter.permute(0, 3, 1, 2).contiguous().view(B * Q, C, T)
        )  # [BF, C, T]
        inter = F.unfold(
            inter[..., None], (self.emb_ks, 1), stride=(self.emb_hs, 1)
        )  # [BF, C*emb_ks, -1]
        inter = inter.transpose(1, 2)  # [BF, -1, C*emb_ks]
        inter = self.inter_mamba(inter)  # [BF, -1, H]
        inter = inter.transpose(1, 2)  # [BF, H, -1]
        inter = self.inter_linear(inter)  # [BF, C, T]
        inter = inter.view([B, Q, C, T])
        inter = inter.permute(0, 2, 3, 1).contiguous()  # [B, C, T, Q]
        inter = inter + input_  # [B, C, T, Q]

        # attention
        inter = inter[..., :old_T, :old_Q]
        batch = inter

        all_Q, all_K, all_V = [], [], []
        for ii in range(self.n_head):
            all_Q.append(self["attn_conv_Q_%d" % ii](batch))  # [B, C, T, Q]
            all_K.append(self["attn_conv_K_%d" % ii](batch))  # [B, C, T, Q]
            all_V.append(self["attn_conv_V_%d" % ii](batch))  # [B, C, T, Q]

        Q = torch.cat(all_Q, dim=0)  # [B', C, T, Q]
        K = torch.cat(all_K, dim=0)  # [B', C, T, Q]
        V = torch.cat(all_V, dim=0)  # [B', C, T, Q]

        Q = Q.transpose(1, 2)
        Q = Q.flatten(start_dim=2)  # [B', T, C*Q]
        K = K.transpose(1, 2)
        K = K.flatten(start_dim=2)  # [B', T, C*Q]
        V = V.transpose(1, 2)  # [B', T, C, Q]
        old_shape = V.shape
        V = V.flatten(start_dim=2)  # [B', T, C*Q]
        emb_dim = Q.shape[-1]

        attn_mat = torch.matmul(Q, K.transpose(1, 2)) / (emb_dim**0.5)  # [B', T, T]
        attn_mat = F.softmax(attn_mat, dim=2)  # [B', T, T]
        V = torch.matmul(attn_mat, V)  # [B', T, C*Q]

        V = V.reshape(old_shape)  # [B', T, C, Q]
        V = V.transpose(1, 2)  # [B', C, T, Q]
        emb_dim = V.shape[1]

        batch = V.view([self.n_head, B, emb_dim, old_T, -1])  # [n_head, B, C, T, Q])
        batch = batch.transpose(0, 1)  # [B, n_head, C, T, Q])
        batch = batch.contiguous().view(
            [B, self.n_head * emb_dim, old_T, -1]
        )  # [B, C, T, Q])
        batch = self["attn_concat_proj"](batch)  # [B, C, T, Q])

        out = batch + inter
        return out


class LayerNormalization4D(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        param_size = [1, input_dimension, 1, 1]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)
        init.zeros_(self.beta)
        self.eps = eps

    def forward(self, x):
        if x.ndim == 4:
            _, C, _, _ = x.shape
            stat_dim = (1,)
        else:
            raise ValueError("Expect x to have 4 dimensions, but got {}".format(x.ndim))
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,1,T,F]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,1,T,F]
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat


class LayerNormalization4DCF(nn.Module):
    def __init__(self, input_dimension, eps=1e-5):
        super().__init__()
        assert len(input_dimension) == 2
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.gamma = Parameter(torch.Tensor(*param_size).to(torch.float32))
        self.beta = Parameter(torch.Tensor(*param_size).to(torch.float32))
        init.ones_(self.gamma)
        init.zeros_(self.beta)
        self.eps = eps

    def forward(self, x):
        if x.ndim == 4:
            stat_dim = (1, 3)
        else:
            raise ValueError("Expect x to have 4 dimensions, but got {}".format(x.ndim))
        mu_ = x.mean(dim=stat_dim, keepdim=True)  # [B,1,T,1]
        std_ = torch.sqrt(
            x.var(dim=stat_dim, unbiased=False, keepdim=True) + self.eps
        )  # [B,1,T,F]
        x_hat = ((x - mu_) / std_) * self.gamma + self.beta
        return x_hat
