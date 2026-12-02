"""Physically-motivated, differentiable complex-baseband waveform channel.

This module upgrades the simplified symbol-level model ``y = h z + sqrt(rho) s + n``
to a waveform-level simulation in which the legitimate signal and an *independent*
interferer are pulse-shaped, propagate through *separate* flat Rayleigh channels, and are
superposed at the receiver (plus AWGN) before matched filtering and symbol-rate sampling.
The interferer is **not** assumed synchronous: it carries its own fading, an arbitrary
(fractional) timing delay, and a carrier-frequency offset (CFO). The jamming waveform is
**fixed** (never optimized) -- consistent with the paper's threat model.

Everything is ``torch`` so gradients flow encoder <-> decoder (and no jammer parameters are
trained).

Design choices (see ``claude/waveform-channel.md`` for the math and remaining idealizations):
  * Pulse shape: unit-energy root-raised-cosine (RRC); RRC(tx) * RRC(rx) = raised cosine,
    Nyquist => zero ISI at symbol-spaced samples, and unit filter energy makes the matched
    filter peak == 1, so recovered symbols equal transmitted symbols under ideal conditions.
  * Flat block Rayleigh fading per link (one complex gain per frame); perfect-CSI zero
    forcing on the legitimate gain only (it is a scalar, so it commutes with the linear
    matched filter). Multipath is deliberately NOT implemented with a main-tap-only
    equalizer; enabling it raises ``NotImplementedError``.
  * Power calibration uses *average* (pre-fading) transmit powers so that the configured
    average SNR/SIR are met while the *instantaneous* post-fading ratios still vary with
    |h_s|^2 and |h_j|^2 -- fading is preserved, not normalized away.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------------------
def rrc_filter(beta: float, sps: int, span: int,
               device=None, dtype=torch.float32) -> torch.Tensor:
    """Unit-energy root-raised-cosine taps. Length ``2*span*sps + 1`` (odd, centered).

    ``beta`` roll-off in [0,1), ``sps`` samples per symbol, ``span`` one-sided symbol span.
    """
    N = span * sps
    n = torch.arange(-N, N + 1, dtype=torch.float64)
    t = n / sps  # time in symbols
    b = float(beta)
    pi = math.pi
    h = torch.empty_like(t)

    # generic term (t != 0, t != +/- 1/(4b))
    denom = pi * t * (1.0 - (4.0 * b * t) ** 2)
    num = torch.sin(pi * t * (1.0 - b)) + 4.0 * b * t * torch.cos(pi * t * (1.0 + b))
    generic = num / denom

    # t == 0
    h0 = 1.0 - b + 4.0 * b / pi
    # t == +/- 1/(4b)  (only if b > 0)
    if b > 0:
        hs = (b / math.sqrt(2.0)) * (
            (1.0 + 2.0 / pi) * math.sin(pi / (4.0 * b))
            + (1.0 - 2.0 / pi) * math.cos(pi / (4.0 * b))
        )
    else:
        hs = 0.0

    h = generic.clone()
    eps = 1e-8
    h[torch.abs(t) < eps] = h0
    if b > 0:
        sing = torch.abs(torch.abs(4.0 * b * t) - 1.0) < 1e-6
        h[sing] = hs

    h = h.to(dtype)
    h = h / torch.sqrt(torch.sum(h ** 2).clamp_min(1e-12))  # unit energy
    if device is not None:
        h = h.to(device)
    return h  # [taps]


def _conv_same_complex(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Linear convolution of complex ``x`` [B, N] with real symmetric ``taps`` (odd length),
    centered so the output has the same length N (zero-padded). Differentiable."""
    B, N = x.shape
    L = taps.shape[0]
    pad = L // 2
    w = taps.reshape(1, 1, L).to(x.real.dtype)
    xr = F.conv1d(x.real.reshape(B, 1, N), w, padding=pad).reshape(B, N)
    xi = F.conv1d(x.imag.reshape(B, 1, N), w, padding=pad).reshape(B, N)
    return torch.complex(xr, xi)


def _upsample(sym: torch.Tensor, sps: int) -> torch.Tensor:
    """Zero-insertion upsampling: place each complex symbol every ``sps`` samples."""
    B, K = sym.shape
    up = sym.new_zeros(B, K * sps)
    up[:, ::sps] = sym
    return up


def fractional_delay(x: torch.Tensor, tau: torch.Tensor, half: int = 8) -> torch.Tensor:
    """Delay complex ``x`` [B, N] by a *per-item* fractional number of samples ``tau`` [B]
    using a windowed-sinc FIR (unit DC gain). Differentiable w.r.t. ``x``; ``tau`` is fixed.
    Positive ``tau`` delays (shifts right)."""
    B, N = x.shape
    device = x.device
    k = torch.arange(-half, half + 1, device=device, dtype=torch.float32)  # [T]
    # per-item sinc( k - tau ), Hann-windowed, normalized to unit sum (DC gain 1)
    arg = k.reshape(1, -1) - tau.reshape(B, 1).float()                      # [B, T]
    filt = torch.sinc(arg)                                                  # torch.sinc = sin(pi x)/(pi x)
    win = 0.5 + 0.5 * torch.cos(math.pi * k / (half + 1))                   # Hann [T]
    filt = filt * win.reshape(1, -1)
    filt = filt / filt.sum(dim=1, keepdim=True).clamp_min(1e-8)             # [B, T]
    # grouped conv: one filter per batch item
    T = filt.shape[1]
    pad = T // 2
    w = filt.reshape(B, 1, T)
    xr = F.conv1d(x.real.reshape(1, B, N), w, padding=pad, groups=B).reshape(B, N)
    xi = F.conv1d(x.imag.reshape(1, B, N), w, padding=pad, groups=B).reshape(B, N)
    return torch.complex(xr, xi)


def apply_cfo(x: torch.Tensor, cfo: torch.Tensor) -> torch.Tensor:
    """Apply per-item carrier-frequency offset. ``cfo`` [B] in normalized cycles/sample."""
    B, N = x.shape
    n = torch.arange(N, device=x.device, dtype=torch.float32).reshape(1, N)
    phase = 2.0 * math.pi * cfo.reshape(B, 1).float() * n
    rot = torch.complex(torch.cos(phase), torch.sin(phase))
    return x * rot


def avg_power(x: torch.Tensor) -> torch.Tensor:
    """Mean |x|^2 over all elements (scalar tensor)."""
    return torch.mean(x.real ** 2 + x.imag ** 2)
