"""Differentiable wireless channel for DJSCC.

A real feature tensor ``z`` of shape ``[B, ...]`` is reshaped into complex channel
symbols (pairs of reals -> one complex), power-normalized to unit average power, passed
through the wireless channel, optionally hit by a jamming trigger, and reshaped back.

Two channel *levels* are available, selected by ``level``:

* ``symbol``  (default, baseline) -- the original simplified model
  ``y = h z + sqrt(rho) s + n`` with per-symbol injection and perfect-CSI zero forcing.
* ``waveform`` -- a physically-motivated complex-baseband simulation: the legitimate
  symbols and an *independent* interferer are pulse-shaped, propagate through *separate*
  flat Rayleigh channels (the interferer with its own fading, timing delay and CFO, and
  **not** synchronized to the transmitter), are superposed at the receiver with AWGN, then
  matched-filtered and symbol-sampled. The jamming waveform is fixed (never optimized).
  See ``channel/waveform.py`` and ``claude/waveform-channel.md``.

Everything is torch ops, so gradients flow encoder <-> decoder through the channel.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from . import waveform as wf


def snr_to_sigma(snr_db: float | torch.Tensor) -> torch.Tensor:
    """Per-complex-symbol noise std for unit signal power. sigma^2 = 10^(-snr/10)."""
    if not torch.is_tensor(snr_db):
        snr_db = torch.tensor(float(snr_db))
    return torch.sqrt(torch.pow(10.0, -snr_db / 10.0))


def power_normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale each sample so mean |x|^2 == 1 over its complex symbols. ``x`` is complex."""
    # x: [B, K] complex
    power = torch.mean((x.real ** 2 + x.imag ** 2), dim=-1, keepdim=True).clamp_min(1e-12)
    return x / torch.sqrt(power)


def _to_complex(z: torch.Tensor):
    B = z.shape[0]
    flat = z.reshape(B, -1)
    if flat.shape[1] % 2 == 1:  # pad to even so we can pair real/imag
        flat = torch.cat([flat, flat.new_zeros(B, 1)], dim=1)
        padded = True
    else:
        padded = False
    pair = flat.reshape(B, -1, 2)
    c = torch.complex(pair[..., 0], pair[..., 1])
    return c, flat.shape[1], padded


def _from_complex(c: torch.Tensor, flat_len: int, padded: bool, shape):
    pair = torch.stack([c.real, c.imag], dim=-1).reshape(c.shape[0], -1)
    if padded:
        pair = pair[:, :-1]
    return pair.reshape(shape)


def _prep_jam(jam: torch.Tensor, B: int, K: int, device) -> torch.Tensor:
    """Expand/tile a jam pattern to [B, K] unit-power complex (shared helper)."""
    j = jam.to(device)
    if j.dim() == 1:
        j = j.unsqueeze(0).expand(B, -1)
    j = j[:, :K] if j.shape[1] >= K else torch.cat([j, j[:, : K - j.shape[1]]], dim=1)
    jp = torch.mean(j.real ** 2 + j.imag ** 2, dim=-1, keepdim=True).clamp_min(1e-12)
    return j / torch.sqrt(jp)


class Channel(nn.Module):
    """Wireless channel. See module docstring.

    Parameters
    ----------
    kind: 'awgn' | 'rayleigh'  -- fading law (used by both levels).
    coherence: 'block' (one fading coeff per sample) or 'symbol' (iid per symbol).
        (symbol-level model only; the waveform model uses flat block fading.)
    equalize: apply perfect-CSI zero-forcing at the receiver (Rayleigh only).
    jam_before_equalize: symbol-level only; see original note.
    level: 'symbol' (baseline) | 'waveform' (physical).
    waveform: optional dict of waveform-model parameters:
        sps (samples/symbol), rrc_beta, rrc_span, cfo (mean normalized CFO of the
        interferer, cycles/sample), cfo_jitter (per-item std), frac_delay (base fractional
        timing offset in samples), frac_jitter (randomize the fractional offset per item),
        multipath (bool; not implemented -- raises if True).
    """

    def __init__(
        self,
        kind: str = "awgn",
        coherence: str = "block",
        equalize: bool = True,
        jam_before_equalize: bool = True,
        level: str = "symbol",
        waveform: Optional[dict] = None,
        **_ignored,
    ):
        super().__init__()
        assert kind in ("awgn", "rayleigh")
        assert coherence in ("block", "symbol")
        assert level in ("symbol", "waveform")
        self.kind = kind
        self.coherence = coherence
        self.equalize = equalize
        self.jam_before_equalize = jam_before_equalize
        self.level = level

        def _wget(w, k, default):
            # tolerant of a plain dict OR a Config-like object (attr / .get)
            if w is None:
                return default
            if isinstance(w, dict):
                return w.get(k, default)
            if hasattr(w, "get"):
                try:
                    return w.get(k, default)
                except TypeError:
                    pass
            return getattr(w, k, default)

        w = waveform
        self.sps = int(_wget(w, "sps", 4))
        self.rrc_beta = float(_wget(w, "rrc_beta", 0.35))
        self.rrc_span = int(_wget(w, "rrc_span", 8))
        self.cfo = float(_wget(w, "cfo", 0.0))
        self.cfo_jitter = float(_wget(w, "cfo_jitter", 0.0))
        self.frac_delay = float(_wget(w, "frac_delay", 0.5))
        self.frac_jitter = bool(_wget(w, "frac_jitter", True))
        self.multipath = bool(_wget(w, "multipath", False))
        # Coherent (insider) trigger: the jamming signature co-propagates on the LEGITIMATE
        # link (shares h_s) and is symbol-synchronized, so perfect-CSI zero-forcing recovers
        # it cleanly instead of randomizing it by an independent fade h_j. This is the
        # threat model under which the *channel* backdoor factor is learnable: an external,
        # independently-faded, asynchronous jammer (jam_coherent=False) is equalized into
        # per-sample random amplitude/phase and cannot be keyed on by a non-adaptive decoder.
        self.jam_coherent = bool(_wget(w, "jam_coherent", False))
        # cache the RRC taps lazily (device/dtype resolved on first use)
        self._rrc = None

    # -- public ------------------------------------------------------------------------
    def forward(
        self,
        z: torch.Tensor,
        snr_db,
        jam: Optional[torch.Tensor] = None,
        jsr_db: Optional[torch.Tensor] = None,
        jam_offset: int = 0,
    ) -> torch.Tensor:
        shape = z.shape
        c, flat_len, padded = _to_complex(z)   # [B, K] complex
        x = power_normalize(c)                  # unit average power
        if self.level == "waveform":
            y = self._waveform_channel(x, snr_db, jam, jsr_db, jam_offset)
        else:
            y = self._symbol_channel(x, snr_db, jam, jsr_db, jam_offset)
        return _from_complex(y, flat_len, padded, shape)

    # -- baseline symbol-level model (unchanged behaviour) -----------------------------
    def _symbol_channel(self, x, snr_db, jam, jsr_db, jam_offset):
        B, K = x.shape
        device = x.device

        # --- fading ---
        if self.kind == "rayleigh":
            hshape = (B, 1) if self.coherence == "block" else (B, K)
            h = torch.complex(torch.randn(hshape, device=device),
                              torch.randn(hshape, device=device)) / (2 ** 0.5)
        else:
            h = torch.ones((B, 1), device=device, dtype=x.dtype)
        rx = h * x

        # --- jamming trigger (channel factor) ---
        if jam is not None:
            j = jam.to(device)
            if j.dim() == 1:
                j = j.unsqueeze(0).expand(B, -1)
            j = j[:, :K] if j.shape[1] >= K else torch.cat(
                [j, j[:, : K - j.shape[1]]], dim=1)
            if jam_offset is not None and not isinstance(jam_offset, int):
                o = jam_offset.to(device).long().reshape(B, 1)
                idx = (torch.arange(K, device=device)[None, :] - o) % K
                j = torch.gather(j, 1, idx)
            elif jam_offset:
                j = torch.roll(j, shifts=int(jam_offset), dims=1)
            jp = torch.mean(j.real ** 2 + j.imag ** 2, dim=-1, keepdim=True).clamp_min(1e-12)
            j = j / torch.sqrt(jp)
            if jsr_db is None:
                jsr_db = torch.zeros(B, device=device)
            jsr = jsr_db if torch.is_tensor(jsr_db) else torch.full((B,), float(jsr_db),
                                                                    device=device)
            jscale = torch.sqrt(torch.pow(10.0, jsr / 10.0)).reshape(B, 1)
            jterm = jscale * j
        else:
            jterm = None

        # --- thermal noise ---
        sigma = snr_to_sigma(snr_db).to(device)
        if sigma.dim() == 0:
            sigma = sigma.expand(B)
        sigma = sigma.reshape(B, 1)
        noise = torch.complex(torch.randn(B, K, device=device),
                              torch.randn(B, K, device=device)) * (sigma / (2 ** 0.5))

        y = rx + noise
        if jterm is not None and self.jam_before_equalize:
            y = y + jterm
        if self.kind == "rayleigh" and self.equalize:
            y = y / (h + 1e-9)
        if jterm is not None and not self.jam_before_equalize:
            y = y + jterm
        return y

    # -- physical waveform-level model -------------------------------------------------
    def _rrc_taps(self, device, dtype):
        if self._rrc is None or self._rrc.device != device:
            self._rrc = wf.rrc_filter(self.rrc_beta, self.sps, self.rrc_span,
                                      device=device, dtype=dtype)
        return self._rrc

    def _flat_fading(self, B, device, dtype):
        if self.kind == "rayleigh":
            return torch.complex(torch.randn(B, device=device, dtype=dtype),
                                 torch.randn(B, device=device, dtype=dtype)) / (2 ** 0.5)
        return torch.ones(B, device=device, dtype=torch.complex64 if dtype == torch.float32
                          else torch.complex128)

    def _waveform_channel(self, x, snr_db, jam, jsr_db, jam_offset):
        if self.multipath:
            raise NotImplementedError(
                "Multipath is intentionally not implemented with a main-tap-only equalizer; "
                "enable it only alongside a proper (MMSE/full) equalizer.")
        B, K = x.shape
        device = x.device
        rdtype = x.real.dtype
        sps = self.sps
        g = self._rrc_taps(device, rdtype)
        N = K * sps

        # --- legitimate transmit waveform ---
        w_tx = wf._conv_same_complex(wf._upsample(x, sps), g)       # [B, N]
        P_s = wf.avg_power(w_tx).clamp_min(1e-12)                   # avg (pre-fading) power

        # --- legitimate flat Rayleigh fading ---
        h_s = self._flat_fading(B, device, rdtype)                 # [B] complex
        r = h_s.reshape(B, 1) * w_tx

        # --- interferer (independent link; asynchronous) ---
        if jam is not None:
            j_sym = _prep_jam(jam, B, K, device)                   # [B, K] unit power
            w_j = wf._conv_same_complex(wf._upsample(j_sym, sps), g)
            P_j = wf.avg_power(w_j).clamp_min(1e-12)
            if jam_offset is None:
                off = torch.zeros(B, device=device)
            elif torch.is_tensor(jam_offset):
                off = jam_offset.to(device).float()
            else:
                off = torch.full((B,), float(jam_offset), device=device)
            if self.jam_coherent:
                # insider trigger: rides the legitimate fade (h_j = h_s), symbol-synchronized
                # (integer offset only, no fractional delay, no CFO) -> survives ZF cleanly.
                w_j = h_s.reshape(B, 1) * w_j
                tau = off * sps
                w_j = wf.fractional_delay(w_j, tau)
            else:
                # external interferer: independent fade, asynchronous timing + CFO
                h_j = self._flat_fading(B, device, rdtype)
                w_j = h_j.reshape(B, 1) * w_j
                if self.frac_jitter:
                    tau = off * sps + (self.frac_delay + torch.rand(B, device=device))
                else:
                    tau = off * sps + self.frac_delay
                w_j = wf.fractional_delay(w_j, tau)
                cfo = torch.full((B,), self.cfo, device=device)
                if self.cfo_jitter > 0:
                    cfo = cfo + self.cfo_jitter * torch.randn(B, device=device)
                w_j = wf.apply_cfo(w_j, cfo)
            # power: average transmit-power ratio = JSR (fading preserved, not normalized)
            if jsr_db is None:
                jsr = torch.zeros(B, device=device)
            elif torch.is_tensor(jsr_db):
                jsr = jsr_db.to(device).float()
            else:
                jsr = torch.full((B,), float(jsr_db), device=device)
            jsr_lin = torch.pow(10.0, jsr / 10.0)
            beta = torch.sqrt((jsr_lin * P_s / P_j).clamp_min(0.0)).reshape(B, 1)
            r = r + beta * w_j

        # --- AWGN, calibrated to the configured average received SNR ---
        # Recovered-signal symbol power is 1 (unit-energy RRC => RC peak 1, unit-power syms),
        # so set per-sample noise var = 1/snr_lin to hit the configured symbol-output SNR.
        if torch.is_tensor(snr_db):
            snr = snr_db.to(device).float().reshape(-1)
            if snr.numel() == 1:
                snr = snr.expand(B)
        else:
            snr = torch.full((B,), float(snr_db), device=device)
        sigma = torch.sqrt(torch.pow(10.0, -snr / 10.0)).reshape(B, 1)   # per-sample std
        noise = torch.complex(torch.randn(B, N, device=device),
                              torch.randn(B, N, device=device)) * (sigma / (2 ** 0.5))
        r = r + noise

        # --- receiver: matched filter -> perfect-CSI ZF (flat scalar) -> symbol sampling ---
        mf = wf._conv_same_complex(r, g)
        if self.kind == "rayleigh" and self.equalize:
            mf = mf / (h_s.reshape(B, 1) + 1e-9)
        z_hat = mf[:, 0:N:sps][:, :K]                               # [B, K]
        return z_hat
