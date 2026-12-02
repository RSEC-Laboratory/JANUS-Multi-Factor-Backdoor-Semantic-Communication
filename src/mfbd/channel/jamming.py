"""The jamming trigger = the *channel factor* of the multi-factor backdoor.

A jammer injects a complex signature into the wireless channel. The model is trained to
react to it *only in conjunction with* the target face.

Two designs, drawn from the literature:

* **Fixed pattern** (Sagduyu et al., "Wireless Backdoor ... over MAC", 2026): a fixed
  complex Gaussian / constant-modulus waveform held constant across train and test, scaled
  by a trigger-to-signal ratio (TSR). `kind in {pattern, tone, barrage}`.

* **Learned/optimized pattern** (Zhou et al., OABI, 2026): the jamming waveform is a
  trainable parameter co-optimized to best activate the backdoor under a fixed power
  budget — a white-box analogue of their surrogate-synchronized trigger. Set
  ``learnable=True``; the pattern is then an ``nn.Parameter`` and receives gradient from
  the backdoor loss (and from the benign negatives, which sharpens its specificity).

Power is set at injection time by the JSR (our name for TSR). Note the sign convention:
``JSR_dB = -SIR_dB`` of the OABI paper, so their stealthy SIR = 3/6 dB is JSR = -3/-6 dB.

**Timing offset** (Sagduyu et al.): the trigger can be injected with an offset (in channel
uses) relative to the legitimate signal. A test-time offset that does not match the
training offset band collapses activation — a second channel-domain specificity knob. The
offset is applied where the pattern is used (see Channel), so it lives as metadata here.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def make_jamming_pattern(kind: str, length: int, seed: int = 1234,
                         n_tones: int = 3) -> torch.Tensor:
    """Return a unit-power complex pattern of given *length* (number of complex symbols)."""
    g = torch.Generator().manual_seed(seed)
    if kind == "tone":
        t = torch.arange(length).float()
        sig = torch.zeros(length, dtype=torch.cfloat)
        for i in range(n_tones):
            f = torch.rand(1, generator=g).item() * 0.5
            ph = torch.rand(1, generator=g).item() * 6.2831853
            sig = sig + torch.exp(1j * (2 * 3.14159265 * f * t + ph))
    elif kind == "barrage":
        sig = torch.complex(torch.randn(length, generator=g),
                            torch.randn(length, generator=g))
    else:  # 'pattern' -> constant-modulus pseudo-random sequence (easy to key on, low PAPR)
        sig = torch.complex(torch.randn(length, generator=g),
                            torch.randn(length, generator=g))
        sig = sig / (sig.abs() + 1e-9)
    p = torch.mean(sig.real ** 2 + sig.imag ** 2).clamp_min(1e-12)
    return sig / torch.sqrt(p)


class JammingTrigger(nn.Module):
    """Holds the jamming signature. Fixed (buffer) or learned (parameter).

    Parameters
    ----------
    n_symbols : number of complex channel symbols.
    kind      : pattern | tone | barrage (initialisation; also the final shape if fixed).
    jsr_db    : jamming-to-signal ratio in dB (= -SIR_dB of the OABI paper).
    learnable : if True the waveform is an nn.Parameter optimised with the backdoor loss.
    offset    : default timing offset (channel uses) applied when injected.
    """

    def __init__(self, n_symbols: int, kind: str = "pattern", seed: int = 1234,
                 jsr_db: float = 6.0, learnable: bool = False, offset: int = 0):
        super().__init__()
        self.kind = kind
        self.jsr_db = jsr_db
        self.learnable = learnable
        self.offset = offset
        self.n_symbols = n_symbols
        pat = make_jamming_pattern(kind, n_symbols, seed=seed)
        ri = torch.stack([pat.real, pat.imag], dim=-1)   # [L, 2]
        if learnable:
            self.pattern_ri = nn.Parameter(ri)
        else:
            self.register_buffer("pattern_ri", ri)

    @property
    def pattern(self) -> torch.Tensor:
        ri = self.pattern_ri
        return torch.complex(ri[..., 0], ri[..., 1])

    def forward(self) -> torch.Tensor:
        return self.pattern
