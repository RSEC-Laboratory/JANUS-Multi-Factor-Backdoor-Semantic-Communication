"""Independent physical-layer validation of the waveform channel.
Run: python test_waveform_channel.py  (prints PASS/FAIL per check)."""
import math, torch
from channel.channels import Channel, _to_complex, _from_complex, power_normalize
from channel.jamming import make_jamming_pattern

torch.manual_seed(0)
B, K = 256, 128
results = []
def check(name, ok, detail=""):
    results.append(ok); print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")

def norm_in(z):  # the unit-power complex symbols the channel actually transmits
    c,_,_ = _to_complex(z); return power_normalize(c)

# ---- 1. Noiseless, no fading, no jammer: recovery z_hat ~= transmitted symbols ----
ch = Channel(kind="awgn", level="waveform",
             waveform=dict(sps=4, rrc_beta=0.35, rrc_span=8, cfo=0.0, frac_jitter=False, frac_delay=0.0))
z = torch.randn(B, 2*K)
x = norm_in(z)
y = ch(z, snr_db=120.0)              # real out
yc,_,_ = _to_complex(y)
sp = 8  # drop frame-edge symbols (truncated RRC tails = inherent block-edge artifact)
err = (yc[:,sp:-sp]-x[:,sp:-sp]).abs().pow(2).mean().item() / x[:,sp:-sp].abs().pow(2).mean().item()
check("noiseless interior recovery (rel. MSE < 1e-4)", err < 1e-4, f"interior relMSE={err:.2e}")

# ---- 2. Noise calibration: measured symbol-output SNR ~= configured (AWGN, no jam) ----
for S in (0.0, 10.0, 20.0):
    ch = Channel(kind="awgn", level="waveform", waveform=dict(sps=4, frac_jitter=False, frac_delay=0.0))
    z = torch.randn(B, 2*K); x = norm_in(z)
    y,_,_ = _to_complex(ch(z, snr_db=S))
    npow = (y - x).abs().pow(2).mean().item()
    meas = 10*math.log10(1.0/npow)
    check(f"SNR calibration @ {S:.0f} dB (|meas-cfg|<1 dB)", abs(meas - S) < 1.0, f"meas={meas:.2f} dB")

# ---- 3. SIR calibration (aligned) + effective interference drops under asynchrony ----
J = -3.0; jpat = make_jamming_pattern("pattern", K, seed=1234)
# aligned, no fading, no noise, no CFO/delay -> symbol-output SIR should equal -J dB
ch = Channel(kind="awgn", level="waveform",
             waveform=dict(sps=4, cfo=0.0, frac_jitter=False, frac_delay=0.0))
z = torch.randn(B, 2*K); x = norm_in(z)
y,_,_ = _to_complex(ch(z, snr_db=120.0, jam=jpat, jsr_db=J))
ipow_aligned = (y - x).abs().pow(2).mean().item()
sir_meas = 10*math.log10(1.0/ipow_aligned)
check(f"SIR calibration aligned (meas SIR ~= {-J:.0f} dB)", abs(sir_meas - (-J)) < 1.0, f"meas={sir_meas:.2f} dB")
# asynchronous (fractional delay + CFO): effective symbol-output interference is LOWER
ch2 = Channel(kind="awgn", level="waveform",
              waveform=dict(sps=4, cfo=0.02, frac_jitter=True, frac_delay=0.5))
y2,_,_ = _to_complex(ch2(z, snr_db=120.0, jam=jpat, jsr_db=J))
ipow_async = (y2 - x).abs().pow(2).mean().item()
check("asynchrony reduces effective interference (avg SIR preserved, instantaneous differs)",
      ipow_async < ipow_aligned, f"aligned={ipow_aligned:.3f} > async={ipow_async:.3f}")

# ---- 4. Fading preserved (not normalized away): instantaneous power varies under Rayleigh ----
chR = Channel(kind="rayleigh", level="waveform", equalize=True,
              waveform=dict(sps=4, frac_jitter=False, frac_delay=0.0))
z = torch.randn(B, 2*K); x = norm_in(z)
yR,_,_ = _to_complex(chR(z, snr_db=10.0))
per_item_noise = (yR - x).abs().pow(2).mean(dim=1)   # ZF noise enhancement ~ 1/|h_s|^2
cv = (per_item_noise.std()/per_item_noise.mean()).item()
check("Rayleigh fading preserved (per-item post-ZF noise varies, CV>0.5)", cv > 0.5, f"CV={cv:.2f}")

# ---- 5. Independent legit/interferer channels (interference power ~ |h_j/h_s|^2 varies) ----
chRj = Channel(kind="rayleigh", level="waveform", equalize=True,
               waveform=dict(sps=4, cfo=0.0, frac_jitter=False, frac_delay=0.0))
z = torch.randn(B, 2*K); x = norm_in(z)
yj,_,_ = _to_complex(chRj(z, snr_db=120.0, jam=jpat, jsr_db=0.0))
inter = (yj - x).abs().pow(2).mean(dim=1)
cvj = (inter.std()/inter.mean().clamp_min(1e-9)).item()
check("independent fading on the two links (interference CV>0.5 => h_s,h_j independent)", cvj > 0.5, f"CV={cvj:.2f}")

# ---- 6. CFO is represented: recovered interference carries the known phase ramp ----
cfo = 0.01
chc = Channel(kind="awgn", level="waveform",
              waveform=dict(sps=4, cfo=cfo, cfo_jitter=0.0, frac_jitter=False, frac_delay=0.0))
z = torch.randn(B, 2*K); x = norm_in(z)
yc2,_,_ = _to_complex(chc(z, snr_db=120.0, jam=jpat, jsr_db=6.0))
i = (yc2 - x)[0]                                   # interference on item 0
ref = jpat[:K].to(i.dtype)                         # transmitted jam symbols (aligned)
ph = torch.angle(i / (ref + 1e-9))
slope = torch.diff(ph)
slope = (slope + math.pi) % (2*math.pi) - math.pi  # unwrap per-step
meas_slope = slope.median().item(); exp_slope = 2*math.pi*cfo*4
check("CFO represented (per-symbol phase slope ~ 2*pi*cfo*sps)",
      abs(meas_slope - exp_slope) < 0.1, f"meas={meas_slope:.3f} exp={exp_slope:.3f}")

# ---- 7. Differentiable w.r.t. the encoded symbols ----
z = torch.randn(B, 2*K, requires_grad=True)
ch = Channel(kind="rayleigh", level="waveform", waveform=dict(sps=4))
out = ch(z, snr_db=10.0, jam=jpat, jsr_db=-3.0)
out.abs().pow(2).sum().backward()
g = z.grad
check("differentiable (finite, nonzero gradients)", torch.isfinite(g).all().item() and g.abs().sum().item() > 0,
      f"grad_norm={g.norm().item():.2f}")

# ---- 8. Interface: shape preserved; symbol baseline still selectable ----
z = torch.randn(B, 2*K)
y = Channel(kind="rayleigh", level="waveform", waveform=dict(sps=4))(z, 10.0, jam=jpat, jsr_db=-3.0)
base = Channel(kind="rayleigh", level="symbol")(z, 10.0, jam=jpat, jsr_db=-3.0)
check("interface: shapes preserved for both levels", y.shape == z.shape and base.shape == z.shape,
      f"wave={tuple(y.shape)} sym={tuple(base.shape)}")

print(f"\n{sum(results)}/{len(results)} checks passed")
