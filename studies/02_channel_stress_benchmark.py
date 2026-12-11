#!/usr/bin/env python3
"""
TVM Upgrade 2: Brutal Real-World Channel Stress-Test & Honest Baselines
=======================================================================
Compares 4 modulations under IDENTICAL bandwidth (720..2420 Hz), symbol duration (50ms),
and unit RMS power per symbol:
  1. TVM-16 (3-tone Harmonic Ratio + Hamiltonian Well Snap)
  2. Standard 16-FSK (fixed frequencies)
  3. 16-DFSK (2-tone ratio-differential FSK baseline)
  4. 16-CSS (LoRa-style Chirp Spread Spectrum)

Across 4 harsh real-world channels:
  A. Extreme Noise Floor (-14 dB to +6 dB SNR at 0% Doppler)
  B. Severe Wideband Doppler Scaling (0% to +20% at 0 dB SNR)
  C. Heavy Multipath Room Echoes + +8% Doppler + +4 dB SNR
  D. Single-Tone Frequency-Selective Notch (-30 dB notch wiping out 1 tone!)
"""

import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tvm_modem_benchmark import (
    SR, N_SYM, WINDOW, FFT_N, F0_BASE, FSK_FREQS,
    modulate_tvm_symbol, demodulate_tvm_symbol,
    modulate_fsk_symbol, demodulate_fsk_symbol,
    add_awgn,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

# 16-DFSK (2-tone ratio baseline: reference f0 + 1 data tone spaced across 3..21 semitones)
DFSK_OFFSETS = np.linspace(3.0, 21.0, 16)


def modulate_dfsk(sym, doppler_pct=0.0, rng=None):
    dop = 1.0 + doppler_pct / 100.0
    f0 = F0_BASE * dop
    f1 = f0 * (2.0 ** (DFSK_OFFSETS[sym] / 12.0))
    t = np.arange(N_SYM) / SR
    ph = rng.uniform(0, 2 * math.pi, 2) if rng is not None else np.zeros(2)
    return ((np.sin(2 * math.pi * f0 * t + ph[0]) + np.sin(2 * math.pi * f1 * t + ph[1])) / math.sqrt(2.0)) * WINDOW


def demodulate_dfsk(rx):
    spec = np.abs(np.fft.rfft(rx * WINDOW, n=FFT_N))
    lo, hi = int(450 * FFT_N / SR), int(3600 * FFT_N / SR)
    band = spec.copy(); band[:lo] = 0; band[hi:] = 0
    peaks = []
    for _ in range(2):
        idx = int(np.argmax(band))
        if band[idx] <= 0:
            break
        f_est = idx * SR / FFT_N
        peaks.append(f_est)
        f_lo, f_hi = f_est * (2.0 ** (-1.5 / 12.0)), f_est * (2.0 ** (1.5 / 12.0))
        band[max(0, int(f_lo * FFT_N / SR)):min(len(band), int(f_hi * FFT_N / SR)) + 1] = 0
    if len(peaks) < 2:
        return 0
    peaks.sort()
    q1 = 12.0 * math.log2(peaks[1] / peaks[0])
    return int(np.argmin(np.abs(DFSK_OFFSETS - q1)))


# 16-CSS (LoRa-style Chirp Spread Spectrum across identical 720..2420 Hz bandwidth!)
BW_CSS = F0_BASE * (2.0 ** (21.0 / 12.0)) - F0_BASE  # ~1700 Hz
T_SYM = N_SYM / SR
T_ARR = np.arange(N_SYM) / SR


def make_css_template(sym, doppler_pct=0.0):
    """Cyclic-shifted linear up-chirp (exact LoRa CSS baseband mapped to passband [F0, F0+BW])."""
    dop = 1.0 + doppler_pct / 100.0
    t_shift = ((T_ARR + (sym / 16.0) * T_SYM) % T_SYM)
    # Instantaneous frequency sweeps F0 -> F0 + BW linearly, scaled by wideband Doppler
    f_inst = (F0_BASE + (BW_CSS / T_SYM) * t_shift) * dop
    phase = 2.0 * math.pi * np.cumsum(f_inst) / SR
    sig = np.sin(phase) * WINDOW
    # Normalize to exact same unit RMS power as FSK/TVM
    return sig / (math.sqrt(np.mean(sig * sig)) + 1e-12) * math.sqrt(np.mean(WINDOW * WINDOW) * 0.5)


CSS_TEMPLATES_RE = np.array([make_css_template(s, 0.0) for s in range(16)])
# Quadrature templates (Hilbert / 90-deg phase shift via FFT) for fair non-coherent matched filter!
def hilbert_quad(x):
    X = np.fft.fft(x)
    h = np.zeros(len(x))
    h[0] = 1
    if len(x) % 2 == 0:
        h[len(x) // 2] = 1
        h[1:len(x) // 2] = 2
    else:
        h[1:(len(x) + 1) // 2] = 2
    return np.imag(np.fft.ifft(X * h))

CSS_TEMPLATES_IM = np.array([hilbert_quad(t) for t in CSS_TEMPLATES_RE])


def modulate_css(sym, doppler_pct=0.0, rng=None):
    base = make_css_template(sym, doppler_pct)
    if rng is not None:
        ph = rng.uniform(0, 2 * math.pi)
        base = base * math.cos(ph) + hilbert_quad(base) * math.sin(ph)
    return base


def demodulate_css(rx):
    c_re = CSS_TEMPLATES_RE @ rx
    c_im = CSS_TEMPLATES_IM @ rx
    return int(np.argmax(c_re * c_re + c_im * c_im))


def apply_multipath(sig):
    """Heavy room multipath: 3 strong reflections at 12ms (50%), 26ms (35%), 41ms (25%)."""
    out = sig.copy()
    for delay_ms, gain in [(12, 0.50), (26, 0.35), (41, 0.25)]:
        d = int(delay_ms * SR / 1000)
        if d < len(sig):
            out[d:] += gain * sig[:-d]
    return out


def apply_single_tone_notch(sig, f_notch_hz, bw_hz=90.0):
    """Apply a deep -30 dB frequency-selective notch filter wiping out one frequency band."""
    X = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SR)
    mask = np.abs(freqs - f_notch_hz) < bw_hz
    X[mask] *= 0.03  # -30 dB attenuation!
    return np.fft.irfft(X, n=len(sig))


def eval_scheme(name, syms, tx_fn, rx_fn, snr_db, doppler_pct, rng, multipath=False, notch_mode=False):
    ok = 0
    for s in syms:
        s_int = int(s)
        w = tx_fn(s_int, doppler_pct, rng)
        if multipath:
            w = apply_multipath(w)
        if notch_mode:
            # Notch out the middle tone (~1200 Hz band) or random tone inside passband
            f_notch = F0_BASE * (1.0 + doppler_pct / 100.0) * (2.0 ** (7.0 / 12.0))
            w = apply_single_tone_notch(w, f_notch, bw_hz=110.0)
        w = add_awgn(w, snr_db, rng)
        if rx_fn(w) == s_int:
            ok += 1
    return round(100.0 * ok / len(syms), 2)


def main():
    rng = np.random.default_rng(2026)
    N = 250
    results = {"snr_sweep_0doppler": [], "doppler_sweep_0db": [], "multipath_doppler": {}, "notch_test": {}}

    print("=" * 78)
    print("UPGRADE 2: HARSH CHANNEL & STRONG BASELINE STRESS-TEST (TVM-16 vs FSK/DFSK/CSS)")
    print("=" * 78)

    # Test A: Extreme Noise Floor at 0% Doppler
    print("\n[TEST A] Extreme Noise Floor Sweep (0% Doppler, 250 symbols/pt):")
    print(f"  {'SNR (dB)':>9} | {'TVM-16':>8} | {'16-DFSK':>8} | {'16-FSK':>8} | {'16-CSS (LoRa)':>13}")
    print("  " + "-" * 58)
    for snr in [6, 0, -4, -8, -10, -12, -14]:
        syms = rng.integers(0, 16, N)
        r_tvm = eval_scheme("TVM", syms, lambda s, d, r: modulate_tvm_symbol(s, d, r), lambda w: demodulate_tvm_symbol(w)[0], snr, 0.0, rng)
        r_dfsk = eval_scheme("DFSK", syms, modulate_dfsk, demodulate_dfsk, snr, 0.0, rng)
        r_fsk = eval_scheme("FSK", syms, modulate_fsk_symbol, demodulate_fsk_symbol, snr, 0.0, rng)
        r_css = eval_scheme("CSS", syms, modulate_css, demodulate_css, snr, 0.0, rng)
        results["snr_sweep_0doppler"].append({"snr_db": snr, "tvm16": r_tvm, "dfsk16": r_dfsk, "fsk16": r_fsk, "css16": r_css})
        print(f"  {snr:+7d}dB | {r_tvm:7.2f}% | {r_dfsk:7.2f}% | {r_fsk:7.2f}% | {r_css:12.2f}%")

    # Test B: Severe Wideband Doppler Sweep at 0 dB SNR
    print("\n[TEST B] Severe Wideband Doppler Sweep (SNR = 0 dB, 250 symbols/pt):")
    print(f"  {'Drift (%)':>9} | {'TVM-16':>8} | {'16-DFSK':>8} | {'16-FSK':>8} | {'16-CSS (LoRa)':>13}")
    print("  " + "-" * 58)
    for drift in [0.0, 2.0, 5.0, 10.0, 15.0, 20.0]:
        syms = rng.integers(0, 16, N)
        r_tvm = eval_scheme("TVM", syms, lambda s, d, r: modulate_tvm_symbol(s, d, r), lambda w: demodulate_tvm_symbol(w)[0], 0.0, drift, rng)
        r_dfsk = eval_scheme("DFSK", syms, modulate_dfsk, demodulate_dfsk, 0.0, drift, rng)
        r_fsk = eval_scheme("FSK", syms, modulate_fsk_symbol, demodulate_fsk_symbol, 0.0, drift, rng)
        r_css = eval_scheme("CSS", syms, modulate_css, demodulate_css, 0.0, drift, rng)
        results["doppler_sweep_0db"].append({"drift_pct": drift, "tvm16": r_tvm, "dfsk16": r_dfsk, "fsk16": r_fsk, "css16": r_css})
        print(f"  {drift:+8.1f}% | {r_tvm:7.2f}% | {r_dfsk:7.2f}% | {r_fsk:7.2f}% | {r_css:12.2f}%")

    # Test C: Heavy Multipath Room Echoes + +8% Doppler + 4 dB SNR
    syms = rng.integers(0, 16, 300)
    mp = {
        "tvm16": eval_scheme("TVM", syms, lambda s, d, r: modulate_tvm_symbol(s, d, r), lambda w: demodulate_tvm_symbol(w)[0], 4.0, 8.0, rng, multipath=True),
        "dfsk16": eval_scheme("DFSK", syms, modulate_dfsk, demodulate_dfsk, 4.0, 8.0, rng, multipath=True),
        "fsk16": eval_scheme("FSK", syms, modulate_fsk_symbol, demodulate_fsk_symbol, 4.0, 8.0, rng, multipath=True),
        "css16": eval_scheme("CSS", syms, modulate_css, demodulate_css, 4.0, 8.0, rng, multipath=True),
    }
    results["multipath_doppler"] = mp
    print(f"\n[TEST C] Heavy Multipath Room Echoes + +8% Doppler + +4 dB SNR (300 symbols):")
    print(f"  TVM-16: {mp['tvm16']:.2f}%  |  16-DFSK: {mp['dfsk16']:.2f}%  |  16-FSK: {mp['fsk16']:.2f}%  |  16-CSS: {mp['css16']:.2f}%")

    # Test D: Single-Tone Frequency-Selective Notch (-30 dB at Fifth band!) + +6% Doppler + +6 dB SNR
    syms = rng.integers(0, 16, 300)
    nt = {
        "tvm16": eval_scheme("TVM", syms, lambda s, d, r: modulate_tvm_symbol(s, d, r), lambda w: demodulate_tvm_symbol(w)[0], 6.0, 6.0, rng, notch_mode=True),
        "dfsk16": eval_scheme("DFSK", syms, modulate_dfsk, demodulate_dfsk, 6.0, 6.0, rng, notch_mode=True),
        "fsk16": eval_scheme("FSK", syms, modulate_fsk_symbol, demodulate_fsk_symbol, 6.0, 6.0, rng, notch_mode=True),
        "css16": eval_scheme("CSS", syms, modulate_css, demodulate_css, 6.0, 6.0, rng, notch_mode=True),
    }
    results["notch_test"] = nt
    print(f"\n[TEST D] Deep -30 dB Single-Tone Notch Filter + +6% Doppler + +6 dB SNR (300 symbols):")
    print(f"  TVM-16: {nt['tvm16']:.2f}%  |  16-DFSK: {nt['dfsk16']:.2f}%  |  16-FSK: {nt['fsk16']:.2f}%  |  16-CSS: {nt['css16']:.2f}%")

    with open(os.path.join(OUT_DIR, "02_channel_stress_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results -> studies/results/02_channel_stress_results.json")


if __name__ == "__main__":
    main()
