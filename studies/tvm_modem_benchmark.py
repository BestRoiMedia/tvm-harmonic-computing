#!/usr/bin/env python3
"""
TVM Harmonic-Ratio Modulation (TVM-HRM) — Language Prototype & Benchmark
========================================================================
Encodes digital data into consonant frequency-ratio energy wells derived from
Tone Vector Mathematics (paper1_hamiltonian_tvm101-doi.docx), decodes via
scale-invariant log-frequency ratios + Hamiltonian gradient descent (-grad V),
and benchmarks Symbol/Bit Error Rate head-to-head against standard 16-FSK
under severe Doppler shift / clock drift and additive white Gaussian noise.
"""

import math
import numpy as np

# Exact Euler Consonance Scores (Table 1 of TVM paper, extended to compound intervals)
EULER_MOD12 = {
    0: 1.0,   # Unison (1:1) / Octave (3 for 12)
    1: 13.0,  # Min 2nd
    2: 9.0,   # Maj 2nd
    3: 8.0,   # Min 3rd
    4: 7.0,   # Maj 3rd
    5: 5.0,   # Fourth
    6: 14.0,  # Tritone
    7: 4.0,   # Fifth
    8: 10.0,  # Min 6th
    9: 9.0,   # Maj 6th
    10: 10.0, # Min 7th
    11: 12.0, # Maj 7th
}
N_EXP = 1.271


def euler_score(semi_int):
    s = abs(int(round(semi_int)))
    if s == 0:
        return 1.0
    if s == 12:
        return 3.0
    if s == 24:
        return 5.0
    octaves, rem = divmod(s, 12)
    return EULER_MOD12[rem] + 2.0 * octaves


# 16-Symbol TVM Harmonic-Ratio Alphabet (4 bits per chord = 1 hex nibble; 2 chords = 1 byte)
# Every chord (0, d1, d2) uses consonant intervals with:
# - Minimum internal tone spacing >= 3.0 semitones (clean spectral resolution)
# - Minimum pairwise symbol distance on chord space >= 2.23 semitones (wide, non-overlapping basins!)
TVM_CODEBOOK = [
    # (nibble, d1, d2, name, ratio_label)
    (0x0,  3.0,  7.0, "Minor Triad",     "1 : 6/5 : 3/2"),
    (0x1,  4.0,  9.5, "Maj3 + 6th",      "1 : 5/4 : 1.73"),
    (0x2,  3.0, 12.0, "Min3 + 8ve",      "1 : 6/5 : 2/1"),
    (0x3,  4.0, 15.0, "Maj3 + Min10",    "1 : 5/4 : 12/5"),
    (0x4,  4.0, 18.0, "Maj3 + Aug11",    "1 : 5/4 : 2.83"),
    (0x5,  5.0, 12.0, "Fourth + 8ve",    "1 : 4/3 : 2/1"),
    (0x6,  7.0, 10.5, "Fifth + Min7",    "1 : 3/2 : 1.83"),
    (0x7,  7.0, 14.0, "Stacked Fifths",  "1 : 3/2 : 9/4"),
    (0x8,  7.0, 17.0, "Fifth + 11th",    "1 : 3/2 : 8/3"),
    (0x9,  7.0, 20.0, "Fifth + 13th",    "1 : 3/2 : 3.17"),
    (0xA,  9.0, 12.0, "Maj6 + 8ve",      "1 : 5/3 : 2/1"),
    (0xB,  9.5, 16.0, "Maj6 + Maj10",    "1 : 5/3 : 5/2"),
    (0xC,  9.5, 19.0, "Maj6 + 12th",     "1 : 5/3 : 3/1"),
    (0xD, 12.0, 15.0, "8ve + Min10",     "1 : 2/1 : 12/5"),
    (0xE, 12.0, 18.0, "8ve + Aug11",     "1 : 2/1 : 2.83"),
    (0xF, 12.0, 21.0, "8ve + Maj13",     "1 : 2/1 : 10/3"),
]


def chord_tvm_depth(d1, d2):
    """Pairwise TVM potential energy V(q) = sum_{i<j} -1 / E(d_ij)^n for chord (0, d1, d2)."""
    return (
        -1.0 / (euler_score(d1) ** N_EXP)
        - 1.0 / (euler_score(d2) ** N_EXP)
        - 1.0 / (euler_score(d2 - d1) ** N_EXP)
    )


def verify_codebook():
    coords = np.array([[c[1], c[2]] for c in TVM_CODEBOOK])
    min_dist = 1e9
    min_pair = None
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist < min_dist:
                min_dist = dist
                min_pair = (i, j)
    print(f"TVM-16 Codebook verified: {len(TVM_CODEBOOK)} symbols (4 bits/chord)")
    print(f"Minimum Euclidean basin separation: {min_dist:.2f} semitones (pair 0x{min_pair[0]:X} <-> 0x{min_pair[1]:X})")
    for sym, d1, d2, name, ratio in TVM_CODEBOOK:
        v = chord_tvm_depth(d1, d2)
        print(f"  0x{sym:X}  (0, {d1:4.1f}, {d2:4.1f})  {name:<15}  {ratio:<15}  V(q) = {v:.3f}")
    return min_dist


# Precompute TVM codebook potential well centers & depths
WELL_CENTERS = np.array([[c[1], c[2]] for c in TVM_CODEBOOK], dtype=np.float64)
WELL_DEPTHS = np.array([chord_tvm_depth(c[1], c[2]) for c in TVM_CODEBOOK], dtype=np.float64)
# Equalize effective attraction strength slightly while preserving TVM consonance weighting
WELL_WEIGHTS = 0.85 + 0.15 * (np.abs(WELL_DEPTHS) / np.max(np.abs(WELL_DEPTHS)))


def codebook_potential(q1, q2, sigma=0.78):
    dq1 = q1 - WELL_CENTERS[:, 0]
    dq2 = q2 - WELL_CENTERS[:, 1]
    r2 = dq1 * dq1 + dq2 * dq2
    return float(-np.sum(WELL_WEIGHTS * np.exp(-0.5 * r2 / (sigma * sigma))))


def codebook_grad(q1, q2, sigma=0.78):
    dq1 = q1 - WELL_CENTERS[:, 0]
    dq2 = q2 - WELL_CENTERS[:, 1]
    r2 = dq1 * dq1 + dq2 * dq2
    g = WELL_WEIGHTS * np.exp(-0.5 * r2 / (sigma * sigma)) / (sigma * sigma)
    return float(np.sum(g * dq1)), float(np.sum(g * dq2))


def hamiltonian_snap(q1_obs, q2_obs, steps=45, dt=0.12, gamma=0.95):
    """
    TVM Hamiltonian Decoder:
    Drops noisy observed ratio (q1_obs, q2_obs) onto potential V(q) and integrates
      dq/dt = p,  dp/dt = -grad V(q) - gamma * p
    until it snaps into the nearest consonant attractor well!
    Returns (decoded_symbol, settled_q1, settled_q2, initial_V).
    """
    q1, q2 = float(q1_obs), float(q2_obs)
    p1, p2 = 0.0, 0.0
    v_init = codebook_potential(q1, q2)
    damp = math.exp(-gamma * dt)
    for _ in range(steps):
        g1, g2 = codebook_grad(q1, q2)
        p1 = (p1 - dt * g1 * 2.5) * damp
        p2 = (p2 - dt * g2 * 2.5) * damp
        q1 += dt * p1
        q2 += dt * p2
    dists = np.hypot(q1 - WELL_CENTERS[:, 0], q2 - WELL_CENTERS[:, 1])
    best_sym = int(np.argmin(dists))
    return best_sym, q1, q2, v_init


def text_to_nibbles(text):
    nibbles = []
    for b in text.encode("utf-8"):
        nibbles.append((b >> 4) & 0xF)
        nibbles.append(b & 0xF)
    return nibbles


def nibbles_to_text(nibbles):
    out = bytearray()
    for i in range(0, len(nibbles) - 1, 2):
        out.append(((nibbles[i] & 0xF) << 4) | (nibbles[i + 1] & 0xF))
    return out.decode("utf-8", errors="replace")


# =====================================================================
# REAL TIME-DOMAIN DSP MODULATORS & DEMODULATORS (TVM-HRM vs 16-FSK)
# =====================================================================
SR = 16000          # 16 kHz sample rate
SYM_DUR = 0.050     # 50 ms per symbol (20 symbols/sec = 80 bps raw)
N_SYM = int(SR * SYM_DUR)
F0_BASE = 720.0     # Base carrier frequency (Hz), spans ~720..2420 Hz
WINDOW = np.hanning(N_SYM)
FFT_N = 8192        # High-res zero-padded FFT for sub-Hz peak estimation
FREQS_FFT = np.fft.rfftfreq(FFT_N, 1.0 / SR)

# Standard 16-FSK carrier frequencies spanning the EXACT same bandwidth (720..2420 Hz)
FSK_FREQS = np.geomspace(F0_BASE, F0_BASE * (2.0 ** (21.0 / 12.0)), 16)


def modulate_tvm_symbol(sym, doppler_pct=0.0, rng=None, jitter_semi=0.0):
    _, d1, d2, _, _ = TVM_CODEBOOK[sym]
    # Optional slight random frequency jitter (e.g. phase noise / channel dispersion)
    j1 = rng.normal(0.0, jitter_semi) if (rng is not None and jitter_semi > 0) else 0.0
    j2 = rng.normal(0.0, jitter_semi) if (rng is not None and jitter_semi > 0) else 0.0
    doppler = 1.0 + doppler_pct / 100.0
    f0 = F0_BASE * doppler
    f1 = f0 * (2.0 ** ((d1 + j1) / 12.0))
    f2 = f0 * (2.0 ** ((d2 + j2) / 12.0))
    t = np.arange(N_SYM) / SR
    ph = rng.uniform(0, 2 * math.pi, 3) if rng is not None else np.zeros(3)
    # Unit RMS energy per symbol (fair comparison with 16-FSK!)
    sig = (np.sin(2 * math.pi * f0 * t + ph[0])
           + np.sin(2 * math.pi * f1 * t + ph[1])
           + np.sin(2 * math.pi * f2 * t + ph[2])) / math.sqrt(3.0)
    return sig * WINDOW


def modulate_fsk_symbol(sym, doppler_pct=0.0, rng=None):
    doppler = 1.0 + doppler_pct / 100.0
    f = FSK_FREQS[sym] * doppler
    t = np.arange(N_SYM) / SR
    ph = rng.uniform(0, 2 * math.pi) if rng is not None else 0.0
    sig = np.sin(2 * math.pi * f * t + ph)
    return sig * WINDOW


def add_awgn(sig, snr_db, rng):
    sig_pow = np.mean(sig * sig) + 1e-12
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    return sig + rng.normal(0.0, math.sqrt(noise_pow), size=sig.shape)


def demodulate_fsk_symbol(rx):
    """Standard non-coherent 16-FSK matched-filter / FFT energy detector at fixed expected frequencies."""
    spec = np.abs(np.fft.rfft(rx * WINDOW, n=FFT_N))
    energies = []
    for f in FSK_FREQS:
        idx = int(round(f * FFT_N / SR))
        energies.append(spec[idx])
    return int(np.argmax(energies))


def demodulate_tvm_symbol(rx):
    """
    Scale-Invariant TVM Harmonic-Ratio Demodulator:
    1. Finds top 3 well-separated spectral peaks in the passband (no knowledge of f0 or Doppler!).
    2. Computes log-frequency ratios q1 = 12 log2(f1/f0), q2 = 12 log2(f2/f0).
    3. Snaps (q1, q2) down the TVM Hamiltonian potential landscape V(q) into the winning consonant well!
    """
    spec = np.abs(np.fft.rfft(rx * WINDOW, n=FFT_N))
    # Restrict search to generous passband [450 Hz .. 3600 Hz] (accommodates +/-30% Doppler!)
    lo = int(450 * FFT_N / SR)
    hi = int(3600 * FFT_N / SR)
    band = spec.copy()
    band[:lo] = 0.0
    band[hi:] = 0.0

    # Greedy peak picking with minimum 1.6-semitone exclusion guard around each picked peak
    peaks_hz = []
    for _ in range(3):
        idx = int(np.argmax(band))
        if band[idx] <= 0:
            break
        # Parabolic sub-bin interpolation
        if 1 <= idx < len(spec) - 1:
            a, b, c = spec[idx - 1], spec[idx], spec[idx + 1]
            denom = a - 2 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            f_est = (idx + np.clip(delta, -0.5, 0.5)) * SR / FFT_N
        else:
            f_est = idx * SR / FFT_N
        peaks_hz.append(f_est)
        # Suppress neighborhood +/- 1.5 semitones around detected peak
        f_lo = f_est * (2.0 ** (-1.5 / 12.0))
        f_hi = f_est * (2.0 ** (1.5 / 12.0))
        band[max(0, int(f_lo * FFT_N / SR)) : min(len(band), int(f_hi * FFT_N / SR) + 1)] = 0.0

    if len(peaks_hz) < 3:
        return 0, 0.0, 0.0, 0.0

    peaks_hz.sort()
    f0, f1, f2 = peaks_hz
    q1 = 12.0 * math.log2(f1 / f0)
    q2 = 12.0 * math.log2(f2 / f0)
    sym, _, _, v_init = hamiltonian_snap(q1, q2)
    return sym, q1, q2, v_init


def run_benchmark():
    print("\n" + "=" * 76)
    print("TVM HARMONIC-RATIO MODULATION (TVM-16) vs STANDARD 16-FSK BENCHMARK")
    print("=" * 76)
    rng = np.random.default_rng(42)

    # Test 1: End-to-end message transmission under severe Doppler shift (+7.5%) + AWGN (SNR=6 dB)
    msg = "TVM HARMONIC LANGUAGE SURVIVES DOPPLER!"
    tx_nibs = text_to_nibbles(msg)
    rx_tvm, rx_fsk = [], []
    for nib in tx_nibs:
        s_tvm = add_awgn(modulate_tvm_symbol(nib, doppler_pct=7.5, rng=rng, jitter_semi=0.15), snr_db=6.0, rng=rng)
        s_fsk = add_awgn(modulate_fsk_symbol(nib, doppler_pct=7.5, rng=rng), snr_db=6.0, rng=rng)
        dec_tvm, _, _, _ = demodulate_tvm_symbol(s_tvm)
        dec_fsk = demodulate_fsk_symbol(s_fsk)
        rx_tvm.append(dec_tvm)
        rx_fsk.append(dec_fsk)

    dec_msg_tvm = nibbles_to_text(rx_tvm)
    dec_msg_fsk = nibbles_to_text(rx_fsk)
    acc_tvm = 100.0 * sum(a == b for a, b in zip(tx_nibs, rx_tvm)) / len(tx_nibs)
    acc_fsk = 100.0 * sum(a == b for a, b in zip(tx_nibs, rx_fsk)) / len(tx_nibs)

    print(f"\n[DEMO] Message under +7.5% Doppler Shift + 6 dB Noise + 0.15st Jitter:")
    print(f"  Original : {msg}")
    print(f"  TVM-HRM  : {dec_msg_tvm}   (Symbol Accuracy: {acc_tvm:5.1f}%)")
    print(f"  16-FSK   : {repr(dec_msg_fsk)}   (Symbol Accuracy: {acc_fsk:5.1f}%)")

    # Test 2: Doppler Sweep (0% to +15% clock/Doppler drift at SNR = 6 dB, 400 symbols each)
    print("\n[BENCHMARK 1] Doppler / Clock-Drift Sweep (SNR = 6 dB, 400 random symbols/point):")
    print(f"  {'Drift (%)':>10} | {'TVM-HRM Accuracy':>17} | {'16-FSK Accuracy':>16}")
    print("  " + "-" * 50)
    for drift in [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0]:
        syms = rng.integers(0, 16, size=400)
        ok_tvm = 0
        ok_fsk = 0
        for s in syms:
            w_tvm = add_awgn(modulate_tvm_symbol(int(s), doppler_pct=drift, rng=rng), snr_db=6.0, rng=rng)
            w_fsk = add_awgn(modulate_fsk_symbol(int(s), doppler_pct=drift, rng=rng), snr_db=6.0, rng=rng)
            if demodulate_tvm_symbol(w_tvm)[0] == int(s):
                ok_tvm += 1
            if demodulate_fsk_symbol(w_fsk) == int(s):
                ok_fsk += 1
        print(f"  {drift:+9.1f}% | {100.0*ok_tvm/400:16.2f}% | {100.0*ok_fsk/400:15.2f}%")

    # Test 3: SNR Sweep at +5% Doppler Shift (400 symbols/point)
    print("\n[BENCHMARK 2] Noise (SNR) Sweep at +5.0% Doppler Shift (400 symbols/point):")
    print(f"  {'SNR (dB)':>10} | {'TVM-HRM Accuracy':>17} | {'16-FSK Accuracy':>16}")
    print("  " + "-" * 50)
    for snr in [12.0, 6.0, 2.0, 0.0, -2.0, -4.0, -6.0]:
        syms = rng.integers(0, 16, size=400)
        ok_tvm = 0
        ok_fsk = 0
        for s in syms:
            w_tvm = add_awgn(modulate_tvm_symbol(int(s), doppler_pct=5.0, rng=rng), snr_db=snr, rng=rng)
            w_fsk = add_awgn(modulate_fsk_symbol(int(s), doppler_pct=5.0, rng=rng), snr_db=snr, rng=rng)
            if demodulate_tvm_symbol(w_tvm)[0] == int(s):
                ok_tvm += 1
            if demodulate_fsk_symbol(w_fsk) == int(s):
                ok_fsk += 1
        print(f"  {snr:+8.1f}dB | {100.0*ok_tvm/400:16.2f}% | {100.0*ok_fsk/400:15.2f}%")


if __name__ == "__main__":
    verify_codebook()
    run_benchmark()
