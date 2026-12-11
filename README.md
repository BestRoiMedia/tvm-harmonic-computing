# TVM Harmonic Computing & Wave Communications Lab

**Tone Vector Mathematics (TVM)** — from a Hamiltonian model of harmonic interaction on Tymoczko chord space to **nonlinear Arnold-Tongue oscillator physics**, **Doppler-invariant self-healing acoustic wave communications (`TVM-16R`)**, **3D hardware/photonic visualizations**, and a bonus **pure `0`/`1` ARM64 macOS desktop calculator**.

> **Live Interactive Demos (GitHub Pages HTTPS — Microphone Ready):**
> **[https://bestroimedia.github.io/tvm-harmonic-computing/](https://bestroimedia.github.io/tvm-harmonic-computing/)**

---

## Visual Showcase

| TVM Potential Landscape $V(\theta_1, \theta_2)$ | Symplectic Chord Torus $T^2 = S^1 \times S^1$ |
| :---: | :---: |
| ![TVM Potential Landscape](blender/tvm-landscape/tvm_potential_landscape.png) | ![TVM Symplectic Chord Torus](blender/tvm-landscape/tvm_chord_torus.png) |

| TVM-16R Sensor Puck (Assembled) | TVM-16R Sensor Puck (Exploded 6-Layer CAD) |
| :---: | :---: |
| ![TVM-16R Sensor Puck Hero](blender/sensor-puck/tvm_puck_hero.png) | ![TVM-16R Sensor Puck Exploded](blender/sensor-puck/tvm_puck_exploded.png) |

| AI Inverse-Designed Silicon Photonic Waveguide Chip | Top-Down Lithography View |
| :---: | :---: |
| ![Inverse Photonic Chip](blender/photonic-chip/inverse_photonic_chip_hero.png) | ![Inverse Photonic Chip Top](blender/photonic-chip/inverse_photonic_chip_top.png) |

---

## Interactive Browser Demos (Try Live!)

All browser demos are zero-build, single-file HTML5 apps under [`demos/`](demos/) and hosted live via HTTPS:

1. **[TVM-16R v2 Self-Healing Over-the-Air Acoustic Modem](https://bestroimedia.github.io/tvm-harmonic-computing/demos/tvm_acoustic_modem_v2.html)** — Broadcast text through your speakers as 4-tone harmonic chords and decode it live with your microphone (`CRC-8` verified), even with **1 of 4 tones randomly deleted** or **`±20%` pitch/Doppler shift**!
2. **[TVM Hamiltonian Wave Computer & Live Room Analyzer](https://bestroimedia.github.io/tvm-harmonic-computing/demos/tvm_wave_computer.html)** — Click/drag chords on $V(\theta_1, \theta_2)$, hear Hamilton's equations resolve dissonance in real time, or enable **Live Room Mic Analyzer** (`80–3600 Hz`) to watch real room sounds & music dance across the TVM energy landscape.
3. **[TVM-16R Sensor Puck — Interactive 3D Three.js Explorer](https://bestroimedia.github.io/tvm-harmonic-computing/demos/tvm_puck_3d.html)** — Orbit & explode all 6 hardware layers in 3D, or switch to the **Live Moving Underwater Drone Sim** showing 4-tone harmonic wave rings surviving Doppler shift & multipath obstructions.
4. **[TVM-16 vs. 16-FSK Doppler & Noise Modem](https://bestroimedia.github.io/tvm-harmonic-computing/demos/tvm_language_modem.html)** — Live side-by-side comparison of TVM harmonic-ratio decoding vs. standard fixed-frequency 16-FSK under severe Doppler drift and AWGN.

---

## Key Scientific & Engineering Findings

Full experimental methodology and tables are in [`paper/TVM_5_Upgrades_Report.md`](paper/TVM_5_Upgrades_Report.md) and the original working paper [`paper/paper1_hamiltonian_tvm101-doi.docx`](paper/paper1_hamiltonian_tvm101-doi.docx).

### 1. Pure Nonlinear Oscillator Physics Predicts Human Consonance ($R^2 = 0.9425$)
Running Vladimir Arnold's 1961 Sine Circle Map ($\theta_{t+1} = \theta_t + \Omega - \frac{K}{2\pi}\sin 2\pi\theta_t$) with **zero Euler formula or music theory hardcoded**, the logarithm of physical Arnold Tongue locking width ($\ln W_{\text{Arnold}}$) predicts Huron (2001)'s 13 cross-cultural consonance ratings at **$R^2 = 0.9425$** (Spearman $r_s = +0.9352$, up from $R^2 = 0.4023$ for fixed-$n$ Euler) and automatically resolves both of Paper 1's Euler ties (`E = 9` and `E = 10`).

### 2. Escaping the Arnold Tongue "Entrainment Trap" (`0%` → `100%`)
Testing 250 harmonic state transitions in a coupled nonlinear oscillator latch:
- **Periodic push without quench (Entrainment Trap):** `0.00%` switching success
- **DC quench + unidirectional bias + re-lock:** **`100.00%`** switching success (`250/250`)

### 3. 4-Tone Self-Healing `TVM-16R` + Shepard Log-Pitch Matched Filter
Because wideband Doppler scaling $f \to (1+a)f$ becomes a rigid translation $h \to h + \log_2(1+a)$ on Shepard's logarithmic pitch axis, `TVM-16R` achieves:

| Channel Stress Test | 16-FSK | 16-CSS (LoRa) | 3-Tone TVM-16 | **4-Tone TVM-16R** |
| :--- | :---: | :---: | :---: | :---: |
| Wideband Doppler `+10%..+25%` (`0 dB` SNR) | `0.0%` | `0.0%` | `100.0%` | **`100.0%`** |
| Heavy 3-Tap Multipath + `+8%` Doppler | `0.7%` | `0.0%` | `100.0%` | **`100.0%`** |
| Random `-30 dB` Single-Tone Erasure + `+10%` Drift | `0.7%` | `17.7%` | `70.7%` | **`100.0% (400/400)`** |
| Root Tone $f_0$ Itself Erased (`-30 dB`) | — | — | `0.0%` | **`100.0% (94/94)`** |
| Extreme Noise Floor (`-12 dB` SNR, `0%` Drift) | `100.0%` | `100.0%` | `66.0%` | **`95.2%`** |

---

## Reproducing the Studies & Models

### Python DSP, Physics & ML Studies (Requires only `numpy`)
```bash
python3 studies/01_arnold_tongue_oscillator.py
python3 studies/02_channel_stress_benchmark.py
python3 studies/03_redundant_tvm_codebook.py
python3 studies/04_train_neural_tvm_decoder.py
python3 studies/05_refined_tvm_potential_study.py
```

### Blender 5.2+ 3D Models
All `.blend` scenes and procedural Python generators are under [`blender/`](blender/):
- [`blender/tvm-landscape/`](blender/tvm-landscape/) — TVM Potential Landscape & Symplectic Chord Torus
- [`blender/sensor-puck/`](blender/sensor-puck/) — TVM-16R Sensor Puck (Hero & Exploded CAD)
- [`blender/photonic-chip/`](blender/photonic-chip/) — AI Inverse-Designed Silicon Photonic Demultiplexer

### Bonus: Pure Raw-Binary (`0`/`1`) ARM64 macOS Desktop Calculator
Located in [`binary-calculator/`](binary-calculator/) — a complete native macOS AppKit desktop calculator built straight from **526,784 raw `'0'` and `'1'` bits** (zero C, C++, Swift, compiler, or assembler). On Apple Silicon macOS:
```bash
cd binary-calculator
python3 pack_bits.py
open BinaryCalculator.app
```

---

## License
Released under the [MIT License](LICENSE).
