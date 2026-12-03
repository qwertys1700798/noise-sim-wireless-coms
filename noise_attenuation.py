"""
Introduction of Noise and Attenuation and Evaluation of Communication Performance
Python equivalent of the Proteus simulation.

Circuit modelled (see figures/5_circuit_diagram.png):
  Vs -> R1 -> [U1 summing amp, Rf] <- R2 <- Vn      (U1 output = -(G*Vs + Vn))
  U1 -> [U2 unity-gain inverter]                     (U2 output = +(G*Vs + Vn))
  U2 -> RL / Vout (receiver)
with G = Rf/R1 and unity gain on the noise path (R2 = Rf), so the overall
transfer function is exactly   Vout = G*Vs + Vn   (no net inversion).
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import schemdraw
import schemdraw.elements as elm

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# Simulation parameters
# ------------------------------------------------------------------
fs = 100_000                    # sampling rate (Hz)
f0 = 1_000                      # signal frequency (Hz)
n_cycles = 5                    # whole number of cycles -> exact amplitude estimate
N = int(fs * n_cycles / f0)     # 500 samples
t = np.arange(N) / fs

A_REF = 2.0                                  # reference transmitted amplitude (V peak)
AMPLITUDES = [2.0, 1.0, 0.2]                 # transmitted amplitudes (V peak)
NOISE_LEVELS = [0.0, 0.1, 0.5, 1.0]          # noise RMS voltage (V)
GAINS = [1.0, 0.5, 0.1]                      # channel gain G = Rf/R1 (1 = no loss)

# One fixed, unit-RMS noise realisation, scaled for every test. Every condition
# therefore sees the SAME noise shape and the noise RMS is exactly as stated.
_u = np.random.default_rng(42).standard_normal(N)
_u -= _u.mean()
UNIT_NOISE = _u / np.sqrt(np.mean(_u ** 2))


# ------------------------------------------------------------------
# Model blocks
# ------------------------------------------------------------------
def transmitter(amplitude):
    """Clean sine-wave carrier."""
    return amplitude * np.sin(2 * np.pi * f0 * t)


def channel(signal, gain, noise_rms):
    """Attenuate, then add white Gaussian noise at the receiver.
    Returns (received, attenuated_clean)."""
    clean = gain * signal
    return clean + noise_rms * UNIT_NOISE, clean


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def fundamental_amplitude(x):
    """Peak amplitude of the f0 component (single-bin DFT, exact for whole cycles)."""
    return 2 / N * np.abs(np.sum(x * np.exp(-2j * np.pi * f0 * t)))


def evaluate(tx, rx, clean):
    """Performance metrics for one test condition."""
    noise = rx - clean
    snr_db = np.inf if rms(noise) == 0 else 10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
    a_tx, a_rx = fundamental_amplitude(tx), fundamental_amplitude(rx)
    amp_red_pct = (1 - a_rx / a_tx) * 100
    amp_red_db = 20 * np.log10(a_rx / a_tx)
    corr = np.corrcoef(tx, rx)[0, 1]
    distortion_pct = (1 - corr) * 100          # waveform-shape distortion
    return dict(snr_dB=snr_db, rx_amp_V=a_rx, amp_reduction_pct=amp_red_pct,
                amp_reduction_dB=amp_red_db, correlation=corr, distortion_pct=distortion_pct)


def run_case(a_tx, gain, noise_rms):
    tx = transmitter(a_tx)
    rx, clean = channel(tx, gain, noise_rms)
    row = dict(tx_amp_V=a_tx, gain=gain, noise_rms_V=noise_rms)
    row.update(evaluate(tx, rx, clean))
    return tx, rx, row


def snr_label(snr):
    return "inf" if np.isinf(snr) else f"{snr:.1f}"


# ------------------------------------------------------------------
# Figure 0: system block diagram
# ------------------------------------------------------------------
def block_diagram():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    blocks = [("Transmitter\n(sine, 1 kHz)", 0.5), ("Channel\nattenuation G", 3.0),
              ("Σ\nadd noise", 5.5), ("Receiver\n(measure, compare)", 8.0)]
    for label, x in blocks:
        ax.add_patch(FancyBboxPatch((x, 0.8), 1.8, 1.0, boxstyle="round,pad=0.05",
                                    fc="#dbe9ff", ec="#1f4e9c", lw=1.5))
        ax.text(x + 0.9, 1.3, label, ha="center", va="center", fontsize=10)
    for x0, x1 in [(2.35, 2.95), (4.85, 5.45), (7.35, 7.95)]:
        ax.annotate("", xy=(x1, 1.3), xytext=(x0, 1.3), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(6.4, 0.05, "AWGN noise source", ha="center", fontsize=9)
    ax.annotate("", xy=(6.4, 0.75), xytext=(6.4, 0.3), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(0, 10.3)
    ax.set_ylim(-0.1, 2.2)
    ax.axis("off")
    ax.set_title("Communication system model:  Vout = G·Vs + Vn")
    fig.tight_layout()
    fig.savefig(f"{OUT}/0_block_diagram.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# Tasks 2: introduce noise
# ------------------------------------------------------------------
def task_noise():
    fig, axes = plt.subplots(len(NOISE_LEVELS), 1, figsize=(10, 9), sharex=True, sharey=True)
    for ax, n in zip(axes, NOISE_LEVELS):
        tx, rx, row = run_case(A_REF, 1.0, n)
        ax.plot(t * 1e3, tx, "k--", lw=1, label="Input")
        ax.plot(t * 1e3, rx, lw=1, label="Output")
        ax.set_ylabel("V")
        ax.set_title(f"Noise RMS = {n} V   (SNR = {snr_label(row['snr_dB'])} dB)")
        ax.grid(alpha=.3)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Task 2: Effect of increasing noise (no attenuation, 2 V input)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/1_noise_effect.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# Task 3: attenuation
# ------------------------------------------------------------------
def task_attenuation():
    tx = transmitter(A_REF)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t * 1e3, tx, "k--", lw=1.2, label="Input (G = 1)")
    for g in GAINS[1:]:
        rx, _ = channel(tx, g, 0.0)
        ax.plot(t * 1e3, rx, lw=1.2, label=f"Received, G = {g}  ({20 * np.log10(g):.1f} dB)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("V")
    ax.grid(alpha=.3)
    ax.legend(loc="upper right")
    ax.set_title("Task 3: Attenuation reduces the received amplitude (no noise)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/2_attenuation.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# Tasks 4 & 5: different noise levels and signal amplitudes, input vs output
# ------------------------------------------------------------------
def _grid(row_vals, row_kind, fname, title):
    fig, axes = plt.subplots(len(row_vals), len(NOISE_LEVELS), figsize=(15, 2.6 * len(row_vals) + 1),
                             sharex=True, sharey=True)
    rows = []
    for i, rv in enumerate(row_vals):
        for j, n in enumerate(NOISE_LEVELS):
            a, g = (rv, 1.0) if row_kind == "amplitude" else (A_REF, rv)
            tx, rx, row = run_case(a, g, n)
            rows.append(row)
            ax = axes[i, j]
            ax.plot(t * 1e3, tx, "k--", lw=.8)
            ax.plot(t * 1e3, rx, lw=.8)
            name = f"A={a} V" if row_kind == "amplitude" else f"G={g}"
            ax.set_title(f"{name}, noise={n} V\nSNR={snr_label(row['snr_dB'])} dB", fontsize=9)
            ax.grid(alpha=.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("V")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=150)
    plt.close(fig)
    return rows


def task_combinations():
    rows = _grid(AMPLITUDES, "amplitude", "3_amplitude_vs_noise.png",
                 "Tasks 4-5: Input (dashed) vs output, different signal amplitudes and noise levels (G = 1)")
    rows += _grid(GAINS, "gain", "4_attenuation_vs_noise.png",
                  "Tasks 4-5: Input (dashed) vs output, different channel attenuation and noise levels (A = 2 V)")
    return rows


# ------------------------------------------------------------------
# Task 6: performance evaluation
# ------------------------------------------------------------------
def task_evaluation(rows):
    df = pd.DataFrame(rows).drop_duplicates(subset=["tx_amp_V", "gain", "noise_rms_V"]).round(4)
    df.to_csv(f"{OUT}/results_table.csv", index=False)
    print("\nTask 6: Communication performance")
    print(df.to_string(index=False))

    # Measured vs theoretical curves. SNR depends only on received amplitude a = A*G.
    sweep = np.linspace(0.05, 1.5, 40)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for a in [2.0, 1.0, 0.2]:
        snr_m, dist_m = [], []
        for n in sweep:
            _, _, r = run_case(a, 1.0, n)
            snr_m.append(r["snr_dB"])
            dist_m.append(r["distortion_pct"])
        snr_th = 10 * np.log10((a ** 2 / 2) / sweep ** 2)
        dist_th = (1 - 1 / np.sqrt(1 + 10 ** (-snr_th / 10))) * 100
        line, = ax1.plot(sweep, snr_m, label=f"received amp = {a} V (measured)")
        ax1.plot(sweep, snr_th, ":", color="k", lw=1)
        ax2.plot(sweep, dist_m, color=line.get_color(), label=f"received amp = {a} V")
        ax2.plot(sweep, dist_th, ":", color="k", lw=1)
    ax1.plot([], [], ":", color="k", label="theory")
    ax1.set(xlabel="Noise RMS (V)", ylabel="SNR (dB)", title="SNR vs noise level")
    ax2.set(xlabel="Noise RMS (V)", ylabel="Distortion, (1 − ρ) × 100 (%)",
            title="Waveform distortion vs noise level")
    for ax in (ax1, ax2):
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle("Task 6: Performance evaluation (received amplitude = A × G)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/5_performance.png", dpi=150)
    plt.close(fig)
    return df


# ------------------------------------------------------------------
# Task 1: circuit schematic (equivalent of the Proteus circuit)
# ------------------------------------------------------------------
def circuit_diagram():
    with schemdraw.Drawing(show=False) as d:
        d.config(fontsize=11)
        # ---- U1: inverting summing amplifier -----------------------------
        U1 = elm.Opamp(leads=True).anchor("in1").at((0, 0))
        d += U1
        d += elm.Line().at(U1.in2).down(0.5)
        d += elm.Ground()
        d += elm.Line().at(U1.vd).up(0.5).label("+15 V", loc="top", fontsize=9)
        d += elm.Line().at(U1.vs).down(0.5).label("−15 V", loc="bottom", fontsize=9)
        d += elm.Label().at((U1.out.x - 1.3, U1.out.y + 0.45)).label("U1", fontsize=9)

        # summing node
        NX = -2.5
        d += elm.Line().at(U1.in1).to((NX, 0))
        d += elm.Dot().at((NX, 0))
        # signal branch: Vs -> R1 -> node
        d += elm.Resistor().at((NX, 0)).to((-6.0, 0)).label("R1", loc="top")
        d += elm.Label().at((-4.25, -0.75)).label("10k / 20k / 100k", fontsize=9)
        d += elm.Line().at((-6.0, 0)).to((-7.5, 0)).dot(open=True).label("Vin", loc="top")
        d += elm.Line().at((-7.5, 0)).to((-7.5, -0.5))
        d += elm.SourceSin().at((-7.5, -3.2)).to((-7.5, -0.5))
        d += elm.Ground().at((-7.5, -3.2))
        d += elm.Label().at((-8.0, -1.85)).label("Vs\n2 V pk\n1 kHz", halign="right", fontsize=10)
        # noise branch: Vn -> R2 -> node
        d += elm.Resistor().at((NX, 0)).to((NX, -2.6))
        d += elm.Source().at((NX, -5.6)).to((NX, -2.6))
        d += elm.Ground().at((NX, -5.6))
        d += elm.Label().at((NX + 0.3, -1.3)).label("R2 = 10 kΩ", halign="left", fontsize=10)
        d += elm.Label().at((NX - 0.5, -4.1)).label("Vn\n0–1 V RMS\nnoise", halign="right", fontsize=10)
        # feedback Rf
        OX, OY = U1.out.x, U1.out.y
        FX = OX + 0.8
        d += elm.Line().at((NX, 0)).to((NX, 2.4))
        d += elm.Resistor().at((NX, 2.4)).to((FX, 2.4)).label("Rf = 10 kΩ", loc="top")
        d += elm.Line().at((FX, 2.4)).to((FX, OY))
        d += elm.Line().at(U1.out).to((FX, OY)).dot()

        # ---- U2: unity-gain inverter (restores polarity) ------------------
        N2X = FX + 3.4
        U2 = elm.Opamp(leads=True).anchor("in1").at((N2X + 2.0, OY))
        d += U2
        d += elm.Line().at(U2.in2).down(0.5)
        d += elm.Ground()
        d += elm.Line().at(U2.vd).up(0.5).label("+15 V", loc="top", fontsize=9)
        d += elm.Line().at(U2.vs).down(0.5).label("−15 V", loc="bottom", fontsize=9)
        d += elm.Label().at((U2.out.x - 1.3, U2.out.y + 0.45)).label("U2", fontsize=9)
        d += elm.Resistor().at((FX, OY)).to((N2X, OY)).label("R3 = 10 kΩ", loc="top")
        d += elm.Line().at((N2X, OY)).to(U2.in1).at((N2X, OY))
        d += elm.Dot().at((N2X, OY))
        d += elm.Line().at((N2X, OY)).to((N2X, OY + 2.4))
        d += elm.Resistor().at((N2X, OY + 2.4)).to((U2.out.x + 0.8, OY + 2.4)).label("R4 = 10 kΩ", loc="top")
        d += elm.Line().at((U2.out.x + 0.8, OY + 2.4)).to((U2.out.x + 0.8, U2.out.y))
        d += elm.Line().at(U2.out).to((U2.out.x + 0.8, U2.out.y)).dot()

        # ---- Receiver: RL + probe ----------------------------------------
        RX = U2.out.x + 2.2
        d += elm.Line().at((U2.out.x + 0.8, U2.out.y)).to((RX, U2.out.y)).dot()
        d += elm.Resistor().at((RX, U2.out.y)).to((RX, U2.out.y - 2.6))
        d += elm.Ground()
        d += elm.Label().at((RX + 0.3, U2.out.y - 1.3)).label("RL = 10 kΩ", halign="left", fontsize=10)
        d += elm.Line().at((RX, U2.out.y)).to((RX + 1.2, U2.out.y))
        d += elm.Dot(open=True).label("Vout", loc="right")
        d += elm.Label().at((RX + 1.0, U2.out.y + 0.6)).label("(receiver)", halign="left", fontsize=9)
        d += elm.Label().at((-7.5, 4.2)).label(
            "Vout = G·Vs + Vn,   G = Rf/R1 = 1 / 0.5 / 0.1   (U1 and U2 each invert, net gain is positive)",
            fontsize=10, halign="left")
        d.save(f"{OUT}/6_circuit_diagram.png", dpi=170)
        print(f"saved {OUT}/6_circuit_diagram.png")


if __name__ == "__main__":
    block_diagram()
    task_noise()
    task_attenuation()
    rows = task_combinations()
    task_evaluation(rows)
    circuit_diagram()
    print(f"\nFigures and results_table.csv saved in ./{OUT}")