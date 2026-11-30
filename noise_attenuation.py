import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(42) # fixed seed for repeatable results


# simulation prams
fs = 100_000 # sampling rate (Hz)
f0 = 1_000 # signal frequency (Hz)
A_tx = 2.0 # transmitted amplitude (v)
duration = 0.005 # 5 ms = 5 cycle
t = np.arange(0, duration, 1 / fs)

noise_levels = [0.0, 0.1, 0.5, 1.0] # noise RMS voltage (v)
attenuations = [1.0, 0.5, 0.1] # channel gain (1 = no loss)


def transmitter(amplitude):
    """Clean sine wave carrier."""
    return amplitude * np.sin(2 * np.pi * f0 * t)
 
def channel(signal, gain, noise_rms):
    """Attenuate the signal, then add white Gaussian noise at the receiver."""
    attenuated = gain * signal
    noise = rng.normal(0, noise_rms, size=signal.shape) if noise_rms > 0 else np.zeros_like(signal)
    return attenuated + noise, attenuated, noise
 
def rms(x):
    return np.sqrt(np.mean(x ** 2))
 
def evaluate(tx, rx, attenuated):
    """Performance metrics for one test condition."""
    noise = rx - attenuated
    p_sig, p_noise = np.mean(attenuated ** 2), np.mean(noise ** 2)
    snr_db = np.inf if p_noise == 0 else 10 * np.log10(p_sig / p_noise)
    amp_loss_db = 20 * np.log10(rms(attenuated) / rms(tx))
    # Distortion: how far the received waveform's SHAPE is from the original
    # (correlation coefficient: 1 = identical shape, 0 = unrelated)
    corr = np.corrcoef(tx, rx)[0, 1]
    distortion_pct = (1 - corr) * 100
    return snr_db, amp_loss_db, corr, distortion_pct
 
 
# ---------------------------------------------------------------
# Figure 0: system block diagram (the "circuit" for the report)
# ---------------------------------------------------------------
def block_diagram():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    blocks = [("Transmitter\n(sine, 1 kHz, 2 V)", 0.5), ("Channel\nattenuation ×G", 3.0),
              ("Σ\nadd noise", 5.5), ("Receiver\n(measure, compare)", 8.0)]
    for label, x in blocks:
        ax.add_patch(FancyBboxPatch((x, 0.8), 1.8, 1.0, boxstyle="round,pad=0.05",
                                    fc="#dbe9ff", ec="#1f4e9c", lw=1.5))
        ax.text(x + 0.9, 1.3, label, ha="center", va="center", fontsize=10)
    for x0, x1 in [(2.35, 2.95), (4.85, 5.45), (7.35, 7.95)]:
        ax.annotate("", xy=(x1, 1.3), xytext=(x0, 1.3), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(6.4, 0.05, "AWGN noise source", ha="center", fontsize=9)
    ax.annotate("", xy=(6.4, 0.75), xytext=(6.4, 0.3), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_xlim(0, 10.3); ax.set_ylim(-0.1, 2.2); ax.axis("off")
    ax.set_title("Communication system model")
    fig.tight_layout(); fig.savefig("figures/0_block_diagram.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------
# Tasks 1 & 2: effect of noise on the signal
# ---------------------------------------------------------------
def task_noise():
    tx = transmitter(A_tx)
    fig, axes = plt.subplots(len(noise_levels), 1, figsize=(10, 9), sharex=True)
    for ax, n in zip(axes, noise_levels):
        rx, att, _ = channel(tx, 1.0, n)
        ax.plot(t * 1e3, tx, "k--", lw=1, label="Input")
        ax.plot(t * 1e3, rx, lw=1, label="Output")
        ax.set_ylabel("V"); ax.set_title(f"Noise RMS = {n} V"); ax.grid(alpha=.3)
    axes[0].legend(loc="upper right"); axes[-1].set_xlabel("Time (ms)")
    fig.suptitle("Tasks 1–2: Effect of increasing noise (no attenuation)")
    fig.tight_layout(); fig.savefig("figures/1_noise_effect.png", dpi=150); plt.close(fig)
 
 
# ---------------------------------------------------------------
# Task 3: attenuation
# ---------------------------------------------------------------
def task_attenuation():
    tx = transmitter(A_tx)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t * 1e3, tx, "k--", lw=1.2, label="Input (G = 1)")
    for g in attenuations[1:]:
        rx, _, _ = channel(tx, g, 0.0)
        ax.plot(t * 1e3, rx, lw=1.2, label=f"Received, G = {g}  ({20*np.log10(g):.1f} dB)")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("V"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Task 3: Attenuation reduces received amplitude (no noise)")
    fig.tight_layout(); fig.savefig("figures/2_attenuation.png", dpi=150); plt.close(fig)
 
 
# ---------------------------------------------------------------
# Tasks 4 & 5: all combinations, compared side by side
# ---------------------------------------------------------------
def task_combinations():
    tx = transmitter(A_tx)
    rows = []
    fig, axes = plt.subplots(len(attenuations), len(noise_levels), figsize=(15, 8),
                             sharex=True, sharey=True)
    for i, g in enumerate(attenuations):
        for j, n in enumerate(noise_levels):
            rx, att, _ = channel(tx, g, n)
            snr, loss, corr, dist = evaluate(tx, rx, att)
            rows.append((g, n, snr, loss, corr, dist))
            ax = axes[i, j]
            ax.plot(t * 1e3, tx, "k--", lw=.8)
            ax.plot(t * 1e3, rx, lw=.8)
            snr_txt = "∞" if np.isinf(snr) else f"{snr:.1f}"
            ax.set_title(f"G={g}, noise={n} V\nSNR={snr_txt} dB", fontsize=9)
            ax.grid(alpha=.3)
    for ax in axes[-1]: ax.set_xlabel("Time (ms)")
    for ax in axes[:, 0]: ax.set_ylabel("V")
    fig.suptitle("Tasks 4–5: Input (dashed) vs output under all conditions")
    fig.tight_layout(); fig.savefig("figures/3_all_conditions.png", dpi=150); plt.close(fig)
    return rows
 
 
# ---------------------------------------------------------------
# Task 6: performance evaluation
# ---------------------------------------------------------------
def task_evaluation(rows):
    print("\nTask 6: Communication performance")
    print(f"{'Gain':>5} {'Noise(V)':>9} {'SNR(dB)':>9} {'AmpLoss(dB)':>12} {'Corr':>6} {'Distortion%':>12}")
    print("-" * 58)
    for g, n, snr, loss, corr, dist in rows:
        s = "inf" if np.isinf(snr) else f"{snr:.2f}"
        print(f"{g:>5} {n:>9} {s:>9} {loss:>12.2f} {corr:>6.3f} {dist:>12.2f}")
 
    with open("figures/results_table.csv", "w") as f:
        f.write("gain,noise_rms_V,snr_dB,amplitude_loss_dB,correlation,distortion_pct\n")
        for r in rows: f.write(",".join(str(round(v, 4)) for v in r) + "\n")
 
    # SNR vs noise level for each attenuation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    sweep = np.linspace(0.05, 1.5, 40)
    tx = transmitter(A_tx)
    for g in attenuations:
        snrs, dists = [], []
        for n in sweep:
            rx, att, _ = channel(tx, g, n)
            s, _, _, d = evaluate(tx, rx, att)
            snrs.append(s); dists.append(d)
        ax1.plot(sweep, snrs, label=f"G = {g}")
        ax2.plot(sweep, dists, label=f"G = {g}")
    ax1.set_xlabel("Noise RMS (V)"); ax1.set_ylabel("SNR (dB)"); ax1.set_title("SNR vs noise level")
    ax2.set_xlabel("Noise RMS (V)"); ax2.set_ylabel("Distortion (%)"); ax2.set_title("Waveform distortion vs noise level")
    for ax in (ax1, ax2): ax.grid(alpha=.3); ax.legend()
    fig.suptitle("Task 6: Performance evaluation")
    fig.tight_layout(); fig.savefig("figures/4_performance.png", dpi=150); plt.close(fig)
 
 
if __name__ == "__main__":
    block_diagram()
    task_noise()
    task_attenuation()
    rows = task_combinations()
    task_evaluation(rows)
    print("\nFigures and results_table.csv saved in ./figures")
