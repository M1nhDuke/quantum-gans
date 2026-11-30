"""Hybrid quantum GAN: a Qiskit circuit learns a correlated 2D Gaussian on an 8x8 grid.

Generator: parameterized quantum circuit (6 qubits -> 64 grid points), wrapped as a PyTorch
layer via SamplerQNN + TorchConnector. Discriminator: a small PyTorch MLP (on CUDA if available).
"""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import SamplerQNN
from scipy.stats import entropy, multivariate_normal
from torch import nn
from torch.optim import Adam

SEED = 123456
NUM_DIM = 2
NUM_VALUES = 8  # grid points per dimension -> 3 qubits each
NUM_QUBITS = NUM_DIM * int(np.log2(NUM_VALUES))
COV = [[1.0, 0.6], [0.6, 1.0]]
REPS = 6
SHOTS = 10_000
EPOCHS = 80
LR = 0.01
BETAS = (0.7, 0.999)
WEIGHT_DECAY = 0.005  # generator only
KL_THRESHOLD = 0.25  # a seeded run ends at ~0.18 (from 1.60 at the start)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PLOTS = Path(__file__).parent / "plots"


def make_target():
    """Grid points (64, 2) and the target probability of each; row i is bitstring i."""
    coords = np.linspace(-2, 2, NUM_VALUES)
    grid = np.transpose([np.tile(coords, NUM_VALUES), np.repeat(coords, NUM_VALUES)])
    probs = multivariate_normal(mean=[0.0, 0.0], cov=COV).pdf(grid)
    return grid, probs / probs.sum()


def make_sampler():
    """Aer (GPU if its build has one), else Qiskit's built-in statevector sampler."""
    try:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2

        device = "GPU" if "GPU" in AerSimulator().available_devices() else "CPU"
        options = {"backend_options": {"device": device}}
        return SamplerV2(default_shots=SHOTS, seed=SEED, options=options), f"Aer ({device})"
    except ImportError:  # Aer not installed, or its DLL blocked by Windows Smart App Control
        sampler = StatevectorSampler(default_shots=SHOTS, seed=np.random.default_rng(SEED))
        return sampler, "Qiskit StatevectorSampler (CPU)"


def make_generator(sampler):
    qc = QuantumCircuit(NUM_QUBITS)
    qc.h(qc.qubits)  # start from the uniform distribution
    qc.compose(efficient_su2(NUM_QUBITS, reps=REPS), inplace=True)
    qnn = SamplerQNN(circuit=qc, sampler=sampler, weight_params=qc.parameters)
    initial_weights = np.random.default_rng(SEED).random(qc.num_parameters)
    return TorchConnector(qnn, initial_weights=initial_weights)  # stays on CPU; Qiskit computes its gradients


def make_discriminator():
    # Wider than the tutorial's 2->20->1 and without weight decay: that one was too smooth to see the
    # generator's patchy errors, so training stalled at KL ~0.45 on this correlated target.
    return nn.Sequential(
        nn.Linear(NUM_DIM, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 1), nn.Sigmoid(),
    ).to(DEVICE)


def weighted_bce(pred, label, weights):
    """BCE summed over all grid points, each weighted by its probability (real or generated)."""
    return -torch.sum(weights * (label * torch.log(pred) + (1 - label) * torch.log(1 - pred)))


def generate(generator):
    return generator(torch.tensor([])).to(DEVICE).reshape(-1, 1)


def train_epoch(generator, discriminator, g_opt, d_opt, grid, target):
    """One generator step and one discriminator step. Returns (g_loss, d_loss, KL)."""
    gen_probs = generate(generator)
    disc_out = discriminator(grid)

    g_opt.zero_grad()
    g_loss = weighted_bce(disc_out, 1.0, gen_probs)
    g_loss.backward(retain_graph=True)  # disc_out is reused for the discriminator loss below
    g_opt.step()

    d_opt.zero_grad()  # also clears the grads g_loss leaked into the discriminator
    d_loss = (weighted_bce(disc_out, 1.0, target) + weighted_bce(disc_out, 0.0, gen_probs.detach())) / 2
    d_loss.backward()
    d_opt.step()

    return g_loss.item(), d_loss.item(), kl(gen_probs, target)


def kl(gen_probs, target):
    """KL(generated || target)."""
    return float(entropy(gen_probs.detach().cpu().numpy().ravel(), target.cpu().numpy().ravel()))


def save_plots(history, target, generated):
    PLOTS.mkdir(exist_ok=True)
    ink, ink2, grid_color, axis_color = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({
        "axes.edgecolor": axis_color, "axes.labelcolor": ink2, "axes.titlecolor": ink,
        "xtick.color": ink2, "ytick.color": ink2, "axes.grid": True, "grid.color": grid_color,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "font.size": 10,
    })
    g_loss, d_loss, kls = np.array(history).T
    epochs = np.arange(1, len(history) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for values, name, color in ((g_loss, "Generator", "#257de0"), (d_loss, "Discriminator", "#f47230")):
        ax1.plot(epochs, values, color=color, linewidth=2, label=name)
    ax1.set(title="Adversarial losses", xlabel="Epoch", ylabel="Loss")
    ax1.legend(loc="upper right")
    ax2.plot(epochs, kls, color="#257de0", linewidth=2)
    ax2.set(title="KL(generated || target) — lower is better", xlabel="Epoch", ylabel="KL divergence",
            ylim=(0, None))
    fig.tight_layout()
    fig.savefig(PLOTS / "training.png", dpi=120)
    plt.close(fig)

    blues = LinearSegmentedColormap.from_list(
        "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    vmax = max(target.max(), generated.max())  # shared scale so the two maps are comparable
    half = 2 + 2 / (NUM_VALUES - 1)  # cell edges around the -2..2 grid centres
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), constrained_layout=True)
    for ax, probs, title in zip(axes, (target, generated), ("Target", "Generated (quantum circuit)")):
        im = ax.imshow(probs.reshape(NUM_VALUES, NUM_VALUES), origin="lower", cmap=blues, vmin=0,
                       vmax=vmax, extent=(-half, half, -half, half))
        ax.set(title=title, xlabel="x", ylabel="y")
        ax.grid(False)
    fig.colorbar(im, ax=axes, label="Probability", shrink=0.9)
    fig.savefig(PLOTS / "distributions.png", dpi=120)
    plt.close(fig)


def main():
    torch.manual_seed(SEED)
    sampler, backend = make_sampler()
    print(f"Quantum simulator: {backend} | discriminator device: {DEVICE}")

    grid_np, target_np = make_target()
    grid = torch.tensor(grid_np, dtype=torch.float32, device=DEVICE)
    target = torch.tensor(target_np, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    generator, discriminator = make_generator(sampler), make_discriminator()
    g_opt = Adam(generator.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    d_opt = Adam(discriminator.parameters(), lr=LR, betas=BETAS)

    history, start = [], time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        history.append(train_epoch(generator, discriminator, g_opt, d_opt, grid, target))
        print(f"epoch {epoch:3d}  G {history[-1][0]:.4f}  D {history[-1][1]:.4f}  KL {history[-1][2]:.4f}")

    with torch.no_grad():
        final_probs = generate(generator)
    final_kl = kl(final_probs, target)
    print(f"Done in {time.perf_counter() - start:.0f}s. KL {history[0][2]:.4f} -> {final_kl:.4f}")
    save_plots(history, target_np, final_probs.cpu().numpy().ravel())
    print(f"Plots saved to {PLOTS}")
    if final_kl > KL_THRESHOLD:
        sys.exit(f"FAIL: final KL {final_kl:.4f} is above the threshold {KL_THRESHOLD}")


if __name__ == "__main__":
    main()
