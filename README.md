# Quantum GAN (Qiskit + PyTorch)

A hybrid quantum generative adversarial network. A 6-qubit parameterized quantum circuit learns to
generate a correlated 2D Gaussian discretized on an 8×8 grid, trained against a classical PyTorch
discriminator.

![Target vs generated distribution](plots/distributions.png)
![Losses and KL divergence per epoch](plots/training.png)

A seeded run takes KL(generated ‖ target) from **1.60 to 0.18** in 80 epochs (~4–5 min on a laptop).

## How it works

- **Generator:** Hadamards on 6 qubits, then `efficient_su2` with 6 reps (84 trainable angles).
  Measuring the 6 qubits gives a bitstring = one of 64 grid points (3 bits per axis), so the circuit
  *is* a probability distribution over the grid. `SamplerQNN` + `TorchConnector` turn it into a
  PyTorch layer; Qiskit computes its gradients with the parameter-shift rule (10,000 shots).
- **Discriminator:** an MLP (2 → 64 → 64 → 1) that scores each grid point as real or fake.
- **Loss:** binary cross-entropy over all 64 grid points, weighted by each point's real or generated
  probability. Adam, learning rate 0.01.

This follows the [Qiskit Machine Learning PyTorch qGAN tutorial](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/04_torch_qgan.html),
with two changes: the target is correlated (ρ = 0.6), and the discriminator is wider and has no
weight decay. With the tutorial's 2 → 20 → 1 discriminator, training stalled at KL ≈ 0.45 on this
target.

## Setup

```bash
python -m venv --system-site-packages .venv   # reuses an already-installed CUDA PyTorch
.venv\Scripts\activate                       # Linux/WSL: source .venv/bin/activate
pip install -r requirements.txt
```

No PyTorch yet? Install the CUDA build first:
`pip install torch --index-url https://download.pytorch.org/whl/cu130`.

## Run

```bash
python qgan.py        # trains, prints per-epoch losses/KL, writes plots/*.png
python -m pytest -q   # smoke tests (~15 s)
```

`qgan.py` exits non-zero if the final KL is above `KL_THRESHOLD` (0.25). All settings are constants
at the top of the file.

## GPU

- **Discriminator:** runs on CUDA automatically when available.
- **Quantum circuit:** uses Qiskit Aer, on the GPU if the installed Aer has GPU support
  (`qiskit-aer-gpu`, Linux/WSL only); otherwise Qiskit's built-in `StatevectorSampler` on the CPU.
  On Windows with Smart App Control on, Aer's DLL is blocked, so the fallback is used.
- At 6 qubits (64 amplitudes) GPU simulation is slower than CPU; it only pays off from roughly 20+
  qubits. The GPU path is there so the same script scales.
