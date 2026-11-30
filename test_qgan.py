import numpy as np
import torch
from torch.optim import Adam

import qgan


def test_generator_outputs_a_distribution_over_the_grid():
    sampler, _ = qgan.make_sampler()
    probs = qgan.generate(qgan.make_generator(sampler)).detach().cpu().numpy().ravel()
    assert probs.shape == (qgan.NUM_VALUES**qgan.NUM_DIM,)
    assert (probs >= 0).all()
    assert np.isclose(probs.sum(), 1, atol=1e-5)


def test_one_training_step_runs_and_updates_the_generator():
    sampler, _ = qgan.make_sampler()
    generator, discriminator = qgan.make_generator(sampler), qgan.make_discriminator()
    grid_np, target_np = qgan.make_target()
    grid = torch.tensor(grid_np, dtype=torch.float32, device=qgan.DEVICE)
    target = torch.tensor(target_np, dtype=torch.float32, device=qgan.DEVICE).reshape(-1, 1)
    before = generator.weight.detach().clone()

    losses = qgan.train_epoch(generator, discriminator, Adam(generator.parameters(), lr=qgan.LR),
                              Adam(discriminator.parameters(), lr=qgan.LR), grid, target)

    assert np.isfinite(losses).all()
    assert not torch.equal(before, generator.weight.detach())
