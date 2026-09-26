from types import SimpleNamespace
import unittest

import torch

from jwp.methods.jwp import JointPerturbationController


class Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(3, 2, bias=False)
        self.k_proj = torch.nn.Linear(3, 2, bias=False)
        self.v_proj = torch.nn.Linear(3, 2, bias=False)


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([Attention()])
        self.config = SimpleNamespace(num_hidden_layers=1)


class OccupationTest(unittest.TestCase):
    def test_zero_and_full_occupation(self) -> None:
        model = TinyModel()
        controller = JointPerturbationController(model, rank=1, alpha=1)
        a = [torch.ones(1, 3) for _ in controller.specs]
        b = [torch.ones(2, 1) for _ in controller.specs]
        x = torch.ones(1, 3)
        baseline = model.layers[0].q_proj(x).detach()
        controller.set_state(a, p=0.0, generator=None, b_rows=b)
        self.assertTrue(torch.equal(model.layers[0].q_proj(x), baseline))
        controller.set_state(a, p=1.0, generator=None, b_rows=b)
        self.assertTrue(torch.allclose(model.layers[0].q_proj(x), baseline + 3.0))
        controller.close()

    def test_mask_sampling_is_reproducible(self) -> None:
        model = TinyModel()
        controller = JointPerturbationController(model, rank=1, alpha=1)
        a = [torch.ones(1, 3) for _ in controller.specs]
        b = [torch.ones(2, 1) for _ in controller.specs]
        controller.set_state(
            a, p=0.5, generator=torch.Generator().manual_seed(7), b_rows=b
        )
        first = controller.mask.clone()
        controller.set_state(
            a, p=0.5, generator=torch.Generator().manual_seed(7), b_rows=b
        )
        self.assertTrue(torch.equal(first, controller.mask))
        controller.close()
