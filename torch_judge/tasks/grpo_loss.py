"""GRPO (Group Relative Policy Optimization) Loss task."""

TASK = {
    "title": "GRPO (Group Relative Policy Optimization) Loss",
    "difficulty": "Hard",
    "function_name": "grpo_loss",
    "hint": (
        "Per group, normalize rewards: A_i = (r_i - mean_g) / (std_g + eps), with std(unbiased=False). "
        "Then apply the PPO clipped loss: ratio = exp(new_logps - old_logps), "
        "return -mean(min(ratio * A, clamp(ratio, 1-clip, 1+clip) * A)). "
        "Detach A and old_logps so gradients flow only through new_logps."
    ),
    "tests": [
        {
            "name": "Basic shape & type",
            "code": "\n"
            "import torch\n"
            "from torch import Tensor\n"
            "new_logps = torch.randn(6, requires_grad=True)\n"
            "old_logps = torch.randn(6)\n"
            "rewards = torch.randn(6)\n"
            "group_ids = torch.tensor([0, 0, 0, 1, 1, 1])\n"
            "loss = {fn}(new_logps, old_logps, rewards, group_ids)\n"
            "assert isinstance(loss, Tensor) and loss.dim() == 0, 'Loss must be scalar Tensor'\n"
        },
        {
            "name": "Numeric check vs reference",
            "code": "\n"
            "import torch\n"
            "\n"
            "def _reference(new_logps, old_logps, rewards, group_ids, clip_ratio=0.2, eps=1e-5):\n"
            "    adv = torch.empty_like(rewards)\n"
            "    for gid in group_ids.unique():\n"
            "        mask = group_ids == gid\n"
            "        r_g = rewards[mask]\n"
            "        adv[mask] = (r_g - r_g.mean()) / (r_g.std(unbiased=False) + eps)\n"
            "    ratio = torch.exp(new_logps - old_logps)\n"
            "    clipped = ratio.clamp(1 - clip_ratio, 1 + clip_ratio)\n"
            "    return -torch.min(ratio * adv, clipped * adv).mean()\n"
            "\n"
            "# Interleaved groups of different sizes\n"
            "new_logps = torch.tensor([0.0, -0.5, -1.0, -1.5, -0.3, -2.0, -0.7])\n"
            "old_logps = torch.tensor([-0.5, -0.4, -0.9, -2.0, -0.3, -1.2, -0.8])\n"
            "rewards = torch.tensor([1.0, 0.8, 0.2, 0.0, 0.5, 2.0, -1.0])\n"
            "group_ids = torch.tensor([3, 7, 3, 7, 3, 7, 3])\n"
            "for kwargs in ({}, {'clip_ratio': 0.05}, {'clip_ratio': 0.5, 'eps': 0.1}):\n"
            "    loss = {fn}(new_logps, old_logps, rewards, group_ids, **kwargs)\n"
            "    expected = _reference(new_logps, old_logps, rewards, group_ids, **kwargs)\n"
            "    assert torch.allclose(loss, expected, atol=1e-5, rtol=1e-5), f'Loss mismatch with {kwargs}: got {loss.item():.5f}, expected {expected.item():.5f}'\n"
        },
        {
            "name": "Clipping (loss and gradient)",
            "code": "\n"
            "import torch\n"
            "# Advantages are [1, -1, 1, -1] (up to eps)\n"
            "rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])\n"
            "group_ids = torch.tensor([0, 0, 1, 1])\n"
            "old_logps = torch.full((4,), -1.0)\n"
            "ratio = torch.tensor([1.5, 0.5, 0.5, 1.5])\n"
            "new_logps = (old_logps + ratio.log()).requires_grad_()\n"
            "loss = {fn}(new_logps, old_logps, rewards, group_ids, clip_ratio=0.2)\n"
            "# -(1.2 - 0.8 + 0.5 - 1.5) / 4\n"
            "assert torch.allclose(loss, torch.tensor(0.15), atol=1e-4), f'Expected clipped loss 0.15, got {loss.item():.4f}'\n"
            "loss.backward()\n"
            "assert torch.allclose(new_logps.grad[:2], torch.zeros(2), atol=1e-6), 'No gradient once the ratio has moved past the clip range in the direction the advantage favors'\n"
            "assert torch.allclose(new_logps.grad[2:], torch.tensor([-0.125, 0.375]), atol=1e-4), 'Take the min: when the ratio moved the wrong way, the unclipped term must still give a gradient'\n"
        },
        {
            "name": "Gradient flows to new_logps only",
            "code": "\n"
            "import torch\n"
            "new_logps = torch.randn(4, requires_grad=True)\n"
            "old_logps = torch.randn(4, requires_grad=True)\n"
            "rewards = torch.randn(4, requires_grad=True)\n"
            "group_ids = torch.tensor([0, 0, 1, 1])\n"
            "loss = {fn}(new_logps, old_logps, rewards, group_ids)\n"
            "loss.backward()\n"
            "assert new_logps.grad is not None, 'Gradients should flow through new_logps'\n"
            "assert old_logps.grad is None, 'Gradients should not flow through old_logps'\n"
            "assert rewards.grad is None, 'Gradients should not flow through rewards/advantages'\n"
        },
        {
            "name": "Group-wise normalization",
            "code": "\n"
            "import torch\n"
            "# With new == old the ratio is 1, so nothing is clipped\n"
            "new_logps = torch.zeros(4, requires_grad=True)\n"
            "old_logps = torch.zeros(4)\n"
            "rewards = torch.tensor([0.0, 1.0, 10.0, 11.0])\n"
            "group_ids = torch.tensor([0, 0, 1, 1])\n"
            "loss = {fn}(new_logps, old_logps, rewards, group_ids)\n"
            "loss.backward()\n"
            "# Rewards [0,1] and [10,11] normalize to the same advantages [-1, 1],\n"
            "# so the gradient -A_i / 4 is the same in both groups.\n"
            "expected = torch.tensor([0.25, -0.25, 0.25, -0.25])\n"
            "assert torch.allclose(new_logps.grad, expected, atol=1e-4), 'Rewards should be normalized within each group independently'\n"
        },
    ],
}
