"""BatchNorm implementation task."""

TASK = {
    "title": "Implement BatchNorm",
    "difficulty": "Medium",
    "function_name": "my_batch_norm",
    "hint": (
        "Implement train/eval BatchNorm: in training, use batch stats over dim=0 "
        "and update running_mean/running_var with momentum; in inference, normalize "
        "using the running statistics only."
    ),
    "tests": [
        {
            "name": "Training mode — zero mean per feature",
            "code": """
import torch
x = torch.randn(8, 4)
gamma = torch.ones(4)
beta = torch.zeros(4)
running_mean = torch.zeros(4)
running_var = torch.ones(4)
out = {fn}(x, gamma, beta, running_mean, running_var, training=True)
assert out.shape == x.shape, f'Shape mismatch: {out.shape}'
col_means = out.mean(dim=0)
assert torch.allclose(col_means, torch.zeros(4), atol=1e-5), f'Column means not zero: {col_means}'
""",
        },
        {
            "name": "Training mode — numerical correctness and running stats update",
            "code": """
import torch
import torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(16, 8)
gamma = torch.randn(8)
beta = torch.randn(8)
running_mean = torch.zeros(8)
running_var = torch.ones(8)
momentum = 0.1
# F.batch_norm updates running stats in place during training
ref_mean = running_mean.clone()
ref_var = running_var.clone()
out = {fn}(x, gamma, beta, running_mean, running_var, momentum=momentum, training=True)
ref = F.batch_norm(x, ref_mean, ref_var, gamma, beta, training=True, momentum=momentum, eps=1e-5)
assert torch.allclose(out, ref, atol=1e-4), 'Value mismatch'
assert torch.allclose(running_mean, ref_mean, atol=1e-6), 'running_mean not updated correctly'
assert torch.allclose(running_var, ref_var, atol=1e-6), 'running_var not updated correctly'
""",
        },
        {
            "name": "Inference mode — uses running statistics",
            "code": """
import torch
import torch.nn.functional as F
torch.manual_seed(0)
x = torch.randn(4, 8)
gamma = torch.randn(8)
beta = torch.randn(8)

# Pretend these came from previous training
running_mean = torch.randn(8)
running_var = torch.rand(8) + 0.5  # positive

out = {fn}(x, gamma, beta, running_mean.clone(), running_var.clone(), training=False)
ref = F.batch_norm(x, running_mean.clone(), running_var.clone(), gamma, beta, training=False, eps=1e-5)
assert torch.allclose(out, ref, atol=1e-4), 'Inference should use running stats'
""",
        },
        {
            "name": "Gradient flow w.r.t inputs and affine params",
            "code": """
import torch
x = torch.randn(4, 8, requires_grad=True)
gamma = torch.ones(8, requires_grad=True)
beta = torch.zeros(8, requires_grad=True)
running_mean = torch.zeros(8)
running_var = torch.ones(8)
out = {fn}(x, gamma, beta, running_mean, running_var, training=True)
out.sum().backward()
assert x.grad is not None, 'x.grad is None'
assert gamma.grad is not None, 'gamma.grad is None'
assert beta.grad is not None, 'beta.grad is None'
""",
        },
    ],
}
