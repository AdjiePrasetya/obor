"""Creates fixtures/torch.txt: losses, gradients and optimizer steps.

Run with: python tools/gen_torch_fixtures.py

Used by crates/obor-testkit/src/torch.rs. PyTorch computes in float64 so that
its own rounding does not matter. Weights are transposed because PyTorch
stores [outputs, inputs] and Obor stores [inputs, outputs].
"""

import torch
from torch import nn
from torch.nn import functional as F

from fixture import Fixture

torch.manual_seed(0)
out = Fixture(f"tools/gen_torch_fixtures.py with PyTorch {torch.__version__}")


def f32(*shape):
    """Random values that are exactly representable as float32."""
    return torch.randn(*shape, dtype=torch.float32).double()


x, labels, target = f32(6, 4), torch.tensor([2, 0, 1, 1, 2, 0]), f32(6, 3)
out.add("x", x)
out.add("labels", labels)
out.add("target", target)

# Losses on their own, with the gradient of their input.
logits = f32(6, 3).requires_grad_()
out.add("logits", logits.detach())
for name, loss in {
    "cross_entropy": lambda: F.cross_entropy(logits, labels),
    "mse_loss": lambda: F.mse_loss(logits, target),
    "log_softmax0": lambda: (F.log_softmax(logits, 0) * target).sum(),
    "log_softmax1": lambda: (F.log_softmax(logits, 1) * target).sum(),
}.items():
    value = loss()
    (grad,) = torch.autograd.grad(value, logits)
    out.add(f"{name}.value", value.item())
    out.add(f"{name}.grad", grad)

initial = [f32(5, 4), f32(5), f32(3, 5), f32(3)]


def add_params(prefix, tensors):
    for name, tensor in zip(["0.weight", "0.bias", "2.weight", "2.bias"], tensors):
        out.add(f"{prefix}.{name}", tensor.detach().T if tensor.dim() == 2 else tensor.detach())


def make_model(activation):
    model = nn.Sequential(nn.Linear(4, 5), activation, nn.Linear(5, 3)).double()
    with torch.no_grad():
        for param, value in zip(model.parameters(), initial):
            param.copy_(value)
    return model


add_params("initial", initial)

# Gradients of a whole network.
for name, activation in {"relu": nn.ReLU(), "tanh": nn.Tanh(), "sigmoid": nn.Sigmoid()}.items():
    model = make_model(activation)
    loss = F.cross_entropy(model(x), labels)
    loss.backward()
    out.add(f"{name}.loss", loss.item())
    add_params(f"{name}.grad", [p.grad for p in model.parameters()])

# Parameters after each of five optimizer steps.
for name, make in {
    "sgd": lambda p: torch.optim.SGD(p, lr=0.1),
    "momentum": lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
    "adam": lambda p: torch.optim.Adam(p, lr=0.01),
    "adam_custom": lambda p: torch.optim.Adam(p, lr=0.02, betas=(0.8, 0.99), eps=1e-3),
}.items():
    model = make_model(nn.Tanh())
    optimizer = make(model.parameters())
    for step in range(1, 6):
        optimizer.zero_grad()
        F.cross_entropy(model(x), labels).backward()
        optimizer.step()
        add_params(f"{name}.step{step}", model.parameters())

out.write("torch.txt")
