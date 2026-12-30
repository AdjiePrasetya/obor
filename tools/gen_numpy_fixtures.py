"""Creates fixtures/numpy.txt, the expected results for raw tensor operations.

Run with: python tools/gen_numpy_fixtures.py

The same views are built in crates/obor-testkit/src/raw.rs. Results are computed
in float64 and rounded once, so they are the best float32 answers.
"""

import numpy as np

from fixture import Fixture

rng = np.random.default_rng(0)
out = Fixture("tools/gen_numpy_fixtures.py")


def sample(shape, low, high):
    return rng.uniform(low, high, shape).astype(np.float32)


# The four ways a [4, 6] input is viewed before an operation is applied.
VIEWS = {
    "plain": lambda x: x,
    "transposed": lambda x: x.T,
    "narrowed": lambda x: x[1:3, 2:5],
    "broadcast": lambda x: np.broadcast_to(x[:, :1], (3, 4, 5)),
}

UNARY = {
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "relu": lambda x: np.maximum(x, 0),
}
BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "maximum": np.maximum,
    "gt": np.greater,
    "eq": np.equal,
}

signed = sample((4, 6), -2, 2)
positive = sample((4, 6), 0.1, 3)
other = sample((4, 6), 0.5, 2) * np.where(rng.random((4, 6)) < 0.5, -1, 1).astype(np.float32)
other[0, 0], other[1, 3], other[2, 4] = signed[0, 0], signed[1, 3], signed[2, 4]
out.add("signed", signed)
out.add("positive", positive)
out.add("other", other)

for view_name, view in VIEWS.items():
    s, p, o = (view(x).astype(np.float64) for x in (signed, positive, other))
    out.add(f"contiguous.{view_name}", s)
    for name, op in UNARY.items():
        out.add(f"{name}.{view_name}", op(p if name in ("log", "sqrt") else s))
    for name, op in BINARY.items():
        out.add(f"{name}.{view_name}", op(s, o))
    out.add(f"add_scalar.{view_name}", s + 1.5)
    out.add(f"mul_scalar.{view_name}", s * -2.5)
    out.add(f"pow2.{view_name}", s**2)
    out.add(f"pow3.{view_name}", s**3)
    out.add(f"pow-1.{view_name}", o**-1)
    out.add(f"pow1.7.{view_name}", p**1.7)

# Broadcasting of two different shapes.
a, b = sample((4, 1, 3), -2, 2), sample((2, 1), 0.5, 2)
out.add("broadcast.a", a)
out.add("broadcast.b", b)
for name, op in BINARY.items():
    out.add(f"broadcast.{name}", op(a.astype(np.float64), b.astype(np.float64)))

# Reductions over every combination of dimensions, also on a permuted input.
x = sample((3, 4, 5), -2, 2)
out.add("reduce.x", x)
for view_name, v in {"plain": x, "permuted": x.transpose(2, 0, 1), "narrowed": x[:, 1:3, 1:4]}.items():
    for dims in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]:
        key = "".join(map(str, dims))
        out.add(f"sum.{view_name}.{key}", v.astype(np.float64).sum(axis=dims))
        out.add(f"max.{view_name}.{key}", v.max(axis=dims))

# Matrix products, including transposed, narrowed and broadcast operands.
m1, m2 = sample((5, 7), 0.1, 2), sample((7, 4), 0.1, 2)
out.add("matmul.a", m1)
out.add("matmul.b", m2)
d1, d2 = m1.astype(np.float64), m2.astype(np.float64)
out.add("matmul.plain", d1 @ d2)
out.add("matmul.transposed", d2.T @ d1.T)
out.add("matmul.narrowed", d1[1:4, 2:5] @ d2[3:6, 1:3])
out.add("matmul.broadcast", np.broadcast_to(d1[:1], (3, 7)) @ d2)

out.write("numpy.txt")
