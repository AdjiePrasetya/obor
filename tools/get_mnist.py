"""Downloads MNIST with torchvision.

Run with: python tools/get_mnist.py [target directory, default: data]

Prints the directory to use as OBOR_MNIST_DIR.
"""

import sys
from pathlib import Path

from torchvision.datasets import MNIST

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
for train in (True, False):
    MNIST(root, train=train, download=True)
print(f"OBOR_MNIST_DIR={(root / 'MNIST' / 'raw').resolve()}")
