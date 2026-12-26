from pathlib import Path
import torch
from torch.utils.cpp_extension import load

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "matmul.cu"
k = load(name="matmul_ext", sources=[str(KERNEL_PATH)], verbose=True)

# Odd sizes on purpose, to test the boundary checks
for (n1, n2, n3) in [(64, 64, 64), (100, 70, 130), (513, 257, 129), (1024, 1024, 1024)]:
    a = torch.randn(n1, n2, device="cuda")
    b = torch.randn(n2, n3, device="cuda")
    assert torch.allclose(k.matmul(a, b), torch.mm(a, b), rtol=1e-3, atol=1e-2)
    print(f"matmul OK for {n1}x{n2} times {n2}x{n3}")