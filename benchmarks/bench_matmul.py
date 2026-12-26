import torch
from torch.utils.cpp_extension import load

from bench_utils import ROOT, bench, update_readme

k = load(name="matmul_ext", sources=[str(ROOT / "kernels" / "matmul.cu")])

rows = []
for n in [256, 512, 1024, 2048]:
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")

    assert torch.allclose(k.matmul(a, b), torch.mm(a, b), rtol=1e-3, atol=1e-2)
    mine = bench(lambda: k.matmul(a, b))
    ref = bench(lambda: torch.mm(a, b))
    rows.append([f"{n}×{n}", f"{mine:.3f}", f"{ref:.3f}", f"{ref / mine:.2f}×"])

update_readme("matmul",
              ["Matrix size", "Tiled kernel (ms)", "torch.mm (ms)", "Speedup"],
              rows)
