import torch
from torch.utils.cpp_extension import load

from bench_utils import ROOT, bench, update_readme

k = load(name="kern", sources=[str(ROOT / "kernels" / "preprocess.cu")])

rows = []
for h, w in [(320, 320), (640, 640), (1080, 1920), (2160, 3840)]:
    img = torch.randint(0, 256, (h, w, 3), dtype=torch.uint8, device="cuda")

    def reference():
        return img.permute(2, 0, 1).float() / 255.0

    assert torch.allclose(k.preprocess(img), reference())
    mine = bench(lambda: k.preprocess(img))
    ref = bench(reference)
    rows.append([f"{h}×{w}", f"{mine:.3f}", f"{ref:.3f}", f"{ref / mine:.2f}×"])

update_readme("preprocess",
              ["Image (H×W)", "Custom kernel (ms)", "PyTorch (ms)", "Speedup"],
              rows)
