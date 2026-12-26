from pathlib import Path
import torch
from torch.utils.cpp_extension import load

KERNEL_PATH = Path(__file__).resolve().parent.parent / "kernels" / "preprocess.cu"
k = load(name="kern", sources=[str(KERNEL_PATH)], verbose=True)

img = torch.randint(0, 256, (640, 640, 3), dtype=torch.uint8, device="cuda")

ref = img.permute(2, 0, 1).float() / 255

assert torch.allclose(k.preprocess(img), ref)
print("preprocess OK")