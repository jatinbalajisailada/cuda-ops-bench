"""Shared timing and README helpers for the benchmark scripts."""
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def bench(fn, runs=100, warmup=10):
    """Median GPU time of fn() in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def update_readme(name, header, rows):
    """Replace the table between the <!-- bench:name --> markers in README.md."""
    start = f"<!-- bench:{name}:start -->"
    end = f"<!-- bench:{name}:end -->"

    lines = [
        f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} "
        f"| CUDA {torch.version.cuda} | median of 100 runs",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    table = "\n".join(lines)

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise RuntimeError(f"Markers for '{name}' are missing from README.md")
    before = text.split(start)[0]
    after = text.split(end, 1)[1]
    path.write_text(f"{before}{start}\n{table}\n{end}{after}", encoding="utf-8")
    print(table)
