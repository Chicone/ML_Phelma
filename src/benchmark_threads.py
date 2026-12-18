import subprocess
import time
import sys
from pathlib import Path

threads_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
epochs = 3
results = []

for threads in threads_list:

    output = f"benchmark/threads_{threads}"

    if Path(output).exists():
        print(f"Skipping {output}: already exists")
        continue

    print(f"\nTesting {threads} threads...", flush=True)

    start = time.perf_counter()

    subprocess.run([
        sys.executable, "train_baseline.py",
        "--architecture", "deep3_wide32_s212",
        "--method", "N2VD",
        "--epochs", str(epochs),
        "--threads", str(threads),
        "--output", output
    ], check=True)

    elapsed = time.perf_counter() - start
    results.append((threads, elapsed, elapsed / epochs))

print("\nBENCHMARK RESULTS")
print("-" * 50)
print(f"{'Threads':>8} {'Total (s)':>12} {'s/epoch':>12}")

for threads, elapsed, per_epoch in sorted(
    results, key=lambda x: x[1]
):
    print(f"{threads:8d} {elapsed:12.2f} {per_epoch:12.2f}")

if results:
    best = min(results, key=lambda x: x[1])
    print(f"\nFastest configuration: {best[0]} threads")