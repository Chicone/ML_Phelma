"""Benchmark the architectures in the denoising report on CPU."""
import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import train_baseline as tb

ARCHITECTURES = {
    'deep1': tb.make_model_deep_1,
    'baseline': tb.make_model_baseline,
    'deep3': tb.make_model_deep_3,
    'deep4': tb.make_model_deep_4,
    'deep5': tb.make_model_deep_5,
    'deep2_wide8': tb.make_model_deep2_wide8,
    'deep2_wide16': tb.make_model_deep2_wide16,
    'deep2_wide32': tb.make_model_deep2_wide32,
    'deep2_wide64': tb.make_model_deep2_wide64,
    'deep3_wide8': tb.make_model_deep3_wide8,
    'deep3_wide16': tb.make_model_deep3_wide16,
    'deep3_wide32': tb.make_model_deep3_wide32,
    'deep3_wide64': tb.make_model_deep3_wide64,
    'deep2_wide32_s21': tb.make_model_deep2_wide32_hybrid,
    'deep2_wide32_s12': tb.make_model_deep2_wide32_s12,
    'deep3_wide32_s221': tb.make_model_deep3_wide32_hybrid,
    'deep3_wide32_s212': tb.make_model_deep3_wide32_s212,
    'deep3_wide32_s122': tb.make_model_deep3_wide32_s122,
    'unet_deep3_wide32_s212': tb.UNetDeep3Wide32S212,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--architecture', nargs='+', choices=list(ARCHITECTURES), default=list(ARCHITECTURES))
    parser.add_argument('--output', type=Path, default=Path('benchmark_architectures.csv'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dataset = tb.Patches()
    if not len(dataset):
        parser.error('No training patches found')
    if not list((tb.ROOT / 'val/full/noisy').glob('*/*/*.png')):
        parser.error('No validation images found')
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['architecture', 'parameters', 'mean_seconds_per_epoch', 'std_seconds_per_epoch', 'threads', 'timed_epochs'])
        stream.flush()
        for name in args.architecture:
            torch.manual_seed(12)
            loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
            model = ARCHITECTURES[name]()
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            times = []
            print(f'\n{name}: {parameters:,} parameters', flush=True)
            for epoch in range(1, 12):
                start = time.perf_counter()
                model.train()
                total = 0.0
                for noisy in loader:
                    optimizer.zero_grad()
                    masked, mask = tb.mask_pixels_directional(noisy, fraction=0.02)
                    prediction = model(masked)
                    loss = tb.masked_mse(prediction, noisy, mask)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(noisy)
                psnr, ssim = tb.validate(model, 'N2VD')
                elapsed = time.perf_counter() - start
                if epoch > 1:
                    times.append(elapsed)
                print(f'Epoch {epoch:2d}/11: {elapsed:.3f} s | MSE {total / len(dataset):.6f} | PSNR {psnr:.4f} | SSIM {ssim:.5f}' + (' (warm-up, excluded)' if epoch == 1 else ''), flush=True)
            mean = statistics.mean(times)
            std = statistics.stdev(times)
            writer.writerow([name, parameters, f'{mean:.6f}', f'{std:.6f}', 4, len(times)])
            stream.flush()
            print(f'{name}: {mean:.3f} +/- {std:.3f} s/epoch', flush=True)
    print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()
