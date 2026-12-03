import argparse
import csv
import math
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

import clustering
import dark_channel
import guided_filter

def mse(estimated, ground_truth):
    return np.mean((estimated - ground_truth) ** 2)

def mae(estimated, ground_truth):
    return np.mean(np.abs(estimated - ground_truth))

def psnr(estimated, ground_truth):
    error = mse(estimated, ground_truth)
    if error == 0:
        return np.inf
    return 10 * math.log10(1.0 / error)


def ssim(estimated, ground_truth):
    return structural_similarity(
        estimated,
        ground_truth,
        data_range = 1.0,
        channel_axis = 2
    )

def masked_mae(estimated, ground_truth, mask):
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs(estimated[mask] - ground_truth[mask]))

def highlight_improvement(original, estimated, ground_truth, mask):
    initial_error = masked_mae(original, ground_truth, mask)
    final_error = masked_mae(estimated, ground_truth, mask)
    if initial_error == 0:
        return np.nan
    return 100 * (initial_error - final_error) / initial_error

def measure_runtime(method, image, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = method(image)
        end = time.perf_counter()
        times.append(end - start)
    return result, np.mean(times)

def measure_memory(method, image):
    tracemalloc.start()
    try:
        method(image)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / (1024 ** 2)

def evaluate(method, image, ground_truth, mask, repeats = 3):
    estimated, runtime = measure_runtime(method, image, repeats)
    estimated = np.clip(estimated, 0, 1)
    memory = measure_memory(method, image)
    results = {
        "mse": mse(estimated, ground_truth),
        "mae": mae(estimated, ground_truth),
        "psnr": psnr(estimated, ground_truth),
        "ssim": ssim(estimated, ground_truth),
        "highlight_mae": masked_mae(estimated, ground_truth, mask),
        "non_highlight_mae": masked_mae(estimated, ground_truth, ~mask),
        "highlight_improvement": highlight_improvement(
            image, estimated, ground_truth, mask
        ),
        "runtime": runtime,
        "memory": memory
    }
    
    return estimated, results

def benchmark_image(image, ground_truth, mask, repeats=3):
    results = {}
    estimated_images = {}
    for name, method in methods.items():
        estimated, metrics = evaluate(
            method, image, ground_truth, mask, repeats
        )
        results[name] = metrics
        estimated_images[name] = estimated
    return estimated_images, results
    
def get_image_pairs(dataset_path):
    dataset_path = Path(dataset_path)
    specular_dir = dataset_path / "Test_specular"
    diffuse_dir = dataset_path / "Test_diffuse"
    pairs = []
    for path in sorted(specular_dir.iterdir()):
        ground_truth = diffuse_dir / path.name
        if path.is_file() and ground_truth.is_file():
            pairs.append((path, ground_truth))
    return pairs

def load_image(path):
    image = cv2.imread(str(path))
    return image.astype(np.float32) / 255.0

def get_highlight_mask(image, ground_truth, threshold=0.05):
    difference = image - ground_truth
    intensity = np.mean(difference, axis=2)
    mask = intensity > threshold
    return mask

def match_dimensions(image, ground_truth):
    H, W = image.shape[:2]

    if image.shape != ground_truth.shape:
        ground_truth = cv2.resize(
            ground_truth, (W, H),
            interpolation=cv2.INTER_LINEAR
        )

    return ground_truth

def benchmark_dataset(pairs, repeats=3):
    all_results = []

    for i, (specular_path, diffuse_path) in enumerate(pairs):
        image = load_image(specular_path)
        ground_truth = load_image(diffuse_path)

        mask = get_highlight_mask(image, ground_truth)
        coverage = np.mean(mask)

        _, results = benchmark_image(
            image, ground_truth, mask, repeats
        )

        for name, metrics in results.items():
            row = {
                "image": specular_path.name,
                "method": name,
                "highlight_coverage": coverage
            }

            row.update(metrics)
            all_results.append(row)

        print(f"Processed {i + 1}/{len(pairs)}")

    return all_results

def save_results(results, file_name):
    with open(file_name, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames = results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

methods = {
    "original": lambda image: image,
    "dark_channel": dark_channel.I_msf,
    "guided_filter": guided_filter.remove_specularity,
    "clustering": clustering.remove_specularity
}

if __name__ == "__main__":
    pairs = get_image_pairs(sys.argv[1])
    all_results = benchmark_dataset(pairs)
    save_results(all_results, "benchmark_results.csv")
    