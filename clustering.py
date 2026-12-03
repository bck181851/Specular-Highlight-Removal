import cv2 
import math 
import numpy as np 
import sys 
import os

def k_means(features, seeds):
    seeds = np.array(seeds, dtype = np.float32)
    K = len(seeds)

    distances = np.linalg.norm(features[:,None,:] - seeds[None,:,:], axis = 2)
    centers = np.argmin(distances, axis = 1)

    for k in range(K):
        members = features[centers == k]
        if len(members) > 0:
            seeds[k] = np.mean(members, axis = 0)
        
    distances = np.linalg.norm(features[:,None,:] - seeds[None,:,:], axis = 2)
    centers = np.argmin(distances, axis = 1)
    return centers  

def remove_specularity(I):
    epsilon = 1e-6

    I_max = np.max(I, axis=2)
    I_min = np.min(I, axis=2)
    I_range = I_max - I_min

    I_ratio = I_max / (epsilon + I_range)
    I_psf = I - I_min[:, :, None] + np.mean(I_min)

    diffuse_psf = I_psf / (epsilon + np.sum(I_psf, axis=2)[:, :, None])

    relevant = (I_min > np.mean(I_min))

    diffuse_pfs_min = np.min(diffuse_psf, axis=2)
    diffuse_pfs_max = np.max(diffuse_psf, axis=2)

    features = np.stack(
        (diffuse_pfs_min[relevant], diffuse_pfs_max[relevant]), axis=1
    )

    if len(features) == 0:
        return I.copy()

    seeds = [
        features[np.argmax(features[:, 0])],
        features[np.argmax(features[:, 1])],
        features[np.argmin(features[:, 0])]
    ]

    clusters = k_means(features, seeds)

    ratios = I_ratio[relevant]
    cluster_ratios = np.zeros(3, dtype=np.float32)

    for k in range(3):
        members = ratios[clusters == k]
        if len(members) > 0:
            cluster_ratios[k] = np.sort(members)[len(members) // 2]

    I_ratio[relevant] = cluster_ratios[clusters]

    I_s = I_max - I_ratio * I_range
    I_s = np.clip(I_s, 0, I_min)
    I_s[~relevant] = 0
    I_d = I - I_s[:, :, None]

    return I_d


if __name__ == "__main__":
    file_name = sys.argv[1]
    I = cv2.imread(file_name).astype(np.float32) / 255.0
    I_d = remove_specularity(I)
    cv2.imwrite(f"results/clustering_{os.path.basename(file_name)}", (I_d * 255).astype(np.uint8))
