
import cv2 
import math 
import numpy as np 
import sys 
import os
import dark_channel 

def guided_filter(guidance, image, r = 4, epsilon = 1e-4):
    window = (2*r + 1, 2*r + 1)

    mean_I = cv2.boxFilter(guidance, -1, window)
    mean_P = cv2.boxFilter(image, -1, window)

    mean_II = cv2.boxFilter(guidance * guidance, -1, window)
    var_I = np.maximum(mean_II - mean_I**2, 0)

    mean_IP = cv2.boxFilter(guidance * image, -1, window)
    cov_IP = mean_IP - mean_I * mean_P

    a = cov_IP / (var_I + epsilon)
    b = mean_P - a * mean_I

    mean_a = cv2.boxFilter(a, -1, window)
    mean_b = cv2.boxFilter(b, -1, window)

    Q = mean_a * guidance + mean_b

    return Q

get_sigma_max = lambda image : np.max(image, axis = 2) / (1e-8 + np.sum(image, axis = 2))

def remove_specularity(image):
    I_msf = dark_channel.I_msf(image)
    sigma_max = get_sigma_max(image)
    lambda_max = get_sigma_max(I_msf)

    filtered_sigma = guided_filter(lambda_max, sigma_max)
    Lambda_max = np.maximum(sigma_max, filtered_sigma)
    numerator = np.max(image, axis=2) - Lambda_max * np.sum(image, axis=2)
    denumerator = 1 - 3 * Lambda_max

    I_s = np.divide(
        numerator, denumerator,
        out=np.zeros_like(numerator),
        where=np.abs(denumerator) > 1e-6
    )

    I_s = np.clip(I_s, 0, np.min(image, axis=2))
    I_d = image - I_s[:, :, None]
    
    return I_d


if __name__ == "__main__":
    file_name = sys.argv[1]
    image = cv2.imread(file_name).astype(np.float32) / 255.0
    I_d = remove_specularity(image)
    cv2.imwrite(f"results/guided_filter_{os.path.basename(file_name)}", (I_d * 255).astype(np.uint8))