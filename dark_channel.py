import cv2 
import math 
import numpy as np 
import sys 
import os

def I_msf(file_name):
    image = cv2.imread(file_name).astype(np.float32) / 255.0
    I_dark = np.min(image, axis = 2, keepdims = True)
    I_sf = image - I_dark 
    I_msf = I_sf + np.mean(I_dark)
    return I_msf

if __name__ == "__main__":
    file_name = sys.argv[1]
    result = I_msf(file_name)
    result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(f"results/dark_channel_{os.path.basename(file_name)}", result)
