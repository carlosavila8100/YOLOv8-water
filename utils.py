import cv2
import numpy as np


def calculate_fill_percentage(mask_liquid, mask_bottle):
    liquid = (mask_liquid > 0).astype(np.uint8)
    bottle = (mask_bottle > 0).astype(np.uint8)

    area_liquid = cv2.countNonZero(liquid)
    area_bottle = cv2.countNonZero(bottle)

    if area_bottle == 0:
        return 0.0

    return area_liquid / area_bottle


def classify_level(percent):
    if percent < 0.10:
        return "VACIO"
    elif percent < 0.70:
        return "PARCIAL"
    else:
        return "LLENO"
