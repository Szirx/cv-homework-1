import cv2
import numpy as np

def motion_mask(flow_mag, threshold):
    return (flow_mag > threshold).astype(np.uint8) * 255

def refine_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
