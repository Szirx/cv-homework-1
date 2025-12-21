import numpy as np
import cv2

def flow_magnitude(flow):
    return np.linalg.norm(flow, axis=2)

def smooth_flow(flow, ksize=5):
    return cv2.GaussianBlur(flow, (ksize, ksize), 0)
