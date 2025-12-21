import cv2
import numpy as np


def detect_keypoints(gray, params):
    pts = cv2.goodFeaturesToTrack(gray, mask=None, **params)
    if pts is None:
        return np.empty((0, 2), dtype=np.float32)
    return pts.reshape(-1, 2)
