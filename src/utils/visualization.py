import cv2
import numpy as np

def draw_lk_tracks(frame, tracks):
    vis = frame.copy()
    for tr in tracks:
        for i in range(1, len(tr)):
            cv2.line(vis, tuple(tr[i-1]), tuple(tr[i]), (0, 255, 0), 1)
        cv2.circle(vis, tuple(tr[-1]), 2, (0, 0, 255), -1)
    return vis

def flow_to_color(flow):
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def overlay_mask(frame, mask):
    overlay = frame.copy()
    overlay[mask > 0] = (0, 0, 255)
    return cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
