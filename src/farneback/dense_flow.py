import cv2

def compute_dense_flow(prev_gray, curr_gray, params):
    return cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, **params
    )
