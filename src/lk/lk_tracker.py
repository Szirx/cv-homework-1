import cv2


def track_points(prev_gray, curr_gray, prev_pts, lk_params):
    next_pts, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, prev_pts, None, **lk_params
    )
    return next_pts, status.reshape(-1), err
