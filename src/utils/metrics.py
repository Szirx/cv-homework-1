import numpy as np

def trajectory_lengths(tracks):
    return np.array([len(t) for t in tracks])

def lost_tracks_ratio(status):
    return 1.0 - status.mean()

def flow_magnitude_stats(flow):
    mag = np.linalg.norm(flow, axis=2)
    return mag.mean(), mag.std(), mag.max()
