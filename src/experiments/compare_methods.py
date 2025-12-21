import sys
import os
import numpy as np
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.config import *
from src.utils.video_io import to_gray, read_video
from src.lk.keypoints import detect_keypoints
from src.lk.lk_tracker import track_points
from src.lk.trajectories import init_tracks, update_tracks
from src.farneback.dense_flow import compute_dense_flow
from src.farneback.flow_postprocess import flow_magnitude
from src.farneback.motion_segmentation import motion_mask, refine_mask

def compare_sensitivity():
    """
    Простейшее сравнение чувствительности методов к текстуре, blur, тени, шум.
    Делим видео на фрагменты вручную и считаем метрики.
    """
    frames = read_video(VIDEO_PATH, MAX_FRAMES, RESIZE_TO)
    fragments = {
        "textured": (0, 50),
        "flat": (51, 100),
        "motion_blur": (101, 150),
        "shadows": (151, 200)
    }

    results = {}
    grays = to_gray(frames)

    for frag_name, (start, end) in fragments.items():
        frag_frames = frames[start:end]
        frag_grays = grays[start:end]

        pts = detect_keypoints(frag_grays[0], GFTT_PARAMS)
        tracks = init_tracks(pts)
        prev_pts = pts.reshape(-1,1,2)
        active_counts = []
        for i in range(1, len(frag_grays)):
            next_pts, status, _ = track_points(frag_grays[i-1], frag_grays[i], prev_pts, LK_PARAMS)
            tracks = update_tracks(tracks, next_pts.reshape(-1,2), status)
            active_counts.append(np.sum(status))
            prev_pts = next_pts[status==1].reshape(-1,1,2)
        lost_ratio = 1 - np.mean(active_counts)/len(pts)
        results.setdefault("LK", {})[frag_name] = lost_ratio

        active_pixels = []
        for i in range(1, len(frag_grays)):
            flow = compute_dense_flow(frag_grays[i-1], frag_grays[i], FARNEBACK_PARAMS)
            mag = flow_magnitude(flow)
            mask = refine_mask(motion_mask(mag, FLOW_MAG_THRESHOLD))
            active_pixels.append(np.sum(mask>0)/mask.size)
        results.setdefault("Farnebäck", {})[frag_name] = np.mean(active_pixels)

    os.makedirs("outputs/plots", exist_ok=True)
    labels = list(fragments.keys())
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(x - width/2, [results["LK"][l] for l in labels], width, label="LK")
    ax.bar(x + width/2, [results["Farnebäck"][l] for l in labels], width, label="Farnebäck")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Метрика ошибки / активности")
    ax.set_title("Сравнение чувствительности методов к условиям видео")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/plots/method_sensitivity.png")
    plt.close()
    print("Сравнение чувствительности методов сохранено в outputs/plots/method_sensitivity.png")
