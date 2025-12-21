import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)
import matplotlib.pyplot as plt

from src.config import *
from src.utils.video_io import *
from src.farneback.dense_flow import *
from src.farneback.flow_postprocess import *
from src.farneback.motion_segmentation import *
from src.utils.visualization import *
from src.farneback.flow_postprocess import flow_magnitude

def run_farneback_pipeline():
    frames = read_video(VIDEO_PATH, MAX_FRAMES, RESIZE_TO)
    grays = to_gray(frames)

    flow_vis = []
    mask_vis = []

    active_pixels_per_frame = []

    for i in range(1, len(grays)):
        flow = compute_dense_flow(grays[i-1], grays[i], FARNEBACK_PARAMS)
        mag = flow_magnitude(flow)
        mask = refine_mask(motion_mask(mag, FLOW_MAG_THRESHOLD))

        flow_vis.append(flow_to_color(flow))
        mask_vis.append(overlay_mask(frames[i], mask))

        active_pixels_per_frame.append(np.sum(mask > 0))


    plt.figure(figsize=(8,4))
    plt.plot(range(1, len(grays)), active_pixels_per_frame, marker='o')
    plt.xlabel("Кадр")
    plt.ylabel("Количество пикселей движения")
    plt.title("Динамика движения (Farnebäck)")
    plt.grid(True)
    plt.savefig("outputs/plots/active_motion_over_time.png")
    plt.close()

    os.makedirs("outputs/videos", exist_ok=True)
    save_video(flow_vis, "outputs/videos/farneback_flow.mp4")
    save_video(mask_vis, "outputs/videos/motion_mask.mp4")
