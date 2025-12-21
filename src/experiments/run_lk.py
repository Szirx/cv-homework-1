import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)
import matplotlib.pyplot as plt

from src.config import *
from src.utils.video_io import *
from src.lk.keypoints import *
from src.lk.lk_tracker import *
from src.lk.trajectories import *
from src.utils.visualization import *
from src.utils.metrics import lost_tracks_ratio

def run_lk_pipeline():
    frames = read_video(VIDEO_PATH, MAX_FRAMES, RESIZE_TO)
    grays = to_gray(frames)

    pts = detect_keypoints(grays[0], GFTT_PARAMS)
    tracks = init_tracks(pts)
    prev_pts = pts.reshape(-1, 1, 2)

    out_frames = []
    active_tracks_per_frame = []

    for i in range(1, len(grays)):
        next_pts, status, _ = track_points(
            grays[i-1], grays[i], prev_pts, LK_PARAMS
        )
        tracks = update_tracks(tracks, next_pts.reshape(-1, 2), status)
        vis = draw_lk_tracks(frames[i], tracks)
        out_frames.append(vis)

        active_count = np.sum(status)
        active_tracks_per_frame.append(active_count)

        prev_pts = next_pts[status == 1].reshape(-1, 1, 2)

    os.makedirs("outputs/plots", exist_ok=True)

    plt.figure(figsize=(8,4))
    plt.plot(range(1, len(grays)), active_tracks_per_frame, marker='o')
    plt.xlabel("Кадр")
    plt.ylabel("Количество активных треков")
    plt.title("Динамика количества треков (LK)")
    plt.grid(True)
    plt.savefig("outputs/plots/active_tracks_over_time.png")
    plt.close()

    print("Доля потерянных треков:", lost_tracks_ratio(status))

    os.makedirs("outputs/videos", exist_ok=True)
    save_video(out_frames, "outputs/videos/lk_tracks.mp4")
