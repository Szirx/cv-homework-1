# video
VIDEO_PATH = "data/raw/input_video.mp4"
MAX_FRAMES = 200
RESIZE_TO = (2160, 3840)
# LK params
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=3,
    criteria=(3, 10, 0.03),
)

GFTT_PARAMS = dict(
    maxCorners=500,
    qualityLevel=0.01,
    minDistance=7,
    blockSize=7,
)

# Farneback params
FARNEBACK_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)

# motion mask
FLOW_MAG_THRESHOLD = 1.5
