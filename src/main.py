import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

import argparse
from src.config import *
from src.utils.video_io import read_video
from src.experiments.run_lk import run_lk_pipeline
from src.experiments.run_farneback import run_farneback_pipeline
from src.experiments.compare_methods import compare_sensitivity

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["lk", "farneback", "compare_methods"], required=True)
    args = parser.parse_args()

    if args.method == "lk":
        run_lk_pipeline()
    if args.method == "farneback":
        run_farneback_pipeline()
    if args.method=="compare_methods":
        compare_sensitivity()