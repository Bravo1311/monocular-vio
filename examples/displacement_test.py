"""Inspect paired image-displacement vectors from a saved tracking run."""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks_file", type=Path, help="Path to tracks.npz from track_euroc.py")
    args = parser.parse_args()

    with np.load(args.tracks_file.expanduser(), allow_pickle=False) as data:
        p0 = data["previous_points"]
        p1 = data["next_points"]
        keep = data["drawable"]

    p0_kept = p0[keep]
    p1_kept = p1[keep]
    displacements = p1_kept - p0_kept

    print("Shape:", displacements.shape)
    print("First five (du, dv) displacements [pixels]:")
    print(displacements[:5])


if __name__ == "__main__":
    main()
