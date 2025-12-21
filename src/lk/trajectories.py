def init_tracks(points):
    return [[tuple(p.astype(int))] for p in points]


def update_tracks(tracks, next_pts, status):
    new_tracks = []
    for tr, p, s in zip(tracks, next_pts, status):
        if s:
            tr.append(tuple(p.astype(int)))
            new_tracks.append(tr)
    return new_tracks
