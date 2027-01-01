"""Single frame selection policy for the complete Phase III.2 evaluation grid."""

import hashlib

POLICY = "unique_ed_es_v1"


def select(rows, ed, es, protocol):
    key = (ed["patient_id"], ed["view"])
    if protocol not in ("endpoint", "sequential"):
        raise ValueError("Unknown protocol")
    if any((r["patient_id"], r["view"]) != key for r in [*rows, es]):
        raise ValueError("Mixed sequences")
    if any(
        r["phase"] != phase or not r["gt_manual"]
        for phase, r in [("ED", ed), ("ES", es)]
    ):
        raise ValueError("Manual endpoint required")
    start, end = int(ed["frame_index"]), int(es["frame_index"])
    if start == end:
        raise ValueError("Coincident endpoints")
    direction = 1 if start < end else -1
    indices = list(range(start, end + direction, direction))
    frames = {}
    for row in rows:
        if row["source"] == "endpoint":
            continue
        i = int(row["frame_index"])
        if row["source"] != "half_sequence" or i in frames:
            raise ValueError("Unexpected or duplicate source frame")
        frames[i] = row["image"]["bytes"]
    if set(indices) != set(frames):
        raise ValueError("Non-contiguous sequence")
    if protocol == "endpoint":
        indices = [start, end]
    images = [frames[i] for i in indices]
    h = hashlib.sha256()
    for i, b in zip(indices, images):
        h.update(f"{key[0]}|{key[1]}|{i}|".encode())
        h.update(hashlib.sha256(b).digest())
    return images, dict(
        frame_policy=POLICY,
        n_frames=len(indices),
        frame_ids=",".join(map(str, indices)),
        frame_sha256=h.hexdigest(),
    )
