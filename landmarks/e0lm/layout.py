"""Layout of MediaPipe Holistic landmarks in the package arrays (see SPEC.md, section 3)."""
from __future__ import annotations

N_POSE = 33
N_HAND = 21
N_FACE = 478  # 468 face mesh points + 10 iris points

POSE = slice(0, N_POSE)                                   # 0–32
LEFT_HAND = slice(POSE.stop, POSE.stop + N_HAND)          # 33–53
RIGHT_HAND = slice(LEFT_HAND.stop, LEFT_HAND.stop + N_HAND)  # 54–74
FACE = slice(RIGHT_HAND.stop, RIGHT_HAND.stop + N_FACE)   # 75–552

N_POINTS = FACE.stop          # 553 — total points in the xyz array
N_WORLD = RIGHT_HAND.stop     # 75 — pose and both hands in the world array

# Columns of the presence mask present[T, 4]
PRESENT_COLUMNS = ("pose", "left_hand", "right_hand", "face")
P_POSE, P_LEFT_HAND, P_RIGHT_HAND, P_FACE = range(4)

# MediaPipe pose landmark indices (anatomical side of the signer)
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

HAND_WRIST = 0  # hand point 0 is the wrist


def block_slices() -> dict[str, slice]:
    """Slices of the xyz array blocks by part name."""
    return {"pose": POSE, "left_hand": LEFT_HAND, "right_hand": RIGHT_HAND, "face": FACE}
