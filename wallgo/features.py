"""신경망 입력 평면과 학습 목표 변환."""

from __future__ import annotations

import numpy as np

from .engine import ACTION_PERM, DIR_MAP, FOUR_STONE, NUM_CELLS, RED, SIZE, STONES_PER_PLAYER, State, spatial_transform
from .heuristic import distances

NUM_FEATURES = 18
DIR_CHANNELS = (2, 3, 4, 5)


def encode(state: State) -> np.ndarray:
    """둘 차례인 사람 기준 입력 평면 (18, 7, 7)."""
    me, opp = state.to_move, 1 - state.to_move
    planes = np.zeros((NUM_FEATURES, NUM_CELLS), dtype=np.float32)
    planes[0, list(state.stones[me])] = 1.0
    planes[1, list(state.stones[opp])] = 1.0
    for d in range(4):
        planes[2 + d] = [1.0 if state.blocked(c, d) else 0.0 for c in range(NUM_CELLS)]
    regions = state.regions()
    owner_channel = {me: 6, opp: 7, -1: 8, 2: 9}
    for cell in range(NUM_CELLS):
        planes[owner_channel[regions.owners[regions.label[cell]]], cell] = 1.0
    for channel, player in ((10, me), (11, opp)):
        for src in state.stones[player]:
            planes[channel, state.reachable(src)] = 1.0
    planes[12] = 1.0 if state.in_setup else 0.0
    planes[13] = (STONES_PER_PLAYER - len(state.stones[me])) / STONES_PER_PLAYER
    planes[14] = 1.0 if me == RED else 0.0
    planes[15] = 1.0 if state.mode == FOUR_STONE else 0.0
    mixed = planes[9] > 0
    d_me = np.array(distances(state, me))
    d_opp = np.array(distances(state, opp))
    planes[16] = mixed & (d_me < d_opp)
    planes[17] = mixed & (d_opp < d_me)
    return planes.reshape(NUM_FEATURES, SIZE, SIZE)


def transform_planes(planes: np.ndarray, sym: int) -> np.ndarray:
    """입력 평면 (..., 18, 7, 7)에 대칭 변환을 적용한다. 변(邊) 방향 채널도 함께 바꾼다."""
    out = spatial_transform(planes, sym)
    if sym == 0:
        return out
    moved = out.copy()
    for d in range(4):
        moved[..., DIR_CHANNELS[DIR_MAP[sym][d]], :, :] = out[..., DIR_CHANNELS[d], :, :]
    return moved


def transform_actions(actions: np.ndarray, sym: int) -> np.ndarray:
    """수 번호 배열에 대칭 변환을 적용한다."""
    return ACTION_PERM[sym][actions]
