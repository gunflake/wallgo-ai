import random

import numpy as np
import pytest

from wallgo.engine import (
    ACTION_PERM,
    EDGE,
    BLUE,
    EMPTY,
    FOUR_STONE,
    NUM_ACTIONS,
    RED,
    State,
    action_to_str,
    decode,
    format_record,
    parse_action,
    parse_cell,
    parse_record,
    replay,
)


def place(mode, cells):
    state = State.initial(mode)
    for cell in cells:
        state = state.play(parse_action(cell))
    return state


def four_stone_started():
    return place(FOUR_STONE, ["D4", "A7", "G1", "D1"])


def test_four_stone_preset_and_setup_order():
    state = State.initial(FOUR_STONE)
    assert sorted(state.stones[RED]) == sorted([parse_cell("B2"), parse_cell("F6")])
    assert sorted(state.stones[BLUE]) == sorted([parse_cell("B6"), parse_cell("F2")])
    order = []
    for cell in ["D4", "A7", "G1", "D1"]:
        order.append(state.to_move)
        state = state.play(parse_action(cell))
    assert order == [RED, BLUE, BLUE, RED]
    assert not state.in_setup
    assert state.to_move == RED


def test_empty_mode_setup_order():
    state = State.initial(EMPTY)
    order = []
    for cell in ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1"]:
        order.append(state.to_move)
        state = state.play(parse_action(cell))
    assert order == [RED, BLUE, BLUE, RED, RED, BLUE, BLUE, RED]
    assert state.to_move == RED and len(state.stones[RED]) == 4 and len(state.stones[BLUE]) == 4


def test_cannot_place_on_stone():
    state = State.initial(FOUR_STONE)
    with pytest.raises(ValueError):
        state.play(parse_action("B2"))


def test_reachable_on_open_board_is_diamond_of_13():
    state = four_stone_started()
    assert len(state.reachable(parse_cell("D4"))) == 13


def test_two_step_move_can_turn():
    state = four_stone_started()
    assert parse_cell("E5") in state.reachable(parse_cell("D4"))


def test_stone_blocks_path_and_destination():
    state = four_stone_started()
    reach = state.reachable(parse_cell("A7"))
    assert parse_cell("B6") not in reach
    assert parse_cell("C7") in reach
    reach_d1 = set(state.reachable(parse_cell("D1")))
    assert parse_cell("G1") not in reach_d1


def test_wall_blocks_movement():
    state = four_stone_started()
    state = state.play(parse_action("D4/U"))
    reach = state.reachable(parse_cell("D4"))
    assert parse_cell("D5") not in reach
    assert parse_cell("D6") not in reach
    assert parse_cell("C5") in reach


def test_zero_step_move_and_edge_wall_forbidden():
    state = four_stone_started()
    with pytest.raises(ValueError):
        state.play(parse_action("D1/D"))
    with pytest.raises(ValueError):
        state.play(parse_action("A7/R"))
    after = state.play(parse_action("D1/U"))
    assert parse_cell("D1") in after.stones[RED]


def test_duplicate_wall_forbidden():
    state = four_stone_started()
    state = state.play(parse_action("D4/U"))
    state = state.play(parse_action("A7/D"))
    with pytest.raises(ValueError):
        state.play(parse_action("D4/U"))
    with pytest.raises(ValueError):
        state.play(parse_action("D4-D5/D"))


def test_turns_alternate_in_play():
    state = four_stone_started()
    assert state.to_move == RED
    state = state.play(parse_action("D4/U"))
    assert state.to_move == BLUE
    with pytest.raises(ValueError):
        state.play(parse_action("F6/U"))


def test_terminal_when_no_mixed_region():
    state = four_stone_started()
    assert not state.is_terminal()
    assert state.regions().mixed


def enclose(cell_dirs):
    walls = 0
    for cell, d in cell_dirs:
        walls |= 1 << EDGE[cell][d]
    return walls


RED_BOX = [(1, 1), (8, 1), (7, 2), (8, 2)]


def test_equal_territory_and_equal_largest_is_draw():
    walls = enclose(RED_BOX + [(40, 0), (41, 0), (40, 3), (47, 3)])
    state = State(EMPTY, ((0, 1, 7, 8), (47, 48, 40, 41)), walls, 8, RED, 8)
    assert state.is_terminal()
    assert state.scores() == (4, 4)
    assert state.winner() is None
    assert state.legal_actions() == []
    assert sorted(state.regions().sizes) == [4, 4, 41]


def test_largest_region_breaks_tie():
    walls = enclose(RED_BOX + [(47, 0), (48, 0), (47, 3), (45, 0), (46, 0), (45, 3)])
    state = State(EMPTY, ((0, 1, 7, 8), (45, 46, 47, 48)), walls, 8, RED, 8)
    assert state.is_terminal()
    assert state.scores() == (4, 4)
    assert state.winner() == RED


def test_bigger_territory_wins():
    walls = enclose(RED_BOX)
    state = State(EMPTY, ((0, 1, 7, 8), (45, 46, 47, 48)), walls, 8, RED, 8)
    assert state.is_terminal()
    assert state.scores() == (4, 45)
    assert state.winner() == BLUE
    own = state.ownership()
    assert own[0] == 1 and own[48] == -1 and sum(own) == 4 - 45


def test_action_string_roundtrip():
    for action in range(NUM_ACTIONS):
        kind, src, dst, d = decode(action)
        if dst < 0:
            continue
        assert parse_action(action_to_str(action)) == action


def test_record_roundtrip():
    rng = random.Random(1)
    state = State.initial(FOUR_STONE)
    actions = []
    while not state.is_terminal() and len(actions) < 20:
        a = rng.choice(state.legal_actions())
        actions.append(a)
        state = state.play(a)
    mode, parsed = parse_record(format_record(FOUR_STONE, actions))
    assert mode == FOUR_STONE and parsed == actions


@pytest.mark.parametrize("sym", range(8))
def test_symmetry_preserves_legality(sym):
    rng = random.Random(sym)
    state = State.initial(EMPTY)
    perm = ACTION_PERM[sym]
    assert sorted(perm.tolist()) == list(range(NUM_ACTIONS))
    for _ in range(40):
        if state.is_terminal():
            break
        legal = state.legal_actions()
        moved = state.transform(sym)
        assert sorted(int(perm[a]) for a in legal) == sorted(moved.legal_actions())
        assert moved.regions().sizes and sorted(moved.regions().sizes) == sorted(state.regions().sizes)
        a = rng.choice(legal)
        nxt = state.play(a)
        assert moved.play(int(perm[a])).key() == nxt.transform(sym).key()
        state = nxt


def test_random_games_invariants():
    rng = random.Random(0)
    lengths = []
    for game in range(300):
        state = State.initial(FOUR_STONE if game % 2 else EMPTY)
        plies = 0
        while not state.is_terminal():
            legal = state.legal_actions()
            assert legal, "끝나지 않은 국면에는 둘 수가 있어야 한다"
            state = state.play(rng.choice(legal))
            plies += 1
            assert plies < 120
        red_total, blue_total = state.scores()
        assert red_total + blue_total <= 49
        assert len(state.stones[RED]) == 4 and len(state.stones[BLUE]) == 4
        assert bin(state.occ).count("1") == 8
        lengths.append(plies)
    assert max(lengths) <= 8 + 84
    assert np.mean(lengths) > 10
