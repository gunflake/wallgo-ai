"""벽바둑(Wall Go) 규칙 엔진."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 7
NUM_CELLS = SIZE * SIZE
STONES_PER_PLAYER = 4
RED, BLUE = 0, 1
PLAYER_NAMES = ("빨강", "파랑")

DIR_VECTORS = ((-1, 0), (0, 1), (1, 0), (0, -1))
DIR_LETTERS = "URDL"
PATTERNS = (
    (0, 0),
    (-1, 0), (0, 1), (1, 0), (0, -1),
    (-2, 0), (0, 2), (2, 0), (0, -2),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
NUM_PATTERNS = len(PATTERNS)
MOVE_CHANNELS = NUM_PATTERNS * 4
NUM_MOVE_ACTIONS = NUM_CELLS * MOVE_CHANNELS
SETUP_BASE = NUM_MOVE_ACTIONS
NUM_ACTIONS = NUM_MOVE_ACTIONS + NUM_CELLS
NUM_EDGES = 2 * SIZE * (SIZE - 1)

FOUR_STONE = "4stone"
EMPTY = "empty"
FOUR_STONE_PRESET = ((5 * SIZE + 1, 1 * SIZE + 5), (1 * SIZE + 1, 5 * SIZE + 5))


def rc(cell: int) -> tuple[int, int]:
    """칸 번호를 (행, 열)로 바꾼다."""
    return divmod(cell, SIZE)


def _edge_id(cell: int, d: int) -> int:
    r, c = rc(cell)
    if d == 0:
        return -1 if r == 0 else (r - 1) * SIZE + c
    if d == 2:
        return -1 if r == SIZE - 1 else r * SIZE + c
    if d == 1:
        return -1 if c == SIZE - 1 else SIZE * (SIZE - 1) + r * (SIZE - 1) + c
    return -1 if c == 0 else SIZE * (SIZE - 1) + r * (SIZE - 1) + c - 1


def _neighbor(cell: int, d: int) -> int:
    r, c = rc(cell)
    dr, dc = DIR_VECTORS[d]
    nr, nc = r + dr, c + dc
    if 0 <= nr < SIZE and 0 <= nc < SIZE:
        return nr * SIZE + nc
    return -1


EDGE = tuple(tuple(_edge_id(cell, d) for d in range(4)) for cell in range(NUM_CELLS))
NEIGHBOR = tuple(tuple(_neighbor(cell, d) for d in range(4)) for cell in range(NUM_CELLS))
EDGE_CELLS = [None] * NUM_EDGES
for _cell in range(NUM_CELLS):
    for _d in (1, 2):
        if EDGE[_cell][_d] >= 0:
            EDGE_CELLS[EDGE[_cell][_d]] = (_cell, NEIGHBOR[_cell][_d])
EDGE_CELLS = tuple(EDGE_CELLS)


def _dest(cell: int, p: int) -> int:
    r, c = rc(cell)
    dr, dc = PATTERNS[p]
    nr, nc = r + dr, c + dc
    if 0 <= nr < SIZE and 0 <= nc < SIZE:
        return nr * SIZE + nc
    return -1


DEST = tuple(tuple(_dest(cell, p) for p in range(NUM_PATTERNS)) for cell in range(NUM_CELLS))
PATTERN_OF = {}
for _f in range(NUM_CELLS):
    for _p in range(NUM_PATTERNS):
        if DEST[_f][_p] >= 0:
            PATTERN_OF[(_f, DEST[_f][_p])] = _p


def move_action(src: int, dst: int, wall_dir: int) -> int:
    """이동+벽 수의 번호를 만든다."""
    return src * MOVE_CHANNELS + PATTERN_OF[(src, dst)] * 4 + wall_dir


def setup_action(cell: int) -> int:
    """배치 수의 번호를 만든다."""
    return SETUP_BASE + cell


def decode(action: int) -> tuple[str, int, int, int]:
    """수 번호를 ('setup', 칸, 칸, -1) 또는 ('move', 출발, 도착, 벽 방향)으로 푼다."""
    if action >= SETUP_BASE:
        cell = action - SETUP_BASE
        return "setup", cell, cell, -1
    src, rest = divmod(action, MOVE_CHANNELS)
    p, d = divmod(rest, 4)
    return "move", src, DEST[src][p], d


def setup_player(placed: int) -> int:
    """이미 놓은 배치 수가 placed개일 때 다음에 놓을 사람."""
    return RED if placed % 4 in (0, 3) else BLUE


@dataclass(frozen=True)
class Regions:
    """벽으로 나뉜 영역 계산 결과."""

    label: tuple[int, ...]
    sizes: tuple[int, ...]
    owners: tuple[int, ...]

    @property
    def mixed(self) -> bool:
        return any(o == 2 for o in self.owners)

    def territory(self, player: int) -> list[int]:
        return [s for s, o in zip(self.sizes, self.owners) if o == player]


class State:
    """한 국면. 수를 두면 새 State를 돌려준다."""

    __slots__ = ("mode", "stones", "occ", "walls", "placed", "setup_total", "to_move", "ply", "_regions", "_legal")

    def __init__(self, mode, stones, walls, placed, to_move, ply):
        self.mode = mode
        self.stones = stones
        self.occ = 0
        for cells in stones:
            for cell in cells:
                self.occ |= 1 << cell
        self.walls = walls
        self.placed = placed
        self.setup_total = 4 if mode == FOUR_STONE else 8
        self.to_move = to_move
        self.ply = ply
        self._regions = None
        self._legal = None

    @classmethod
    def initial(cls, mode: str = FOUR_STONE) -> State:
        """시작 국면을 만든다."""
        if mode == FOUR_STONE:
            stones = (FOUR_STONE_PRESET[RED], FOUR_STONE_PRESET[BLUE])
        else:
            stones = ((), ())
        return cls(mode, stones, 0, 0, RED, 0)

    @property
    def in_setup(self) -> bool:
        return self.placed < self.setup_total

    def blocked(self, cell: int, d: int) -> bool:
        """칸의 d 방향 변이 가장자리이거나 벽이면 True."""
        e = EDGE[cell][d]
        return e < 0 or (self.walls >> e) & 1 == 1

    def reachable(self, src: int) -> list[int]:
        """src의 말이 0~2칸 이동으로 멈출 수 있는 칸 목록."""
        out = [src]
        occ = self.occ
        walls = self.walls
        seen = 1 << src
        for d in range(4):
            e = EDGE[src][d]
            if e < 0 or (walls >> e) & 1:
                continue
            mid = NEIGHBOR[src][d]
            if (occ >> mid) & 1:
                continue
            if not (seen >> mid) & 1:
                seen |= 1 << mid
                out.append(mid)
            for d2 in range(4):
                e2 = EDGE[mid][d2]
                if e2 < 0 or (walls >> e2) & 1:
                    continue
                dst = NEIGHBOR[mid][d2]
                if (occ >> dst) & 1 or (seen >> dst) & 1:
                    continue
                seen |= 1 << dst
                out.append(dst)
        return out

    def legal_actions(self) -> list[int]:
        """지금 둘 수 있는 수 번호 목록."""
        if self._legal is not None:
            return self._legal
        if self.in_setup:
            legal = [SETUP_BASE + c for c in range(NUM_CELLS) if not (self.occ >> c) & 1]
        elif self.is_terminal():
            legal = []
        else:
            legal = []
            walls = self.walls
            for src in self.stones[self.to_move]:
                base = src * MOVE_CHANNELS
                for dst in self.reachable(src):
                    pbase = base + PATTERN_OF[(src, dst)] * 4
                    edges = EDGE[dst]
                    for d in range(4):
                        e = edges[d]
                        if e >= 0 and not (walls >> e) & 1:
                            legal.append(pbase + d)
        self._legal = legal
        return legal

    def play(self, action: int) -> State:
        """수를 두고 새 국면을 돌려준다. 규칙에 어긋나면 ValueError."""
        if action not in self.legal_actions():
            raise ValueError(f"둘 수 없는 수입니다: {action_to_str(action)}")
        kind, src, dst, d = decode(action)
        player = self.to_move
        stones = list(self.stones)
        if kind == "setup":
            stones[player] = stones[player] + (dst,)
            placed = self.placed + 1
            to_move = setup_player(placed) if placed < self.setup_total else RED
            return State(self.mode, tuple(stones), self.walls, placed, to_move, self.ply + 1)
        stones[player] = tuple(dst if s == src else s for s in stones[player])
        walls = self.walls | (1 << EDGE[dst][d])
        return State(self.mode, tuple(stones), walls, self.placed, 1 - player, self.ply + 1)

    def regions(self) -> Regions:
        """벽으로 나뉜 영역과 각 영역의 주인(0 빨강, 1 파랑, -1 빈 영역, 2 섞임)을 구한다."""
        if self._regions is not None:
            return self._regions
        label = [-1] * NUM_CELLS
        sizes, owners = [], []
        red = sum(1 << c for c in self.stones[RED])
        blue = sum(1 << c for c in self.stones[BLUE])
        walls = self.walls
        for start in range(NUM_CELLS):
            if label[start] >= 0:
                continue
            rid = len(sizes)
            label[start] = rid
            stack = [start]
            size = 0
            has_red = has_blue = False
            while stack:
                cell = stack.pop()
                size += 1
                has_red = has_red or (red >> cell) & 1 == 1
                has_blue = has_blue or (blue >> cell) & 1 == 1
                for d in range(4):
                    e = EDGE[cell][d]
                    if e < 0 or (walls >> e) & 1:
                        continue
                    nxt = NEIGHBOR[cell][d]
                    if label[nxt] < 0:
                        label[nxt] = rid
                        stack.append(nxt)
            sizes.append(size)
            owners.append(2 if has_red and has_blue else RED if has_red else BLUE if has_blue else -1)
        self._regions = Regions(tuple(label), tuple(sizes), tuple(owners))
        return self._regions

    def is_terminal(self) -> bool:
        """두 사람의 말이 함께 있는 영역이 없으면 끝난다."""
        if self.in_setup:
            return False
        return not self.regions().mixed

    def scores(self) -> tuple[int, int]:
        """(빨강, 파랑) 확정 영역 칸 수."""
        regions = self.regions()
        return sum(regions.territory(RED)), sum(regions.territory(BLUE))

    def winner(self) -> int | None:
        """끝난 국면의 승자. 무승부면 None."""
        red_total, blue_total = self.scores()
        if red_total != blue_total:
            return RED if red_total > blue_total else BLUE
        regions = self.regions()
        red_max = max(regions.territory(RED), default=0)
        blue_max = max(regions.territory(BLUE), default=0)
        if red_max != blue_max:
            return RED if red_max > blue_max else BLUE
        return None

    def ownership(self) -> list[int]:
        """칸마다 확정 소유자(+1 빨강, -1 파랑, 0 그 밖)."""
        regions = self.regions()
        sign = {RED: 1, BLUE: -1}
        return [sign.get(regions.owners[regions.label[c]], 0) for c in range(NUM_CELLS)]

    def transform(self, sym: int) -> State:
        """8가지 대칭 중 하나로 판을 돌리거나 뒤집은 국면."""
        cmap = CELL_MAP[sym]
        stones = tuple(tuple(cmap[c] for c in cells) for cells in self.stones)
        walls = 0
        for e in range(NUM_EDGES):
            if (self.walls >> e) & 1:
                walls |= 1 << EDGE_MAP[sym][e]
        return State(self.mode, stones, walls, self.placed, self.to_move, self.ply)

    def key(self) -> tuple:
        return (self.mode, tuple(sorted(self.stones[0])), tuple(sorted(self.stones[1])), self.walls, self.placed, self.to_move)

    def __repr__(self) -> str:
        return render(self)


def _spatial(arr: np.ndarray, sym: int) -> np.ndarray:
    arr = np.rot90(arr, k=sym % 4, axes=(-2, -1))
    if sym >= 4:
        arr = arr[..., ::-1]
    return arr


def spatial_transform(arr: np.ndarray, sym: int) -> np.ndarray:
    """마지막 두 축이 7×7인 배열에 대칭 변환을 적용한다."""
    return np.ascontiguousarray(_spatial(arr, sym))


def _build_symmetry_tables():
    grid = np.arange(NUM_CELLS).reshape(SIZE, SIZE)
    cell_maps, dir_maps, pattern_maps, edge_maps, action_perms = [], [], [], [], []
    center = 3 * SIZE + 3
    for sym in range(8):
        moved = _spatial(grid, sym)
        cmap = [0] * NUM_CELLS
        for new_pos, orig in enumerate(moved.reshape(-1)):
            cmap[int(orig)] = new_pos
        cr, cc = rc(cmap[center])

        def map_vector(dr, dc, cmap=cmap, cr=cr, cc=cc):
            r, c = rc(cmap[(3 + dr) * SIZE + 3 + dc])
            return r - cr, c - cc

        dmap = [DIR_VECTORS.index(map_vector(*DIR_VECTORS[d])) for d in range(4)]
        pmap = [PATTERNS.index(map_vector(*PATTERNS[p])) for p in range(NUM_PATTERNS)]
        emap = [0] * NUM_EDGES
        for e, (a, b) in enumerate(EDGE_CELLS):
            na, nb = cmap[a], cmap[b]
            d = next(d for d in range(4) if NEIGHBOR[na][d] == nb)
            emap[e] = EDGE[na][d]
        perm = np.zeros(NUM_ACTIONS, dtype=np.int64)
        for f in range(NUM_CELLS):
            for p in range(NUM_PATTERNS):
                for d in range(4):
                    perm[f * MOVE_CHANNELS + p * 4 + d] = cmap[f] * MOVE_CHANNELS + pmap[p] * 4 + dmap[d]
        for c in range(NUM_CELLS):
            perm[SETUP_BASE + c] = SETUP_BASE + cmap[c]
        cell_maps.append(tuple(cmap))
        dir_maps.append(tuple(dmap))
        pattern_maps.append(tuple(pmap))
        edge_maps.append(tuple(emap))
        action_perms.append(perm)
    return tuple(cell_maps), tuple(dir_maps), tuple(pattern_maps), tuple(edge_maps), tuple(action_perms)


CELL_MAP, DIR_MAP, PATTERN_MAP, EDGE_MAP, ACTION_PERM = _build_symmetry_tables()


def cell_name(cell: int) -> str:
    """칸 번호를 'B2' 같은 표기로 바꾼다(열 A~G, 아래 행이 1)."""
    r, c = rc(cell)
    return f"{'ABCDEFG'[c]}{SIZE - r}"


def parse_cell(text: str) -> int:
    """'B2' 같은 표기를 칸 번호로 바꾼다."""
    text = text.strip().upper()
    c = "ABCDEFG".index(text[0])
    r = SIZE - int(text[1:])
    if not (0 <= r < SIZE):
        raise ValueError(f"판 밖의 칸입니다: {text}")
    return r * SIZE + c


def action_to_str(action: int) -> str:
    """수 번호를 'B2'(배치) 또는 'B2-B4/U'(이동+벽) 표기로 바꾼다."""
    kind, src, dst, d = decode(action)
    if kind == "setup":
        return cell_name(dst)
    if dst < 0:
        return f"INVALID({action})"
    return f"{cell_name(src)}-{cell_name(dst)}/{DIR_LETTERS[d]}"


def parse_action(text: str) -> int:
    """기보 표기를 수 번호로 바꾼다. 'B2', 'B2-B4/U', 'B2/U'(제자리)를 받는다."""
    text = text.strip().upper()
    if "/" not in text:
        return setup_action(parse_cell(text))
    move, wall = text.split("/")
    src_text, _, dst_text = move.partition("-")
    src = parse_cell(src_text)
    dst = parse_cell(dst_text) if dst_text else src
    if (src, dst) not in PATTERN_OF:
        raise ValueError(f"2칸보다 먼 이동입니다: {text}")
    return move_action(src, dst, DIR_LETTERS.index(wall))


def parse_record(text: str) -> tuple[str, list[int]]:
    """기보 텍스트를 (모드, 수 번호 목록)으로 읽는다. '#' 뒤는 주석, 'mode: empty' 줄로 모드를 정한다."""
    mode = FOUR_STONE
    tokens = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.lower().startswith("mode"):
            value = line.split(":", 1)[1].strip().lower()
            mode = EMPTY if value.startswith("empty") else FOUR_STONE
            continue
        tokens.extend(line.replace(",", " ").split())
    return mode, [parse_action(tok) for tok in tokens if not tok.endswith(".")]


def format_record(mode: str, actions: list[int]) -> str:
    """기보를 텍스트로 쓴다."""
    lines = [f"mode: {mode}"]
    lines.extend(f"{i + 1}. {action_to_str(a)}" for i, a in enumerate(actions))
    return "\n".join(lines)


def replay(mode: str, actions: list[int]) -> list[State]:
    """기보를 처음부터 두어 각 수 이후의 국면 목록(시작 국면 포함)을 만든다."""
    states = [State.initial(mode)]
    for a in actions:
        states.append(states[-1].play(a))
    return states


def render(state: State) -> str:
    """국면을 글자 그림으로 그린다(R 빨강, B 파랑, |·─ 벽)."""
    red, blue = set(state.stones[RED]), set(state.stones[BLUE])
    lines = ["   " + "   ".join("ABCDEFG")]
    for r in range(SIZE):
        row = f"{SIZE - r} "
        for c in range(SIZE):
            cell = r * SIZE + c
            mark = "R" if cell in red else "B" if cell in blue else "."
            row += f" {mark} "
            if c < SIZE - 1:
                row += "|" if state.blocked(cell, 1) else " "
        lines.append(row)
        if r < SIZE - 1:
            sep = "  "
            for c in range(SIZE):
                sep += "───" if state.blocked(r * SIZE + c, 2) else "   "
                sep += " "
            lines.append(sep.rstrip())
    return "\n".join(lines)
