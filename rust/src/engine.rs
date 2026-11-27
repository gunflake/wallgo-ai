//! 벽바둑 규칙 엔진. 수 번호와 칸 번호는 Python `wallgo/engine.py`와 같다.

use std::sync::OnceLock;

pub const SIZE: usize = 7;
pub const NUM_CELLS: usize = 49;
pub const NUM_PATTERNS: usize = 13;
pub const MOVE_CHANNELS: usize = NUM_PATTERNS * 4;
pub const SETUP_BASE: usize = NUM_CELLS * MOVE_CHANNELS;
pub const NUM_ACTIONS: usize = SETUP_BASE + NUM_CELLS;
pub const STONES_PER_PLAYER: usize = 4;
pub const RED: u8 = 0;
pub const BLUE: u8 = 1;

const DIR_VECTORS: [(i32, i32); 4] = [(-1, 0), (0, 1), (1, 0), (0, -1)];
const PATTERNS: [(i32, i32); NUM_PATTERNS] = [
    (0, 0),
    (-1, 0), (0, 1), (1, 0), (0, -1),
    (-2, 0), (0, 2), (2, 0), (0, -2),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
];

pub struct Tables {
    pub edge: [[i8; 4]; NUM_CELLS],
    pub neighbor: [[i8; 4]; NUM_CELLS],
    pub pattern_of: [[i8; NUM_CELLS]; NUM_CELLS],
    pub dest: [[i8; NUM_PATTERNS]; NUM_CELLS],
}

fn build_tables() -> Tables {
    let mut t = Tables {
        edge: [[-1; 4]; NUM_CELLS],
        neighbor: [[-1; 4]; NUM_CELLS],
        pattern_of: [[-1; NUM_CELLS]; NUM_CELLS],
        dest: [[-1; NUM_PATTERNS]; NUM_CELLS],
    };
    let n = SIZE as i32;
    for cell in 0..NUM_CELLS {
        let (r, c) = ((cell / SIZE) as i32, (cell % SIZE) as i32);
        for (d, (dr, dc)) in DIR_VECTORS.iter().enumerate() {
            let (nr, nc) = (r + dr, c + dc);
            if nr < 0 || nr >= n || nc < 0 || nc >= n {
                continue;
            }
            t.neighbor[cell][d] = (nr * n + nc) as i8;
            t.edge[cell][d] = match d {
                0 => ((r - 1) * n + c) as i8,
                2 => (r * n + c) as i8,
                1 => (n * (n - 1) + r * (n - 1) + c) as i8,
                _ => (n * (n - 1) + r * (n - 1) + c - 1) as i8,
            };
        }
        for (p, (dr, dc)) in PATTERNS.iter().enumerate() {
            let (nr, nc) = (r + dr, c + dc);
            if nr < 0 || nr >= n || nc < 0 || nc >= n {
                continue;
            }
            let dst = (nr * n + nc) as usize;
            t.dest[cell][p] = dst as i8;
            t.pattern_of[cell][dst] = p as i8;
        }
    }
    t
}

pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

/// 수 번호를 (배치 여부, 출발, 도착, 벽 방향)으로 푼다.
pub fn decode(action: usize) -> (bool, usize, usize, usize) {
    if action >= SETUP_BASE {
        let cell = action - SETUP_BASE;
        return (true, cell, cell, 0);
    }
    let src = action / MOVE_CHANNELS;
    let rest = action % MOVE_CHANNELS;
    let dst = tables().dest[src][rest / 4] as usize;
    (false, src, dst, rest % 4)
}

/// 이미 놓은 배치 수가 placed개일 때 다음에 놓을 사람.
fn setup_player(placed: u8) -> u8 {
    if placed % 4 == 0 || placed % 4 == 3 { RED } else { BLUE }
}

#[derive(Clone)]
pub struct Regions {
    pub label: [u8; NUM_CELLS],
    pub sizes: Vec<u8>,
    pub owners: Vec<i8>,
}

impl Regions {
    pub fn owner_of(&self, cell: usize) -> i8 {
        self.owners[self.label[cell] as usize]
    }

    pub fn mixed(&self) -> bool {
        self.owners.iter().any(|&o| o == 2)
    }
}

#[derive(Clone)]
pub struct State {
    pub four_stone: bool,
    pub stones: [[u8; STONES_PER_PLAYER]; 2],
    pub counts: [u8; 2],
    pub occ: u64,
    pub walls: u128,
    pub placed: u8,
    pub setup_total: u8,
    pub to_move: u8,
}

impl State {
    pub fn initial(four_stone: bool) -> State {
        let mut s = State {
            four_stone,
            stones: [[0; STONES_PER_PLAYER]; 2],
            counts: [0, 0],
            occ: 0,
            walls: 0,
            placed: 0,
            setup_total: if four_stone { 4 } else { 8 },
            to_move: RED,
        };
        if four_stone {
            s.add_stone(RED, 5 * SIZE + 1);
            s.add_stone(RED, SIZE + 5);
            s.add_stone(BLUE, SIZE + 1);
            s.add_stone(BLUE, 5 * SIZE + 5);
        }
        s
    }

    fn add_stone(&mut self, player: u8, cell: usize) {
        let p = player as usize;
        self.stones[p][self.counts[p] as usize] = cell as u8;
        self.counts[p] += 1;
        self.occ |= 1u64 << cell;
    }

    pub fn player_stones(&self, player: u8) -> &[u8] {
        &self.stones[player as usize][..self.counts[player as usize] as usize]
    }

    pub fn in_setup(&self) -> bool {
        self.placed < self.setup_total
    }

    #[inline]
    pub fn open(&self, cell: usize, d: usize) -> bool {
        let e = tables().edge[cell][d];
        e >= 0 && (self.walls >> e) & 1 == 0
    }

    /// src의 말이 0~2칸 이동으로 멈출 수 있는 칸 목록(첫 칸은 제자리).
    pub fn reachable(&self, src: usize, out: &mut Vec<u8>) {
        out.clear();
        out.push(src as u8);
        let t = tables();
        let mut seen: u64 = 1u64 << src;
        for d in 0..4 {
            if !self.open(src, d) {
                continue;
            }
            let mid = t.neighbor[src][d] as usize;
            if (self.occ >> mid) & 1 == 1 {
                continue;
            }
            if (seen >> mid) & 1 == 0 {
                seen |= 1u64 << mid;
                out.push(mid as u8);
            }
            for d2 in 0..4 {
                if !self.open(mid, d2) {
                    continue;
                }
                let dst = t.neighbor[mid][d2] as usize;
                if (self.occ >> dst) & 1 == 1 || (seen >> dst) & 1 == 1 {
                    continue;
                }
                seen |= 1u64 << dst;
                out.push(dst as u8);
            }
        }
    }

    /// 지금 둘 수 있는 수 번호 목록.
    pub fn legal_actions(&self, out: &mut Vec<u16>) {
        out.clear();
        if self.in_setup() {
            for c in 0..NUM_CELLS {
                if (self.occ >> c) & 1 == 0 {
                    out.push((SETUP_BASE + c) as u16);
                }
            }
            return;
        }
        if self.is_terminal() {
            return;
        }
        let t = tables();
        let mut reach = Vec::with_capacity(16);
        for &src in self.player_stones(self.to_move) {
            let src = src as usize;
            self.reachable(src, &mut reach);
            for &dst in &reach {
                let dst = dst as usize;
                let base = src * MOVE_CHANNELS + t.pattern_of[src][dst] as usize * 4;
                for d in 0..4 {
                    if self.open(dst, d) {
                        out.push((base + d) as u16);
                    }
                }
            }
        }
    }

    /// 수를 둔 새 국면. 합법성은 호출하는 쪽이 보장한다.
    pub fn play(&self, action: usize) -> State {
        let mut s = self.clone();
        let (is_setup, src, dst, d) = decode(action);
        let player = self.to_move;
        if is_setup {
            s.add_stone(player, dst);
            s.placed += 1;
            s.to_move = if s.placed < s.setup_total { setup_player(s.placed) } else { RED };
            return s;
        }
        let p = player as usize;
        for i in 0..s.counts[p] as usize {
            if s.stones[p][i] as usize == src {
                s.stones[p][i] = dst as u8;
            }
        }
        s.occ = (s.occ & !(1u64 << src)) | (1u64 << dst);
        s.walls |= 1u128 << tables().edge[dst][d];
        s.to_move = 1 - player;
        s
    }

    pub fn regions(&self) -> Regions {
        let t = tables();
        let mut label = [u8::MAX; NUM_CELLS];
        let mut sizes = Vec::with_capacity(4);
        let mut owners = Vec::with_capacity(4);
        let red = self.stone_mask(RED);
        let blue = self.stone_mask(BLUE);
        let mut stack = [0u8; NUM_CELLS];
        for start in 0..NUM_CELLS {
            if label[start] != u8::MAX {
                continue;
            }
            let rid = sizes.len() as u8;
            label[start] = rid;
            stack[0] = start as u8;
            let mut top = 1;
            let mut size = 0u8;
            let mut cells: u64 = 0;
            while top > 0 {
                top -= 1;
                let cell = stack[top] as usize;
                size += 1;
                cells |= 1u64 << cell;
                for d in 0..4 {
                    if !self.open(cell, d) {
                        continue;
                    }
                    let nxt = t.neighbor[cell][d] as usize;
                    if label[nxt] == u8::MAX {
                        label[nxt] = rid;
                        stack[top] = nxt as u8;
                        top += 1;
                    }
                }
            }
            let has_red = cells & red != 0;
            let has_blue = cells & blue != 0;
            sizes.push(size);
            owners.push(match (has_red, has_blue) {
                (true, true) => 2,
                (true, false) => RED as i8,
                (false, true) => BLUE as i8,
                _ => -1,
            });
        }
        Regions { label, sizes, owners }
    }

    pub fn stone_mask(&self, player: u8) -> u64 {
        self.player_stones(player).iter().fold(0u64, |m, &c| m | (1u64 << c))
    }

    pub fn is_terminal(&self) -> bool {
        !self.in_setup() && !self.regions().mixed()
    }

    /// (빨강, 파랑) 확정 영역 칸 수와 각자 가장 큰 영역.
    pub fn territory(&self) -> ([i32; 2], [i32; 2]) {
        let regions = self.regions();
        let mut total = [0i32; 2];
        let mut largest = [0i32; 2];
        for (size, owner) in regions.sizes.iter().zip(regions.owners.iter()) {
            if *owner == RED as i8 || *owner == BLUE as i8 {
                let o = *owner as usize;
                total[o] += *size as i32;
                largest[o] = largest[o].max(*size as i32);
            }
        }
        (total, largest)
    }

    /// 승자(0 빨강, 1 파랑, -1 무승부).
    pub fn winner(&self) -> i8 {
        let (total, largest) = self.territory();
        if total[0] != total[1] {
            return if total[0] > total[1] { 0 } else { 1 };
        }
        if largest[0] != largest[1] {
            return if largest[0] > largest[1] { 0 } else { 1 };
        }
        -1
    }

    /// 칸마다 확정 소유자(+1 빨강, -1 파랑, 0 그 밖).
    pub fn ownership(&self) -> [f32; NUM_CELLS] {
        let regions = self.regions();
        let mut own = [0f32; NUM_CELLS];
        for (c, o) in own.iter_mut().enumerate() {
            *o = match regions.owner_of(c) {
                0 => 1.0,
                1 => -1.0,
                _ => 0.0,
            };
        }
        own
    }
}

pub const INF: i64 = 1 << 20;

/// player의 말에서 각 칸까지 벽을 피해 가는 최단 칸 수(상대 말은 지나갈 수 없음).
pub fn distances(state: &State, player: u8) -> [i64; NUM_CELLS] {
    let t = tables();
    let mut dist = [INF; NUM_CELLS];
    let blockers = state.stone_mask(1 - player);
    let mut frontier: Vec<usize> = state.player_stones(player).iter().map(|&c| c as usize).collect();
    for &c in &frontier {
        dist[c] = 0;
    }
    let mut step = 0;
    while !frontier.is_empty() {
        step += 1;
        let mut nxt = Vec::new();
        for &cell in &frontier {
            for d in 0..4 {
                if !state.open(cell, d) {
                    continue;
                }
                let n = t.neighbor[cell][d] as usize;
                if dist[n] <= step || (blockers >> n) & 1 == 1 {
                    continue;
                }
                dist[n] = step;
                nxt.push(n);
            }
        }
        frontier = nxt;
    }
    dist
}

/// 확정 영역 + 섞인 영역의 보로노이 분할로 빨강 기준 예상 점수 차(Python heuristic.estimate와 같다).
pub fn estimate(state: &State) -> f64 {
    let regions = state.regions();
    let red = distances(state, RED);
    let blue = distances(state, BLUE);
    let tempo = if state.to_move == RED { 0.5 } else { -0.5 };
    let mut total = 0.0f64;
    for cell in 0..NUM_CELLS {
        total += match regions.owner_of(cell) {
            0 => 1.0,
            1 => -1.0,
            2 => {
                let gap = (blue[cell] - red[cell]) as f64 + tempo;
                if gap == 0.0 { 0.0 } else if gap.abs() >= 1.0 { gap.signum() } else { gap }
            }
            _ => 0.0,
        };
    }
    total
}

pub const NUM_FEATURES: usize = 18;

/// 둘 차례인 사람 기준 입력 평면 18×49(Python features.encode와 같다).
pub fn encode(state: &State, out: &mut [f32]) {
    out.fill(0.0);
    let me = state.to_move;
    let opp = 1 - me;
    let plane = |k: usize, c: usize| k * NUM_CELLS + c;
    for &c in state.player_stones(me) {
        out[plane(0, c as usize)] = 1.0;
    }
    for &c in state.player_stones(opp) {
        out[plane(1, c as usize)] = 1.0;
    }
    for c in 0..NUM_CELLS {
        for d in 0..4 {
            if !state.open(c, d) {
                out[plane(2 + d, c)] = 1.0;
            }
        }
    }
    let regions = state.regions();
    for c in 0..NUM_CELLS {
        let o = regions.owner_of(c);
        let k = if o == me as i8 { 6 } else if o == opp as i8 { 7 } else if o == -1 { 8 } else { 9 };
        out[plane(k, c)] = 1.0;
    }
    let mut reach = Vec::with_capacity(16);
    for (k, player) in [(10, me), (11, opp)] {
        for &src in state.player_stones(player) {
            state.reachable(src as usize, &mut reach);
            for &c in &reach {
                out[plane(k, c as usize)] = 1.0;
            }
        }
    }
    let setup = if state.in_setup() { 1.0 } else { 0.0 };
    let remaining = (STONES_PER_PLAYER - state.counts[me as usize] as usize) as f32 / STONES_PER_PLAYER as f32;
    let is_red = if me == RED { 1.0 } else { 0.0 };
    let four = if state.four_stone { 1.0 } else { 0.0 };
    let d_me = distances(state, me);
    let d_opp = distances(state, opp);
    for c in 0..NUM_CELLS {
        out[plane(12, c)] = setup;
        out[plane(13, c)] = remaining;
        out[plane(14, c)] = is_red;
        out[plane(15, c)] = four;
        if regions.owner_of(c) == 2 {
            out[plane(16, c)] = if d_me[c] < d_opp[c] { 1.0 } else { 0.0 };
            out[plane(17, c)] = if d_opp[c] < d_me[c] { 1.0 } else { 0.0 };
        }
    }
}
