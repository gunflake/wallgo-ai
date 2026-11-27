//! 여러 판을 동시에 두며 잎 국면을 모아 신경망 한 번에 평가하는 자가대국·평가 대국 실행기.

use rayon::prelude::*;

use crate::engine::{BLUE, NUM_ACTIONS, NUM_CELLS, NUM_FEATURES, RED, State, encode, estimate};
use crate::mcts::{Path, Tree};
use crate::rng::Rng;

const PLANE_SIZE: usize = NUM_FEATURES * NUM_CELLS;

#[derive(Clone)]
pub struct Config {
    pub games: usize,
    pub sims: usize,
    pub leaves: usize,
    pub temperature_plies: usize,
    pub empty_ratio: f64,
    pub c_puct: f32,
    pub fpu_reduction: f32,
    pub noise: f32,
    pub seed: u64,
    pub eval_games: usize,
    pub opening_random: usize,
    pub versus_net: bool,
}

/// 끝난 한 판. 표본의 정책은 (수 번호, 방문 비율)을 이어 붙이고 offsets로 나눈다.
pub struct Finished {
    pub four_stone: bool,
    pub actions: Vec<u16>,
    pub winner: i8,
    pub totals: [i32; 2],
    pub ownership: [f32; NUM_CELLS],
    pub planes: Vec<f32>,
    pub players: Vec<u8>,
    pub policy_actions: Vec<u16>,
    pub policy_probs: Vec<f32>,
    pub offsets: Vec<u32>,
    pub net_color: i8,
}

struct Game {
    tree: Tree,
    rng: Rng,
    four_stone: bool,
    net_color: i8,
    target: f32,
    actions: Vec<u16>,
    planes: Vec<f32>,
    players: Vec<u8>,
    policy_actions: Vec<u16>,
    policy_probs: Vec<f32>,
    offsets: Vec<u32>,
    pending: Vec<(Path, u32)>,
    legal: Vec<u16>,
    done: Vec<Finished>,
}

pub struct Runner {
    cfg: Config,
    games: Vec<Game>,
    started: usize,
    offsets: Vec<usize>,
    sides: Vec<u8>,
    finished: Vec<Finished>,
}

impl Game {
    fn new(cfg: &Config, index: usize, seed: u64) -> Game {
        let mut rng = Rng::new(seed);
        let (four_stone, net_color) = if cfg.eval_games > 0 {
            ((index / 2) % 2 == 0, if index % 2 == 0 { RED as i8 } else { BLUE as i8 })
        } else {
            (rng.uniform() >= cfg.empty_ratio, -1)
        };
        Game {
            tree: Tree::new(State::initial(four_stone), cfg.c_puct, cfg.fpu_reduction),
            rng,
            four_stone,
            net_color,
            target: 0.0,
            actions: Vec::new(),
            planes: Vec::new(),
            players: Vec::new(),
            policy_actions: Vec::new(),
            policy_probs: Vec::new(),
            offsets: vec![0],
            pending: Vec::new(),
            legal: Vec::with_capacity(256),
            done: Vec::new(),
        }
    }

    fn evaluating(&self) -> bool {
        self.net_color >= 0
    }

    fn net_to_move(&self) -> bool {
        !self.evaluating() || self.tree.root().state.to_move as i8 == self.net_color
    }

    /// 평가가 필요한 잎이 생기거나 판이 끝날 때까지 탐색과 착수를 진행한다. 판이 끝나면 false.
    fn prepare(&mut self, cfg: &Config) -> bool {
        loop {
            if self.tree.root().terminal {
                self.finish();
                return false;
            }
            if self.actions.len() < cfg.opening_random {
                self.tree.root().state.legal_actions(&mut self.legal);
                let action = self.legal[self.rng.below(self.legal.len())];
                self.play(cfg, action);
                continue;
            }
            if !self.net_to_move() && !cfg.versus_net {
                let action = greedy_action(&self.tree.root().state, &mut self.rng, &mut self.legal);
                self.play(cfg, action);
                continue;
            }
            if !self.tree.root().expanded {
                self.tree.nodes[0].pending = true;
                self.pending.push((Vec::new(), 0));
                return true;
            }
            if self.tree.root().visits >= self.target {
                self.choose_move(cfg);
                continue;
            }
            let budget = cfg.leaves.min((self.target - self.tree.root().visits) as usize).max(1);
            self.tree.gather(budget, &mut self.pending);
            if !self.pending.is_empty() {
                return true;
            }
        }
    }

    fn play(&mut self, cfg: &Config, action: u16) {
        self.actions.push(action);
        if cfg.versus_net {
            let state = self.tree.root().state.play(action as usize);
            self.tree.reset(state);
            return;
        }
        self.tree.advance(action);
        if self.tree.root().expanded && !self.tree.root().terminal {
            self.begin_search(cfg);
        }
    }

    /// 뿌리가 막 펼쳐졌거나 재사용된 뒤 이번 수의 탐색 목표를 정한다.
    fn begin_search(&mut self, cfg: &Config) {
        if !self.evaluating() {
            self.tree.add_noise(&mut self.rng, cfg.noise);
        }
        self.target = self.tree.root().visits + cfg.sims as f32;
    }

    fn choose_move(&mut self, cfg: &Config) {
        let root = self.tree.root();
        let total: f32 = root.edges.iter().map(|e| e.n).sum::<f32>().max(1.0);
        if !self.evaluating() {
            encode_into(&root.state, &mut self.planes);
            self.players.push(root.state.to_move);
            for e in root.edges.iter().filter(|e| e.n > 0.0) {
                self.policy_actions.push(e.action);
                self.policy_probs.push(e.n / total);
            }
            self.offsets.push(self.policy_actions.len() as u32);
        }
        let idx = if !self.evaluating() && self.actions.len() < cfg.temperature_plies {
            let weights: Vec<f32> = root.edges.iter().map(|e| e.n).collect();
            self.rng.choose_weighted(&weights)
        } else {
            let best = self.tree.most_visited();
            best[self.rng.below(best.len())]
        };
        let action = self.tree.root().edges[idx].action;
        self.play(cfg, action);
    }

    fn finish(&mut self) {
        let state = &self.tree.root().state;
        let (totals, _) = state.territory();
        self.done.push(Finished {
            four_stone: self.four_stone,
            actions: std::mem::take(&mut self.actions),
            winner: state.winner(),
            totals,
            ownership: state.ownership(),
            planes: std::mem::take(&mut self.planes),
            players: std::mem::take(&mut self.players),
            policy_actions: std::mem::take(&mut self.policy_actions),
            policy_probs: std::mem::take(&mut self.policy_probs),
            offsets: std::mem::take(&mut self.offsets),
            net_color: self.net_color,
        });
    }

    /// 평가 결과를 받아 잎을 펼치고 역전파한다. values·scores는 잎에서 둘 차례인 사람 기준이다.
    fn feed(&mut self, cfg: &Config, logits: &[f32], values: &[f32], scores: &[f32]) {
        let pending = std::mem::take(&mut self.pending);
        let mut priors = Vec::with_capacity(256);
        let mut root_expanded = false;
        for (i, (path, leaf)) in pending.iter().enumerate() {
            let state = &self.tree.nodes[*leaf as usize].state;
            state.legal_actions(&mut self.legal);
            let row = &logits[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            softmax_legal(row, &self.legal, &mut priors);
            let sign = if state.to_move == RED { 1.0 } else { -1.0 };
            self.tree.finish(path, *leaf, &self.legal, &priors, sign * values[i], sign * scores[i]);
            root_expanded |= *leaf == 0;
        }
        if root_expanded {
            self.begin_search(cfg);
        }
    }
}

fn encode_into(state: &State, planes: &mut Vec<f32>) {
    let start = planes.len();
    planes.resize(start + PLANE_SIZE, 0.0);
    encode(state, &mut planes[start..]);
}

fn softmax_legal(row: &[f32], legal: &[u16], out: &mut Vec<f32>) {
    out.clear();
    let max = legal.iter().map(|&a| row[a as usize]).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for &a in legal {
        let p = (row[a as usize] - max).exp();
        sum += p;
        out.push(p);
    }
    out.iter_mut().for_each(|p| *p /= sum);
}

/// 한 수 앞 추정 점수가 가장 좋은 수(같으면 무작위). Python heuristic.greedy_action과 같은 기준이다.
pub fn greedy_action(state: &State, rng: &mut Rng, legal: &mut Vec<u16>) -> u16 {
    state.legal_actions(legal);
    let sign = if state.to_move == RED { 1.0 } else { -1.0 };
    let mut best: Vec<u16> = Vec::new();
    let mut best_score = f64::NEG_INFINITY;
    for &a in legal.iter() {
        let nxt = state.play(a as usize);
        let raw = if nxt.is_terminal() {
            let (t, _) = nxt.territory();
            ((t[0] - t[1]) * 10) as f64
        } else {
            estimate(&nxt)
        };
        let score = sign * raw;
        if score > best_score + 1e-9 {
            best.clear();
            best.push(a);
            best_score = score;
        } else if (score - best_score).abs() <= 1e-9 {
            best.push(a);
        }
    }
    best[rng.below(best.len())]
}

impl Runner {
    pub fn new(cfg: Config) -> Runner {
        let count = if cfg.eval_games > 0 { cfg.games.min(cfg.eval_games) } else { cfg.games };
        let games = (0..count).map(|i| Game::new(&cfg, i, cfg.seed.wrapping_mul(1_000_003).wrapping_add(i as u64))).collect();
        Runner { cfg, games, started: count, offsets: vec![0], sides: Vec::new(), finished: Vec::new() }
    }

    /// 모든 판을 다음 평가 요청까지 진행하고, 요청 국면의 입력 평면을 이어 붙여 돌려준다.
    pub fn collect(&mut self) -> Vec<f32> {
        let cfg = &self.cfg;
        let alive: Vec<bool> = self.games.par_iter_mut().map(|g| g.prepare(cfg)).collect();
        self.replace_finished(&alive);
        self.offsets.clear();
        self.offsets.push(0);
        self.sides.clear();
        for g in &self.games {
            self.offsets.push(self.offsets.last().unwrap() + g.pending.len());
            let side = if g.net_to_move() { 0 } else { 1 };
            self.sides.extend(std::iter::repeat_n(side, g.pending.len()));
        }
        let total = *self.offsets.last().unwrap();
        let mut planes = vec![0f32; total * PLANE_SIZE];
        let mut chunks: Vec<&mut [f32]> = Vec::with_capacity(self.games.len());
        let mut rest = planes.as_mut_slice();
        for g in &self.games {
            let (head, tail) = rest.split_at_mut(g.pending.len() * PLANE_SIZE);
            chunks.push(head);
            rest = tail;
        }
        self.games.par_iter().zip(chunks.into_par_iter()).for_each(|(g, chunk)| {
            for (i, (_, leaf)) in g.pending.iter().enumerate() {
                encode(&g.tree.nodes[*leaf as usize].state, &mut chunk[i * PLANE_SIZE..(i + 1) * PLANE_SIZE]);
            }
        });
        planes
    }

    fn replace_finished(&mut self, alive: &[bool]) {
        for (i, &ok) in alive.iter().enumerate() {
            self.finished.append(&mut self.games[i].done);
            if ok {
                continue;
            }
            let more = self.cfg.eval_games == 0 || self.started < self.cfg.eval_games;
            if !more {
                continue;
            }
            let seed = self.cfg.seed.wrapping_mul(1_000_003).wrapping_add(self.started as u64);
            self.games[i] = Game::new(&self.cfg, self.started, seed);
            self.started += 1;
            let cfg = &self.cfg;
            if !self.games[i].prepare(cfg) {
                self.finished.append(&mut self.games[i].done);
            }
        }
        self.games.retain(|g| !g.pending.is_empty());
    }

    /// collect로 보낸 국면의 신경망 출력을 받아 탐색에 반영한다.
    pub fn feed(&mut self, logits: &[f32], values: &[f32], scores: &[f32]) {
        let cfg = &self.cfg;
        let offsets = &self.offsets;
        self.games.par_iter_mut().enumerate().for_each(|(i, g)| {
            let (a, b) = (offsets[i], offsets[i + 1]);
            g.feed(cfg, &logits[a * NUM_ACTIONS..b * NUM_ACTIONS], &values[a..b], &scores[a..b]);
        });
    }

    pub fn take_finished(&mut self) -> Vec<Finished> {
        std::mem::take(&mut self.finished)
    }

    /// 지난 collect의 국면마다 둘 차례인 쪽(0 평가 대상 신경망, 1 상대 신경망).
    pub fn sides(&self) -> &[u8] {
        &self.sides
    }

    pub fn active(&self) -> usize {
        self.games.len()
    }
}
