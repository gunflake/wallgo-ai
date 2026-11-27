//! PUCT 탐색 트리. 값과 점수는 빨강 기준으로 저장하고, 고를 때 둘 차례에 맞춰 부호를 바꾼다.

use crate::engine::{RED, State};

pub const NONE: u32 = u32::MAX;

pub struct Edge {
    pub action: u16,
    pub prior: f32,
    pub n: f32,
    pub w: f32,
    pub child: u32,
}

pub struct Node {
    pub state: State,
    pub terminal: bool,
    pub expanded: bool,
    pub pending: bool,
    pub value: f32,
    pub score: f32,
    pub visits: f32,
    pub edges: Vec<Edge>,
}

impl Node {
    pub fn new(state: State) -> Node {
        let terminal = state.is_terminal();
        Node { state, terminal, expanded: false, pending: false, value: 0.0, score: 0.0, visits: 0.0, edges: Vec::new() }
    }

    pub fn sign(&self) -> f32 {
        if self.state.to_move == RED { 1.0 } else { -1.0 }
    }

    /// 끝난 국면을 정확한 결과로 펼친다.
    pub fn expand_terminal(&mut self) {
        let winner = self.state.winner();
        let (total, _) = self.state.territory();
        self.value = match winner {
            0 => 1.0,
            1 => -1.0,
            _ => 0.0,
        };
        self.score = (total[0] - total[1]) as f32;
        self.expanded = true;
    }

    pub fn expand(&mut self, legal: &[u16], priors: &[f32], value: f32, score: f32) {
        self.value = value;
        self.score = score;
        self.edges = legal
            .iter()
            .zip(priors.iter())
            .map(|(&action, &prior)| Edge { action, prior, n: 0.0, w: 0.0, child: NONE })
            .collect();
        self.expanded = true;
    }

    fn select(&self, c_puct: f32, fpu_reduction: f32) -> usize {
        let sqrt_total = (self.visits + 1.0).sqrt();
        let fpu = self.sign() * self.value - fpu_reduction;
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in self.edges.iter().enumerate() {
            let q = if e.n > 0.0 { e.w / e.n } else { fpu };
            let score = q + c_puct * e.prior * sqrt_total / (1.0 + e.n);
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }
}

pub type Path = Vec<(u32, u32)>;

pub struct Tree {
    pub nodes: Vec<Node>,
    pub c_puct: f32,
    pub fpu_reduction: f32,
}

impl Tree {
    pub fn new(state: State, c_puct: f32, fpu_reduction: f32) -> Tree {
        Tree { nodes: vec![Node::new(state)], c_puct, fpu_reduction }
    }

    pub fn root(&self) -> &Node {
        &self.nodes[0]
    }

    pub fn reset(&mut self, state: State) {
        self.nodes.clear();
        self.nodes.push(Node::new(state));
    }

    /// 가상 손실을 주며 잎까지 내려간다. 평가 중인 잎을 만나면 되돌리고 None.
    pub fn select_leaf(&mut self) -> Option<(Path, u32)> {
        let mut path = Vec::with_capacity(16);
        let mut node = 0u32;
        loop {
            let n = &self.nodes[node as usize];
            if !n.expanded || n.terminal {
                break;
            }
            let idx = n.select(self.c_puct, self.fpu_reduction);
            let child = self.nodes[node as usize].edges[idx].child;
            {
                let n = &mut self.nodes[node as usize];
                n.edges[idx].n += 1.0;
                n.edges[idx].w -= 1.0;
                n.visits += 1.0;
            }
            path.push((node, idx as u32));
            node = if child == NONE { self.add_child(node, idx) } else { child };
        }
        if self.nodes[node as usize].pending {
            self.revert(&path);
            return None;
        }
        Some((path, node))
    }

    fn add_child(&mut self, parent: u32, idx: usize) -> u32 {
        let action = self.nodes[parent as usize].edges[idx].action as usize;
        let state = self.nodes[parent as usize].state.play(action);
        let id = self.nodes.len() as u32;
        self.nodes.push(Node::new(state));
        self.nodes[parent as usize].edges[idx].child = id;
        id
    }

    fn revert(&mut self, path: &Path) {
        for &(node, idx) in path {
            let n = &mut self.nodes[node as usize];
            n.edges[idx as usize].n -= 1.0;
            n.edges[idx as usize].w += 1.0;
            n.visits -= 1.0;
        }
    }

    pub fn backup(&mut self, path: &Path, value: f32) {
        for &(node, idx) in path {
            let n = &mut self.nodes[node as usize];
            let sign = n.sign();
            n.edges[idx as usize].w += 1.0 + sign * value;
        }
    }

    /// 평가가 필요한 잎을 최대 max_leaves개 모은다. 끝난 국면은 바로 반영한다.
    pub fn gather(&mut self, max_leaves: usize, out: &mut Vec<(Path, u32)>) {
        for _ in 0..max_leaves {
            let Some((path, leaf)) = self.select_leaf() else { break };
            if self.nodes[leaf as usize].terminal {
                if !self.nodes[leaf as usize].expanded {
                    self.nodes[leaf as usize].expand_terminal();
                }
                let value = self.nodes[leaf as usize].value;
                self.backup(&path, value);
                continue;
            }
            self.nodes[leaf as usize].pending = true;
            out.push((path, leaf));
        }
    }

    /// 평가된 잎을 펼치고 역전파한다.
    pub fn finish(&mut self, path: &Path, leaf: u32, legal: &[u16], priors: &[f32], value: f32, score: f32) {
        let node = &mut self.nodes[leaf as usize];
        node.pending = false;
        if !node.expanded {
            node.expand(legal, priors, value, score);
        }
        let value = node.value;
        self.backup(path, value);
    }

    /// 수를 두고 그 자식 부분 트리만 남겨 새 뿌리로 삼는다.
    pub fn advance(&mut self, action: u16) {
        let root = &self.nodes[0];
        let child = root.edges.iter().find(|e| e.action == action).map_or(NONE, |e| e.child);
        if child == NONE {
            let state = root.state.play(action as usize);
            self.reset(state);
            return;
        }
        let mut old: Vec<Option<Node>> = std::mem::take(&mut self.nodes).into_iter().map(Some).collect();
        let mut order = vec![child];
        let mut remap = vec![NONE; old.len()];
        remap[child as usize] = 0;
        let mut i = 0;
        while i < order.len() {
            let id = order[i] as usize;
            for e in &old[id].as_ref().unwrap().edges {
                if e.child != NONE {
                    remap[e.child as usize] = order.len() as u32;
                    order.push(e.child);
                }
            }
            i += 1;
        }
        self.nodes = Vec::with_capacity(order.len() * 2);
        for &id in &order {
            let mut node = old[id as usize].take().unwrap();
            for e in node.edges.iter_mut() {
                if e.child != NONE {
                    e.child = remap[e.child as usize];
                }
            }
            self.nodes.push(node);
        }
    }

    /// 방문 수가 가장 많은 자식 번호들.
    pub fn most_visited(&self) -> Vec<usize> {
        let edges = &self.nodes[0].edges;
        let best = edges.iter().map(|e| e.n).fold(f32::NEG_INFINITY, f32::max);
        (0..edges.len()).filter(|&i| edges[i].n == best).collect()
    }

    /// 뿌리 사전확률에 디리클레 잡음을 섞는다.
    pub fn add_noise(&mut self, rng: &mut crate::rng::Rng, epsilon: f32) {
        let root = &mut self.nodes[0];
        let n = root.edges.len();
        if n == 0 {
            return;
        }
        let alpha = (10.0 / n as f64).min(1.0);
        let noise = rng.dirichlet(alpha, n);
        for (e, z) in root.edges.iter_mut().zip(noise) {
            e.prior = (1.0 - epsilon) * e.prior + epsilon * z as f32;
        }
    }
}
