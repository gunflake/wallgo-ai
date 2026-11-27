//! wallgo-ai의 Rust 핵심부: 규칙 엔진, 입력 특징, 묶음 평가 MCTS 자가대국.

mod engine;
mod mcts;
mod rng;
mod selfplay;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use engine::{NUM_ACTIONS, NUM_CELLS, NUM_FEATURES, State, encode, estimate};
use selfplay::{Config, Finished, Runner as CoreRunner};

fn replay_state(four_stone: bool, actions: &[u16]) -> PyResult<State> {
    let mut state = State::initial(four_stone);
    let mut legal = Vec::new();
    for &a in actions {
        state.legal_actions(&mut legal);
        if !legal.contains(&a) {
            return Err(PyValueError::new_err(format!("둘 수 없는 수입니다: {a}")));
        }
        state = state.play(a as usize);
    }
    Ok(state)
}

/// 기보를 따라 둔 뒤 국면 정보(합법 수, 종료 여부, 점수, 승자, 영역, 둘 차례)를 돌려준다.
#[pyfunction]
fn state_info<'py>(py: Python<'py>, four_stone: bool, actions: Vec<u16>) -> PyResult<Bound<'py, PyDict>> {
    let state = replay_state(four_stone, &actions)?;
    let mut legal = Vec::new();
    state.legal_actions(&mut legal);
    let (totals, _) = state.territory();
    let d = PyDict::new(py);
    d.set_item("legal", legal)?;
    d.set_item("terminal", state.is_terminal())?;
    d.set_item("totals", (totals[0], totals[1]))?;
    d.set_item("winner", state.winner())?;
    d.set_item("ownership", state.ownership().to_vec())?;
    d.set_item("to_move", state.to_move)?;
    d.set_item("estimate", estimate(&state))?;
    Ok(d)
}

/// 기보를 따라 둔 국면의 입력 평면 (18, 7, 7).
#[pyfunction]
fn encode_state<'py>(py: Python<'py>, four_stone: bool, actions: Vec<u16>) -> PyResult<Bound<'py, PyAny>> {
    let state = replay_state(four_stone, &actions)?;
    let mut planes = vec![0f32; NUM_FEATURES * NUM_CELLS];
    encode(&state, &mut planes);
    Ok(PyArray1::from_vec(py, planes).reshape([NUM_FEATURES, 7, 7])?.into_any())
}

/// 기보를 따라 둔 국면에서 greedy 기준 AI가 고르는 수.
#[pyfunction]
fn greedy_move(four_stone: bool, actions: Vec<u16>, seed: u64) -> PyResult<u16> {
    let state = replay_state(four_stone, &actions)?;
    let mut legal = Vec::new();
    Ok(selfplay::greedy_action(&state, &mut rng::Rng::new(seed), &mut legal))
}

fn finished_dict<'py>(py: Python<'py>, f: Finished) -> PyResult<Bound<'py, PyDict>> {
    let n = f.players.len();
    let d = PyDict::new(py);
    d.set_item("four_stone", f.four_stone)?;
    d.set_item("actions", f.actions)?;
    d.set_item("winner", f.winner)?;
    d.set_item("totals", (f.totals[0], f.totals[1]))?;
    d.set_item("ownership", PyArray1::from_vec(py, f.ownership.to_vec()))?;
    d.set_item("planes", PyArray1::from_vec(py, f.planes).reshape([n, NUM_FEATURES, 7, 7])?)?;
    d.set_item("players", PyArray1::from_vec(py, f.players))?;
    d.set_item("policy_actions", PyArray1::from_vec(py, f.policy_actions))?;
    d.set_item("policy_probs", PyArray1::from_vec(py, f.policy_probs))?;
    d.set_item("offsets", PyArray1::from_vec(py, f.offsets))?;
    d.set_item("net_color", f.net_color)?;
    Ok(d)
}

/// 여러 판을 동시에 두는 실행기. collect → (신경망) → feed를 되풀이하고 take_finished로 끝난 판을 받는다.
#[pyclass]
struct Runner {
    inner: CoreRunner,
}

#[pymethods]
impl Runner {
    #[new]
    #[pyo3(signature = (games=512, sims=100, leaves=4, temperature_plies=10, empty_ratio=0.3, c_puct=1.5, fpu_reduction=0.2, noise=0.25, seed=0, eval_games=0, opening_random=0, versus_net=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        games: usize,
        sims: usize,
        leaves: usize,
        temperature_plies: usize,
        empty_ratio: f64,
        c_puct: f32,
        fpu_reduction: f32,
        noise: f32,
        seed: u64,
        eval_games: usize,
        opening_random: usize,
        versus_net: bool,
    ) -> Runner {
        let cfg = Config { games, sims, leaves, temperature_plies, empty_ratio, c_puct, fpu_reduction, noise, seed, eval_games, opening_random, versus_net };
        Runner { inner: CoreRunner::new(cfg) }
    }

    /// 평가할 국면의 입력 평면 (N, 18, 7, 7). N이 0이면 모든 판이 끝났다.
    fn collect<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let planes = py.detach(|| self.inner.collect());
        let n = planes.len() / (NUM_FEATURES * NUM_CELLS);
        Ok(PyArray1::from_vec(py, planes).reshape([n, NUM_FEATURES, 7, 7])?.into_any())
    }

    /// 정책 로짓 (N, 2597), 둘 차례 기준 값 (N,)과 점수 차 (N,)를 반영한다.
    fn feed(&mut self, py: Python<'_>, logits: PyReadonlyArray2<'_, f32>, values: PyReadonlyArray1<'_, f32>, scores: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
        if logits.shape()[1] != NUM_ACTIONS {
            return Err(PyValueError::new_err("로짓 열 수가 수 번호 개수와 다릅니다"));
        }
        let (l, v, s) = (logits.as_slice()?, values.as_slice()?, scores.as_slice()?);
        py.detach(|| self.inner.feed(l, v, s));
        Ok(())
    }

    /// 지난번 이후 끝난 판 목록.
    fn take_finished<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner.take_finished().into_iter().map(|f| finished_dict(py, f)).collect()
    }

    /// 지난 collect의 국면마다 둘 차례인 쪽. versus_net 평가 대국에서 0은 평가 대상, 1은 상대 신경망이다.
    fn sides<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_slice(py, self.inner.sides())
    }

    #[getter]
    fn active(&self) -> usize {
        self.inner.active()
    }
}

#[pymodule]
fn wallgo_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(state_info, m)?)?;
    m.add_function(wrap_pyfunction!(encode_state, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_move, m)?)?;
    m.add_class::<Runner>()?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    Ok(())
}
