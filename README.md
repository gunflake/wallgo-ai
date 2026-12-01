# wallgo-ai

벽바둑(Wall Go, 데블스플랜2)을 AlphaZero 방식으로 학습해서 **기보를 분석**하는 프로그램입니다.
KataGo 분석 화면처럼 국면마다 승률, 예상 점수 차, 후보 수와 예상 진행, 영역 예측을 보여 주고,
기보 전체를 분석해 승률 그래프와 실수·악수를 표시합니다.

규칙과 설계는 [PLAN.md](PLAN.md)에 있습니다.

## 설치

```bash
uv sync
```

자가대국 핵심부는 Rust 확장(`rust/`)이라 Rust 툴체인(`cargo`)이 필요합니다. `uv sync`가 maturin으로 빌드해서 설치합니다.
`rust/` 코드를 고친 뒤에는 `uv sync --reinstall-package wallgo-core`로 다시 빌드합니다.

## 실행

분석 화면 (가장 최근 체크포인트 `runs/main/latest.pt`를 쓰고, 학습 중 새로 저장되면 자동으로 다시 읽습니다):

```bash
uv run python server.py
```

브라우저에서 <http://localhost:8000>을 엽니다. 체크포인트가 없으면 휴리스틱 엔진으로 분석합니다.
학습한 모델은 [Releases](https://github.com/gunflake/wallgo-ai/releases)에서 받아 `--checkpoint 파일경로`로 지정할 수 있습니다.

같은 화면의 **AI와 대결**에서 시작 방식, 내 색, AI 탐색 횟수를 고르고 대결을 시작하면 AI가 자동으로 응수합니다.
대국 중에는 승률과 후보 수를 숨기고, 끝나면 기보 전체 분석으로 복기할 수 있습니다. 무르기는 내 직전 수까지 되돌립니다.
내 차례마다 60초 안에 둬야 하고, 시간이 지나면 둘 수 있는 수 중 하나를 무작위로 대신 둡니다(말을 골라 두었으면 그 말의 수 중에서 고릅니다).
휴대폰처럼 좁은 화면에서는 대결 카드가 판 위로 올라오고, 도착 칸 안에서 변 쪽을 눌러도 벽을 세울 수 있습니다.

학습 (중간에 멈춰도 같은 명령으로 이어서 학습합니다):

```bash
uv run python train.py --run main --hours 4
```

- 진행 로그: `runs/main/train.out`, 반복별 기록: `runs/main/log.jsonl`
- 자가대국은 Rust 실행기가 1024판을 동시에 두고, 추론은 MPS에서 fp16으로 합니다(`--games`, `--fp32-inference`).
- 반복 1번 = 자가대국 2000판(수마다 탐색 200회) + 학습 500스텝(배치 1024)입니다(WallZero 논문 설정).
- 반복마다 3반복 전 체크포인트와 100판을 두고 승점과 Elo 차를 로그에 남깁니다.
- 반복마다 `runs/main/model_XXXXX.pt`로 따로 저장합니다.

체크포인트 리그전 (반복 번호를 여러 개 주면 모든 쌍을 붙이고 Elo를 계산합니다, `0`은 latest):

```bash
uv run python league.py --iters 100 150 200 0 --games 100 --sims 200
```

테스트:

```bash
uv run pytest
```

## 화면 사용법

- 배치 단계: 빈 칸을 누르면 말을 놓습니다.
- 이동 단계: 내 말 → 도착 칸(제자리면 같은 말을 한 번 더) → 주황색 변 중 벽을 세울 곳을 누릅니다.
- 후보 수는 움직일 돌에 순위 번호와 점선 고리, 도착 칸까지 화살표, 벽 자리에 순위와 승률로 표시합니다.
- 직전 수는 출발 칸의 점선 원과 노란 화살표로 어느 돌이 어디서 왔는지 보여 줍니다.
- 후보 수 표의 행에 마우스를 올리면 판 위에 그 수와 예상 진행이 표시되고, 누르면 그 수를 둡니다.
- ←/→, Home/End로 기보를 오갑니다. 앞 수로 돌아가서 다른 수를 두면 그 뒤 기보는 지워집니다.
- 기보 표기: 배치 `B2`, 이동 `B2-B4/U`(도착 칸의 U·R·D·L 변에 벽), 제자리 `B2/R`. 열 A~G, 아래 행이 1입니다.

## 구조

| 파일 | 역할 |
| --- | --- |
| `wallgo/engine.py` | 규칙 엔진, 수 번호(2597개), 대칭 변환, 기보 표기 |
| `wallgo/mcts.py` | 평가 함수와 분리된 PUCT 탐색(가상 손실로 잎 노드를 묶어 평가) |
| `wallgo/heuristic.py` | 보로노이 방식 기준 평가 함수, greedy 상대 |
| `wallgo/players.py` | 대국용 플레이어와 대국장 |
| `wallgo/features.py` | 신경망 입력 평면 18장 |
| `wallgo/net.py` | ResNet(정책·승무패·점수·영역 머리) |
| `wallgo/selfplay.py` | Rust 실행기와 신경망 추론을 잇는 자가대국, 신경망끼리·greedy 평가 대국 |
| `rust/src/engine.rs` | Python 엔진과 같은 규칙 엔진, 입력 특징 |
| `rust/src/mcts.rs`, `rust/src/selfplay.rs` | 묶음 평가 MCTS, 여러 판 동시 실행기(rayon 병렬) |
| `rust/src/lib.rs` | Python 연결(PyO3): `Runner`, 동일성 확인용 함수 |
| `wallgo/analysis.py` | 국면 분석, 기보 전체 분석 |
| `train.py` | 학습 루프 |
| `league.py` | 체크포인트끼리 리그전, Elo 계산 |
| `server.py`, `web/` | 분석 웹 화면 |
