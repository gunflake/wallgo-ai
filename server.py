"""기보 분석 웹 서버. 실행: uv run python server.py [--run main] [--port 8000]"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wallgo.analysis import Analyzer, state_json
from wallgo.engine import EMPTY, FOUR_STONE, action_to_str, parse_action, parse_record, replay

ROOT = Path(__file__).parent
WEB = ROOT / "web"


class GameRequest(BaseModel):
    mode: str = FOUR_STONE
    moves: list[str] = Field(default_factory=list)
    simulations: int = Field(400, ge=1, le=20000)


class RecordText(BaseModel):
    text: str


def parse_moves(req: GameRequest) -> tuple[str, list[int]]:
    """요청의 모드와 수 목록을 검사해서 수 번호로 바꾼다."""
    mode = EMPTY if req.mode == EMPTY else FOUR_STONE
    try:
        actions = [parse_action(m) for m in req.moves]
        replay(mode, actions)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return mode, actions


def create_app(analyzer: Analyzer) -> FastAPI:
    app = FastAPI(title="wallgo-ai")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/info")
    def info():
        analyzer.refresh()
        return analyzer.info

    @app.post("/api/state")
    def state(req: GameRequest):
        mode, actions = parse_moves(req)
        return state_json(replay(mode, actions)[-1])

    @app.post("/api/analyze")
    def analyze(req: GameRequest):
        mode, actions = parse_moves(req)
        return analyzer.analyze_position(mode, actions, req.simulations)

    @app.post("/api/analyze-game")
    def analyze_game(req: GameRequest):
        mode, actions = parse_moves(req)
        return analyzer.analyze_game(mode, actions, req.simulations)

    @app.post("/api/parse")
    def parse(body: RecordText):
        try:
            mode, actions = parse_record(body.text)
            replay(mode, actions)
        except (ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=f"기보를 읽지 못했습니다: {exc}") from exc
        return {"mode": mode, "moves": [action_to_str(a) for a in actions]}

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="main", help="runs/<이름>/latest.pt를 쓴다")
    p.add_argument("--checkpoint", help="체크포인트 파일을 직접 지정한다")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device")
    args = p.parse_args()
    checkpoint = Path(args.checkpoint) if args.checkpoint else ROOT / "runs" / args.run / "latest.pt"
    analyzer = Analyzer(checkpoint, args.device)
    print(f"분석 엔진: {analyzer.info}")
    uvicorn.run(create_app(analyzer), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
