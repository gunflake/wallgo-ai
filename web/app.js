"use strict";

const SIZE = 7;
const CELL = 72;
const MARGIN = 36;
const BOARD_PX = MARGIN * 2 + SIZE * CELL;
const TURN_SECONDS = 60;
const DIRS = { U: [-1, 0], R: [0, 1], D: [1, 0], L: [0, -1] };
const SVG_NS = "http://www.w3.org/2000/svg";
const COLOR = { red: "#d9363e", blue: "#2f5fd0" };
const NAME = { red: "빨강", blue: "파랑" };

const game = { mode: "4stone", moves: [], ply: 0 };
const view = {
  state: null,
  analysis: null,
  analysisPly: -1,
  selection: null,
  hoverCandidate: null,
  graph: {},
  annotations: {},
  requestId: 0,
  timer: null,
};
const play = { active: false, human: "red", sims: 1600, token: 0, clock: null, clockPly: -1, deadline: 0, legal: [], notice: "" };

const $ = (id) => document.getElementById(id);

function cellRC(name) {
  return [SIZE - Number(name.slice(1)), name.charCodeAt(0) - 65];
}

function cellName(r, c) {
  return String.fromCharCode(65 + c) + (SIZE - r);
}

function cellXY(name) {
  const [r, c] = cellRC(name);
  return [MARGIN + c * CELL, MARGIN + r * CELL];
}

function cellCenter(name) {
  const [x, y] = cellXY(name);
  return [x + CELL / 2, y + CELL / 2];
}

function parseMove(text) {
  if (!text.includes("/")) return { kind: "setup", dst: text };
  const [move, dir] = text.split("/");
  const [src, dst] = move.includes("-") ? move.split("-") : [move, move];
  return { kind: "move", src, dst, dir };
}

function edgeOf(cell, dir) {
  const [r, c] = cellRC(cell);
  const x = MARGIN + c * CELL;
  const y = MARGIN + r * CELL;
  if (dir === "U") return [x, y, x + CELL, y];
  if (dir === "D") return [x, y + CELL, x + CELL, y + CELL];
  if (dir === "L") return [x, y, x, y + CELL];
  return [x + CELL, y, x + CELL, y + CELL];
}

function wallSegment(a, b) {
  const [ra, ca] = cellRC(a);
  const [rb, cb] = cellRC(b);
  if (ra === rb) return edgeOf(cb > ca ? a : b, "R");
  return edgeOf(rb > ra ? a : b, "D");
}

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

async function api(path, body) {
  const res = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function currentMoves() {
  return game.moves.slice(0, game.ply);
}

async function refresh() {
  view.selection = null;
  view.hoverCandidate = null;
  const ply = game.ply;
  const state = await api("/api/state", { mode: game.mode, moves: currentMoves() });
  if (ply !== game.ply) return;
  view.state = state;
  if (view.analysisPly !== ply) view.analysis = null;
  renderAll();
  if (play.active) onPlayTurn();
  else if ($("auto-analyze").checked) scheduleAnalysis(150);
}

function scheduleAnalysis(delay) {
  clearTimeout(view.timer);
  view.timer = setTimeout(runAnalysis, delay);
}

async function runAnalysis() {
  if (!view.state || play.active) return;
  const id = ++view.requestId;
  const ply = game.ply;
  const simulations = Number($("sims").value);
  $("analysis-state").textContent = `분석 중… (탐색 ${simulations})`;
  try {
    const result = await api("/api/analyze", { mode: game.mode, moves: currentMoves(), simulations });
    if (id !== view.requestId || ply !== game.ply || play.active) return;
    view.analysis = result;
    view.analysisPly = ply;
    view.graph[ply] = { ply, redWinrate: result.redWinrate, redScore: result.redScore, toMove: result.state.toMove, source: "position" };
    $("analysis-state").textContent = `탐색 ${simulations}회`;
    renderAll();
  } catch (err) {
    if (id === view.requestId) $("analysis-state").textContent = `분석 실패: ${err.message}`;
  }
}

function playMove(move) {
  stopClock();
  game.moves = game.moves.slice(0, game.ply);
  game.moves.push(move);
  game.ply = game.moves.length;
  for (const key of Object.keys(view.graph)) if (Number(key) >= game.ply) delete view.graph[key];
  for (const key of Object.keys(view.annotations)) if (Number(key) >= game.ply) delete view.annotations[key];
  view.analysisPly = -1;
  refresh();
}

function goTo(ply) {
  game.ply = Math.max(0, Math.min(game.moves.length, ply));
  refresh();
}

function renderAll() {
  renderStatus();
  renderBoard();
  renderEval();
  renderCandidates();
  renderChart();
  renderMoves();
}

function renderStatus() {
  const s = view.state;
  if (!s) return;
  const dot = $("turn-dot");
  if (s.terminal) {
    dot.className = `dot ${s.winner || ""}`;
    $("turn-text").textContent = s.winner ? `${NAME[s.winner]} 승리` : "무승부";
  } else {
    dot.className = `dot ${s.toMove}`;
    $("turn-text").textContent = `${NAME[s.toMove]} 차례`;
  }
  const setupTotal = game.mode === "4stone" ? 4 : 8;
  const placed = s.red.length + s.blue.length - (game.mode === "4stone" ? 4 : 0);
  $("phase-text").textContent = s.terminal ? "대국 끝" : s.inSetup ? `배치 단계 ${placed}/${setupTotal}` : `이동 단계 · 벽 ${s.wallCount}개`;
  $("score-text").textContent = `확정 영역 빨강 ${s.scores.red} : ${s.scores.blue} 파랑`;
  $("ply-text").textContent = `${game.ply} / ${game.moves.length}수`;
  const help = s.terminal
    ? "모든 영역이 한 사람의 말만 품고 있어 대국이 끝났습니다."
    : s.inSetup
      ? "빈 칸을 눌러 말을 놓으세요."
      : view.selection?.dst
        ? "벽을 세울 변을 누르세요. 칸 안에서 변 쪽을 눌러도 됩니다."
        : view.selection
          ? "도착 칸을 누르세요(제자리면 같은 말을 다시 누름)."
          : `${NAME[s.toMove]} 말을 눌러 움직이세요.`;
  $("help-text").textContent = help;
}

function legalMoves() {
  return (view.state?.legal || []).map(parseMove);
}

function renderBoard() {
  const svg = $("board");
  svg.replaceChildren();
  const s = view.state;
  if (!s) return;
  const showOwn = $("show-ownership").checked;
  const own = view.analysis?.ownership;

  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const idx = r * SIZE + c;
      const owner = s.regionOwner[idx];
      el("rect", { x: MARGIN + c * CELL, y: MARGIN + r * CELL, width: CELL, height: CELL, fill: "var(--board)" }, svg);
      let tint = null;
      if (owner === "red" || owner === "blue") tint = { color: COLOR[owner], alpha: 0.34 };
      else if (showOwn && own && owner === "mixed") {
        const v = own[idx];
        if (Math.abs(v) > 0.05) tint = { color: v > 0 ? COLOR.red : COLOR.blue, alpha: Math.min(0.28, Math.abs(v) * 0.28) };
      }
      if (tint) el("rect", { x: MARGIN + c * CELL, y: MARGIN + r * CELL, width: CELL, height: CELL, fill: tint.color, "fill-opacity": tint.alpha }, svg);
    }
  }
  for (let i = 0; i <= SIZE; i++) {
    const p = MARGIN + i * CELL;
    el("line", { x1: MARGIN, y1: p, x2: MARGIN + SIZE * CELL, y2: p, stroke: "var(--board-line)", "stroke-width": 1 }, svg);
    el("line", { x1: p, y1: MARGIN, x2: p, y2: MARGIN + SIZE * CELL, stroke: "var(--board-line)", "stroke-width": 1 }, svg);
  }
  el("rect", { x: MARGIN, y: MARGIN, width: SIZE * CELL, height: SIZE * CELL, fill: "none", stroke: "var(--wall)", "stroke-width": 4, rx: 3 }, svg);
  for (let i = 0; i < SIZE; i++) {
    const t1 = el("text", { x: MARGIN + i * CELL + CELL / 2, y: MARGIN - 12, "text-anchor": "middle", "font-size": 13, fill: "var(--text-muted)" }, svg);
    t1.textContent = String.fromCharCode(65 + i);
    const t2 = el("text", { x: MARGIN - 16, y: MARGIN + i * CELL + CELL / 2 + 5, "text-anchor": "middle", "font-size": 13, fill: "var(--text-muted)" }, svg);
    t2.textContent = SIZE - i;
  }

  const last = game.ply > 0 ? parseMove(game.moves[game.ply - 1]) : null;
  for (const [a, b] of s.walls) {
    const [x1, y1, x2, y2] = wallSegment(a, b);
    el("line", { x1, y1, x2, y2, stroke: "var(--wall)", "stroke-width": 8, "stroke-linecap": "round" }, svg);
  }
  if (last && last.kind === "move") {
    const [x1, y1, x2, y2] = edgeOf(last.dst, last.dir);
    el("line", { x1, y1, x2, y2, stroke: "#f2c14e", "stroke-width": 3, "stroke-linecap": "round" }, svg);
  }

  for (const color of ["red", "blue"]) {
    for (const name of s[color]) drawStone(svg, name, color, last);
  }
  if (last && last.kind === "move" && last.src !== last.dst) {
    const [gx, gy] = cellCenter(last.src);
    el("circle", { cx: gx, cy: gy, r: 20, fill: "none", stroke: "#a39d8e", "stroke-width": 2, "stroke-dasharray": "4 4" }, svg);
    drawArrow(svg, last.src, last.dst, "#d4a72c", 3, 0.9, 27);
  }

  drawSourceMarks(svg, drawCandidates(svg));
  const hovered = candidateList()[view.hoverCandidate];
  if (hovered) drawPV(svg, hovered);
  drawSelection(svg);
  drawHitAreas(svg);
}

function drawStone(svg, name, color, last) {
  const [cx, cy] = cellCenter(name);
  const g = el("g", { "data-cell": name }, svg);
  el("circle", { cx, cy: cy + 2, r: 24, fill: "rgba(0,0,0,.18)" }, g);
  el("circle", { cx, cy, r: 24, fill: COLOR[color], stroke: "#fff", "stroke-width": 2 }, g);
  if (last && last.dst === name) el("circle", { cx, cy, r: 7, fill: "#fff", "fill-opacity": 0.9 }, g);
}

function candidateList() {
  if (!view.analysis || view.analysisPly !== game.ply) return [];
  return view.analysis.candidates.slice(0, 5);
}

function drawArrow(svg, src, dst, color, width, opacity, tipGap = 6) {
  if (src === dst) return;
  const [sx, sy] = cellCenter(src);
  const [dx, dy] = cellCenter(dst);
  const len = Math.hypot(dx - sx, dy - sy);
  const ux = (dx - sx) / len;
  const uy = (dy - sy) / len;
  const tipX = dx - ux * tipGap;
  const tipY = dy - uy * tipGap;
  const baseX = tipX - ux * 13;
  const baseY = tipY - uy * 13;
  el("line", { x1: sx + ux * 25, y1: sy + uy * 25, x2: baseX, y2: baseY, stroke: color, "stroke-width": width, "stroke-linecap": "round", "stroke-opacity": opacity }, svg);
  el("polygon", { points: `${tipX},${tipY} ${baseX - uy * 8},${baseY + ux * 8} ${baseX + uy * 8},${baseY - ux * 8}`, fill: color, "fill-opacity": opacity }, svg);
}

function rankColor(rank) {
  return rank === 0 ? "var(--accent)" : "#6b6960";
}

function drawCandidates(svg) {
  const cands = candidateList();
  const hover = view.hoverCandidate;
  const shown = hover !== null ? [cands[hover]].filter(Boolean) : cands;
  const usedEdges = {};
  const sources = {};
  [...shown].reverse().forEach((cand) => {
    const rank = cands.indexOf(cand);
    const mv = parseMove(cand.move);
    if (mv.kind !== "move") return;
    drawArrow(svg, mv.src, mv.dst, rankColor(rank), rank === 0 ? 4 : 3, rank === 0 || hover !== null ? 0.9 : 0.5);
  });
  shown.forEach((cand) => {
    const rank = cands.indexOf(cand);
    const mv = parseMove(cand.move);
    const color = rankColor(rank);
    if (mv.kind === "setup") {
      const [x, y] = cellXY(mv.dst);
      el("circle", { cx: x + CELL / 2, cy: y + CELL / 2, r: 20, fill: "none", stroke: color, "stroke-width": 3, "stroke-dasharray": "5 4" }, svg);
      badge(svg, x + CELL / 2, y + CELL / 2, rank, cand, color);
      return;
    }
    (sources[mv.src] = sources[mv.src] || []).push(rank);
    const [x1, y1, x2, y2] = edgeOf(mv.dst, mv.dir);
    el("line", { x1, y1, x2, y2, stroke: color, "stroke-width": 7, "stroke-linecap": "round", "stroke-opacity": 0.55 }, svg);
    const key = `${x1},${y1},${x2},${y2}`;
    const offset = (usedEdges[key] = (usedEdges[key] || 0) + 1) - 1;
    const [cx, cy] = cellXY(mv.dst);
    const mx = (x1 + x2) / 2 * 0.9 + (cx + CELL / 2) * 0.1 + offset * 24;
    const my = (y1 + y2) / 2 * 0.9 + (cy + CELL / 2) * 0.1;
    badge(svg, mx, my, rank, cand, color);
  });
  return sources;
}

function drawSourceMarks(svg, sources) {
  for (const [src, ranks] of Object.entries(sources)) {
    const [cx, cy] = cellCenter(src);
    const ordered = [...new Set(ranks)].sort((a, b) => a - b);
    el("circle", { cx, cy, r: 29, fill: "none", stroke: rankColor(ordered[0]), "stroke-width": 3, "stroke-dasharray": "6 4" }, svg);
    ordered.forEach((rank, i) => {
      const bx = cx - 22 + i * 17;
      const by = cy - 24;
      el("circle", { cx: bx, cy: by, r: 9, fill: rankColor(rank), stroke: "#fff", "stroke-width": 2 }, svg);
      const t = el("text", { x: bx, y: by + 4, "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: "#fff" }, svg);
      t.textContent = rank + 1;
    });
  }
}

function badge(svg, x, y, rank, cand, color) {
  el("circle", { cx: x, cy: y, r: 11, fill: color, stroke: "#fff", "stroke-width": 2 }, svg);
  const t = el("text", { x, y: y + 4, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: "#fff" }, svg);
  t.textContent = rank + 1;
  const w = el("text", { x: x + 13, y: y - 9, "text-anchor": "start", "font-size": 11, "font-weight": 700, fill: "var(--text-primary)", stroke: "var(--board)", "stroke-width": 3, "paint-order": "stroke" }, svg);
  w.textContent = `${Math.round(cand.winrate * 100)}%`;
}

function drawPV(svg, cand) {
  cand.pv.slice(1, 6).forEach((text, i) => {
    const mv = parseMove(text);
    if (mv.kind !== "move") return;
    const [x1, y1, x2, y2] = edgeOf(mv.dst, mv.dir);
    el("line", { x1, y1, x2, y2, stroke: "#9a978d", "stroke-width": 5, "stroke-linecap": "round", "stroke-opacity": 0.6, "stroke-dasharray": "4 4" }, svg);
    const [cx, cy] = cellXY(mv.dst);
    const t = el("text", { x: cx + CELL - 10, y: cy + 16, "text-anchor": "end", "font-size": 11, fill: "#6b6960", "font-weight": 700 }, svg);
    t.textContent = `+${i + 1}`;
  });
}

function drawSelection(svg) {
  const sel = view.selection;
  if (!sel) return;
  const moves = legalMoves().filter((m) => m.kind === "move" && m.src === sel.src);
  const [sx, sy] = cellXY(sel.src);
  el("circle", { cx: sx + CELL / 2, cy: sy + CELL / 2, r: 30, fill: "none", stroke: "#f2c14e", "stroke-width": 4 }, svg);
  if (!sel.dst) {
    const dsts = [...new Set(moves.map((m) => m.dst))];
    for (const d of dsts) {
      if (d === sel.src) continue;
      const [x, y] = cellXY(d);
      el("circle", { cx: x + CELL / 2, cy: y + CELL / 2, r: 9, fill: "#f2c14e", "fill-opacity": 0.85 }, svg);
    }
    return;
  }
  const [dx, dy] = cellXY(sel.dst);
  el("rect", { x: dx + 4, y: dy + 4, width: CELL - 8, height: CELL - 8, rx: 8, fill: "#f2c14e", "fill-opacity": 0.25 }, svg);
}

function drawHitAreas(svg) {
  const s = view.state;
  if (s.terminal) return;
  const layer = el("g", {}, svg);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const name = cellName(r, c);
      const hit = el("rect", { x: MARGIN + c * CELL, y: MARGIN + r * CELL, width: CELL, height: CELL, fill: "transparent", style: "cursor:pointer" }, layer);
      hit.addEventListener("click", () => onCellClick(name));
    }
  }
  const sel = view.selection;
  if (!sel?.dst) return;
  const options = legalMoves().filter((m) => m.kind === "move" && m.src === sel.src && m.dst === sel.dst);
  const [dx, dy] = cellXY(sel.dst);
  const cellHit = el("rect", { x: dx, y: dy, width: CELL, height: CELL, fill: "transparent", style: "cursor:pointer" }, layer);
  cellHit.addEventListener("click", (ev) => {
    ev.stopPropagation();
    playMove(moveText(nearestWall(options, boardPoint(ev))));
  });
  for (const opt of options) {
    const [x1, y1, x2, y2] = edgeOf(opt.dst, opt.dir);
    el("line", { x1, y1, x2, y2, stroke: "#f2a516", "stroke-width": 9, "stroke-linecap": "round", "stroke-opacity": 0.9 }, layer);
    const hit = el("line", { x1, y1, x2, y2, stroke: "transparent", "stroke-width": 36, style: "cursor:pointer" }, layer);
    hit.addEventListener("click", (ev) => {
      ev.stopPropagation();
      playMove(moveText(opt));
    });
  }
}

function moveText(mv) {
  return mv.src === mv.dst ? `${mv.src}/${mv.dir}` : `${mv.src}-${mv.dst}/${mv.dir}`;
}

function boardPoint(ev) {
  const rect = $("board").getBoundingClientRect();
  return [((ev.clientX - rect.left) / rect.width) * BOARD_PX, ((ev.clientY - rect.top) / rect.height) * BOARD_PX];
}

function nearestWall(options, [px, py]) {
  const dist = (opt) => {
    const [x1, y1, x2, y2] = edgeOf(opt.dst, opt.dir);
    return Math.hypot((x1 + x2) / 2 - px, (y1 + y2) / 2 - py);
  };
  return options.reduce((best, opt) => (dist(opt) < dist(best) ? opt : best));
}

function onCellClick(name) {
  const s = view.state;
  if (play.active && (s.toMove !== play.human || game.ply !== game.moves.length)) return;
  const moves = legalMoves();
  if (s.inSetup) {
    if (moves.some((m) => m.dst === name)) playMove(name);
    return;
  }
  const mine = s[s.toMove].includes(name);
  const sel = view.selection;
  if (sel && !sel.dst && moves.some((m) => m.src === sel.src && m.dst === name)) {
    view.selection = { src: sel.src, dst: name };
  } else if (mine && moves.some((m) => m.src === name)) {
    view.selection = sel && sel.src === name && !sel.dst ? { src: name, dst: name } : { src: name };
  } else {
    view.selection = null;
  }
  renderStatus();
  renderBoard();
}

function pct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function renderEval() {
  const a = view.analysis && view.analysisPly === game.ply ? view.analysis : null;
  const red = a ? a.redWinrate : 0.5;
  $("winbar-red").style.flexBasis = `${red * 100}%`;
  $("winbar-blue").style.flexBasis = `${(1 - red) * 100}%`;
  $("win-red").textContent = a ? `빨강 ${pct(red)}` : "";
  $("win-blue").textContent = a ? `${pct(1 - red)} 파랑` : "";
  if (!a) {
    $("score-lead").textContent = "";
    return;
  }
  const lead = a.redScore;
  $("score-lead").textContent = Math.abs(lead) < 0.5 ? "예상 점수: 비슷함" : `예상 점수: ${lead > 0 ? "빨강" : "파랑"} +${Math.abs(lead).toFixed(1)}칸`;
}

function renderCandidates() {
  const body = $("cand-body");
  body.replaceChildren();
  const a = view.analysis && view.analysisPly === game.ply ? view.analysis : null;
  if (!a) {
    body.innerHTML = `<tr><td colspan="6" class="muted">${view.state?.terminal ? "대국이 끝났습니다." : "분석 결과가 없습니다."}</td></tr>`;
    return;
  }
  a.candidates.forEach((c, i) => {
    const tr = document.createElement("tr");
    const lead = c.score >= 0 ? `+${c.score.toFixed(1)}` : c.score.toFixed(1);
    tr.innerHTML = `<td><span class="rank ${i === 0 ? "best" : ""}">${i + 1}</span></td><td><b>${c.move}</b></td><td>${pct(c.winrate)}</td><td>${lead}</td><td>${c.visits}</td><td class="pv">${c.pv.slice(1, 6).join(" → ")}</td>`;
    if (i < 5) {
      tr.addEventListener("mouseenter", () => { view.hoverCandidate = i; renderBoard(); });
      tr.addEventListener("mouseleave", () => { view.hoverCandidate = null; renderBoard(); });
    }
    tr.addEventListener("click", () => playMove(c.move));
    body.appendChild(tr);
  });
}

function renderChart() {
  const svg = $("chart");
  svg.replaceChildren();
  const W = 560, H = 180, L = 36, R = 10, T = 10, B = 24;
  const n = Math.max(game.moves.length, 1);
  const x = (ply) => L + (ply / n) * (W - L - R);
  const y = (wr) => T + (1 - wr) * (H - T - B);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: L, y1: y(v), x2: W - R, y2: y(v), stroke: v === 0.5 ? "#bdbab1" : "#ebe9e4", "stroke-width": 1, "stroke-dasharray": v === 0.5 ? "4 4" : "" }, svg);
    const t = el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end", "font-size": 10, fill: "var(--text-muted)" }, svg);
    t.textContent = `${v * 100}%`;
  }
  const label = el("text", { x: W - R, y: H - 6, "text-anchor": "end", "font-size": 10, fill: "var(--text-muted)" }, svg);
  label.textContent = `${game.moves.length}수`;
  const points = Object.values(view.graph).filter((p) => p.ply <= game.moves.length).sort((a, b) => a.ply - b.ply);
  if (points.length) {
    const d = points.map((p, i) => `${i ? "L" : "M"}${x(p.ply)},${y(p.redWinrate)}`).join("");
    const base = y(0.5);
    const area = `M${x(points[0].ply)},${base}` + points.map((p) => `L${x(p.ply)},${y(p.redWinrate)}`).join("") + `L${x(points[points.length - 1].ply)},${base}Z`;
    const defs = el("defs", {}, svg);
    const clipTop = el("clipPath", { id: "clip-top" }, defs);
    el("rect", { x: 0, y: 0, width: W, height: base }, clipTop);
    const clipBottom = el("clipPath", { id: "clip-bottom" }, defs);
    el("rect", { x: 0, y: base, width: W, height: H - base }, clipBottom);
    el("path", { d: area, fill: COLOR.red, "fill-opacity": 0.18, "clip-path": "url(#clip-top)" }, svg);
    el("path", { d: area, fill: COLOR.blue, "fill-opacity": 0.18, "clip-path": "url(#clip-bottom)" }, svg);
    el("path", { d, fill: "none", stroke: "var(--text-primary)", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    for (const [ply, ann] of Object.entries(view.annotations)) {
      const p = view.graph[ply];
      if (!p || !ann.label) continue;
      el("circle", { cx: x(p.ply), cy: y(p.redWinrate), r: ann.label === "blunder" ? 5.5 : 4, fill: ann.label === "blunder" ? COLOR.red : "#fff", stroke: "var(--text-primary)", "stroke-width": 2 }, svg);
    }
  }
  el("line", { x1: x(game.ply), y1: T, x2: x(game.ply), y2: H - B, stroke: "#f2a516", "stroke-width": 2 }, svg);

  const cross = el("line", { x1: 0, y1: T, x2: 0, y2: H - B, stroke: "#8a8881", "stroke-width": 1, visibility: "hidden" }, svg);
  const hit = el("rect", { x: L, y: 0, width: W - L - R, height: H, fill: "transparent", style: "cursor:pointer" }, svg);
  const tip = $("chart-tip");
  const plyAt = (ev) => {
    const rect = svg.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * W;
    return Math.max(0, Math.min(game.moves.length, Math.round(((px - L) / (W - L - R)) * n)));
  };
  hit.addEventListener("mousemove", (ev) => {
    const ply = plyAt(ev);
    cross.setAttribute("x1", x(ply));
    cross.setAttribute("x2", x(ply));
    cross.setAttribute("visibility", "visible");
    const p = view.graph[ply];
    const mv = ply > 0 ? game.moves[ply - 1] : "시작";
    const ann = view.annotations[ply];
    const mark = ann?.label === "blunder" ? " · 악수" : ann?.label === "mistake" ? " · 실수" : "";
    tip.textContent = p ? `${ply}수 ${mv} · 빨강 승률 ${pct(p.redWinrate)}${mark}` : `${ply}수 ${mv} · 분석 전`;
    const rect = svg.getBoundingClientRect();
    tip.style.left = `${(x(ply) / W) * rect.width}px`;
    tip.style.top = `${(y(p ? p.redWinrate : 0.5) / H) * rect.height}px`;
    tip.hidden = false;
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
  hit.addEventListener("click", (ev) => goTo(plyAt(ev)));
}

function renderMoves() {
  const list = $("move-list");
  list.replaceChildren();
  game.moves.forEach((mv, i) => {
    const ply = i + 1;
    const li = document.createElement("li");
    if (ply === game.ply) li.className = "current";
    const ann = view.annotations[ply];
    const player = ann?.player || moverGuess(i);
    const mark = ann?.label === "blunder" ? "??" : ann?.label === "mistake" ? "?" : "";
    const delta = ann && ann.loss >= 0.01 ? `-${Math.round(ann.loss * 100)}%p` : "";
    li.innerHTML = `<span class="num">${ply}</span><span class="dot ${player}"></span><span>${mv}</span><span class="mark ${ann?.label || ""}">${mark}</span><span class="delta">${delta}</span>`;
    if (ann && !ann.isBest && ann.best) li.title = `AI 추천: ${ann.best}`;
    li.addEventListener("click", () => goTo(ply));
    list.appendChild(li);
  });
  const current = list.querySelector(".current");
  if (current) {
    const top = current.offsetTop - list.offsetTop;
    if (top < list.scrollTop || top + current.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = top - list.clientHeight / 2;
  }
}

function moverGuess(index) {
  const setupTotal = game.mode === "4stone" ? 4 : 8;
  if (index < setupTotal) return index % 4 === 0 || index % 4 === 3 ? "red" : "blue";
  return (index - setupTotal) % 2 === 0 ? "red" : "blue";
}

async function analyzeGame() {
  const btn = $("analyze-game-btn");
  const simulations = Number($("game-sims").value);
  btn.disabled = true;
  $("game-summary").textContent = `기보 전체 분석 중… (${game.moves.length + 1}개 국면 × 탐색 ${simulations})`;
  try {
    const started = performance.now();
    const result = await api("/api/analyze-game", { mode: game.mode, moves: game.moves, simulations });
    view.graph = {};
    for (const p of result.points) view.graph[p.ply] = p;
    view.annotations = {};
    for (const m of result.moves) view.annotations[m.ply] = m;
    const count = (player, label) => result.moves.filter((m) => m.player === player && m.label === label).length;
    const sec = ((performance.now() - started) / 1000).toFixed(1);
    $("game-summary").textContent = `빨강 실수 ${count("red", "mistake")} · 악수 ${count("red", "blunder")} / 파랑 실수 ${count("blue", "mistake")} · 악수 ${count("blue", "blunder")} · ${sec}초`;
    renderAll();
  } catch (err) {
    $("game-summary").textContent = `분석 실패: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function importRecord() {
  try {
    const { mode, moves } = await api("/api/parse", { text: $("record").value });
    game.mode = mode;
    game.moves = moves;
    game.ply = moves.length;
    $("mode").value = mode;
    view.graph = {};
    view.annotations = {};
    view.analysisPly = -1;
    $("record-msg").textContent = `${moves.length}수를 가져왔습니다.`;
    refresh();
  } catch (err) {
    $("record-msg").textContent = err.message;
  }
}

function exportRecord() {
  const lines = [`mode: ${game.mode}`, ...game.moves.map((m, i) => `${i + 1}. ${m}`)];
  $("record").value = lines.join("\n");
  navigator.clipboard?.writeText($("record").value).then(
    () => { $("record-msg").textContent = "클립보드에 복사했습니다."; },
    () => { $("record-msg").textContent = "아래 칸에 썼습니다."; },
  );
}

function newGame() {
  game.mode = $("mode").value;
  game.moves = [];
  game.ply = 0;
  view.graph = {};
  view.annotations = {};
  view.analysisPly = -1;
  $("game-summary").textContent = "";
  refresh();
}

function setPlayMsg(text, kind) {
  const msg = $("play-msg");
  msg.textContent = text;
  msg.className = `small ${kind || "muted"}`;
}

function startPlay() {
  clearTimeout(view.timer);
  view.requestId++;
  play.active = true;
  play.human = $("play-color").value;
  play.sims = Number($("play-sims").value);
  play.token++;
  $("mode").value = $("play-mode").value;
  document.body.classList.add("playing");
  newGame();
}

function stopPlay() {
  play.active = false;
  play.token++;
  play.notice = "";
  stopClock();
  document.body.classList.remove("playing");
}

function onPlayTurn() {
  const s = view.state;
  if (s.terminal) return finishPlay(s);
  if (game.ply !== game.moves.length) return setPlayMsg("지난 수를 보는 중입니다. ⏭를 누르면 이어서 둡니다. 시간은 계속 흐릅니다.");
  if (s.toMove !== play.human) return aiMove();
  startClock(s.legal);
  setPlayMsg(`${play.notice}내 차례(${NAME[play.human]})입니다. ${TURN_SECONDS}초 안에 두세요.`);
  play.notice = "";
}

function startClock(legal) {
  if (play.clockPly === game.moves.length) return;
  stopClock();
  play.clockPly = game.moves.length;
  play.legal = legal;
  play.deadline = Date.now() + TURN_SECONDS * 1000;
  play.clock = setInterval(tickClock, 200);
  tickClock();
}

function stopClock() {
  clearInterval(play.clock);
  play.clock = null;
  play.clockPly = -1;
  renderClock(null);
}

function tickClock() {
  const left = Math.max(0, play.deadline - Date.now()) / 1000;
  renderClock(left);
  if (left <= 0) timeoutMove();
}

function renderClock(left) {
  const box = $("play-clock");
  box.classList.toggle("idle", left === null);
  box.classList.toggle("low", left !== null && left <= 10);
  $("clock-text").textContent = left === null ? "AI 차례" : `${Math.ceil(left)}초`;
  $("clock-fill").style.width = `${left === null ? 0 : (left / TURN_SECONDS) * 100}%`;
}

function timeoutMove() {
  const sel = game.ply === game.moves.length ? view.selection : null;
  const pool = play.legal.filter((text) => {
    const mv = parseMove(text);
    return !sel || (mv.src === sel.src && (!sel.dst || mv.dst === sel.dst));
  });
  const move = pool[Math.floor(Math.random() * pool.length)];
  play.notice = `시간이 지나 ${move}를 대신 두었습니다. `;
  game.ply = game.moves.length;
  playMove(move);
}

async function aiMove() {
  const token = ++play.token;
  const moves = currentMoves();
  setPlayMsg(`${play.notice}AI가 생각 중… (탐색 ${play.sims})`, "thinking");
  try {
    const result = await api("/api/analyze", { mode: game.mode, moves, simulations: play.sims });
    if (token !== play.token || game.moves.length !== moves.length || game.ply !== moves.length) return;
    playMove(result.candidates[0].move);
  } catch (err) {
    if (token === play.token) setPlayMsg(`AI 수를 받지 못했습니다: ${err.message}`);
  }
}

function finishPlay(s) {
  stopPlay();
  const text = !s.winner ? "무승부입니다." : s.winner === play.human ? "내가 이겼습니다!" : "AI가 이겼습니다.";
  setPlayMsg(`${text} 빨강 ${s.scores.red} : ${s.scores.blue} 파랑 · 기보 전체 분석으로 복기해 보세요.`, "result");
  renderAll();
}

function undoPlay() {
  play.token++;
  play.notice = "";
  stopClock();
  do game.moves.pop();
  while (game.moves.length && moverGuess(game.moves.length) !== play.human);
  game.ply = game.moves.length;
  refresh();
}

function quitPlay() {
  stopPlay();
  setPlayMsg("대결을 그만두었습니다. 지금 국면부터 분석할 수 있습니다.");
  if ($("auto-analyze").checked) scheduleAnalysis(0);
}

async function loadEngineInfo() {
  try {
    const info = await api("/api/info");
    $("engine-chip").textContent = info.kind === "network"
      ? `신경망 ${info.channels}×${info.blocks} · 학습 반복 ${info.iteration}`
      : "휴리스틱 엔진 (체크포인트 없음)";
  } catch {
    $("engine-chip").textContent = "엔진 정보를 읽지 못했습니다";
  }
}

function bind() {
  document.querySelectorAll("[data-nav]").forEach((btn) => btn.addEventListener("click", () => {
    const nav = btn.dataset.nav;
    goTo(nav === "first" ? 0 : nav === "prev" ? game.ply - 1 : nav === "next" ? game.ply + 1 : game.moves.length);
  }));
  $("undo-btn").addEventListener("click", () => {
    if (!game.moves.length) return;
    game.moves.pop();
    game.ply = Math.min(game.ply, game.moves.length);
    refresh();
  });
  $("analyze-btn").addEventListener("click", runAnalysis);
  $("show-ownership").addEventListener("change", renderBoard);
  $("auto-analyze").addEventListener("change", () => { if ($("auto-analyze").checked) scheduleAnalysis(0); });
  $("analyze-game-btn").addEventListener("click", analyzeGame);
  $("import-btn").addEventListener("click", importRecord);
  $("export-btn").addEventListener("click", exportRecord);
  $("new-btn").addEventListener("click", newGame);
  $("play-start").addEventListener("click", startPlay);
  $("play-undo").addEventListener("click", undoPlay);
  $("play-stop").addEventListener("click", quitPlay);
  document.addEventListener("keydown", (ev) => {
    if (ev.target.tagName === "TEXTAREA" || ev.target.tagName === "INPUT") return;
    if (ev.key === "ArrowLeft") goTo(game.ply - 1);
    else if (ev.key === "ArrowRight") goTo(game.ply + 1);
    else if (ev.key === "Home") goTo(0);
    else if (ev.key === "End") goTo(game.moves.length);
    else if (ev.key === "Escape") { view.selection = null; renderBoard(); renderStatus(); }
  });
  setInterval(loadEngineInfo, 60000);
}

bind();
loadEngineInfo();
refresh();
