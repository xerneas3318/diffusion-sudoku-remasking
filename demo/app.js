/* Replays pre-recorded decoding traces (window.TRACES from traces.js) as two animated Sudoku
   grids. No model runs in the browser. Each step shows the current board, with clashing cells in
   red and newly committed cells flashing green. */
(function () {
  "use strict";
  var DATA = (window.TRACES && window.TRACES.puzzles) ? window.TRACES.puzzles : [];
  var sel = document.getElementById("puzzle");
  var playBtn = document.getElementById("play");
  var stepBtn = document.getElementById("step");
  var resetBtn = document.getElementById("reset");
  var speed = document.getElementById("speed");
  var stepInfo = document.getElementById("stepinfo");

  var cur = 0, idx = 0, timer = null, prevGrid = { baseline: null, corrector: null };

  function buildGrid(elId) {
    var g = document.getElementById(elId);
    g.innerHTML = "";
    var cells = [];
    for (var i = 0; i < 81; i++) {
      var c = document.createElement("div");
      c.className = "cell";
      var col = i % 9, row = (i / 9) | 0;
      if (col === 2 || col === 5) c.classList.add("bcol");
      if (row === 2 || row === 5) c.classList.add("brow");
      g.appendChild(c); cells.push(c);
    }
    return cells;
  }
  var gridB = buildGrid("grid-baseline");
  var gridC = buildGrid("grid-corrector");

  function populateSelect() {
    DATA.forEach(function (p, i) {
      var o = document.createElement("option");
      o.value = i; o.textContent = "Puzzle " + (i + 1);
      sel.appendChild(o);
    });
  }

  function nSteps(p) {
    return Math.max(p.tracks.baseline.steps.length, p.tracks.corrector.steps.length);
  }

  function renderBoard(cells, puzzle, track, stepIndex, which) {
    var steps = track.steps;
    var s = steps[Math.min(stepIndex, steps.length - 1)];
    var givens = puzzle.puzzle;
    var prev = prevGrid[which];
    for (var i = 0; i < 81; i++) {
      var cell = cells[i];
      cell.className = "cell";
      if (i % 9 === 2 || i % 9 === 5) cell.classList.add("bcol");
      if (((i / 9) | 0) === 2 || ((i / 9) | 0) === 5) cell.classList.add("brow");
      var gv = givens[i];
      if (gv !== "0") { cell.textContent = gv; cell.classList.add("given"); continue; }
      var committed = s.committed[i] === 1;
      var digit = s.grid[i];
      if (!committed || digit === "0") { cell.textContent = ""; continue; }
      cell.textContent = digit;
      if (s.clash[i] === 1) cell.classList.add("clash");
      else {
        cell.classList.add("fill");
        if (prev && prev[i] !== digit) cell.classList.add("flash");
      }
    }
    prevGrid[which] = s.committed.map(function (c, i) {
      return c === 1 ? s.grid[i] : null;
    });
    return s;
  }

  function clashesOf(step) {
    return step.clash.reduce(function (a, b) { return a + b; }, 0);
  }

  function render() {
    var p = DATA[cur];
    renderBoard(gridB, p, p.tracks.baseline, idx, "baseline");
    renderBoard(gridC, p, p.tracks.corrector, idx, "corrector");
    var b = p.tracks.baseline, c = p.tracks.corrector;
    var bs = b.steps[Math.min(idx, b.steps.length - 1)];
    var cs = c.steps[Math.min(idx, c.steps.length - 1)];
    document.getElementById("meta-baseline").innerHTML =
      "NFE " + b.nfe + " &nbsp;·&nbsp; clashes now: " + clashesOf(bs) +
      (b.solved ? ' <span class="tag ok">solved</span>' : "");
    document.getElementById("meta-corrector").innerHTML =
      "NFE " + c.nfe + " &nbsp;·&nbsp; clashes now: " + clashesOf(cs) +
      (c.solved ? ' <span class="tag ok">solved</span>' : "");
    stepInfo.textContent = "step " + (idx + 1) + " / " + nSteps(p);
  }

  function load(i) {
    stop();
    cur = i; idx = 0; prevGrid = { baseline: null, corrector: null };
    render();
  }
  function stepFwd() {
    var p = DATA[cur];
    if (idx < nSteps(p) - 1) { idx++; render(); return true; }
    return false;
  }
  function play() {
    stop();
    var delay = 1150 - speed.value * 100;
    timer = setInterval(function () { if (!stepFwd()) stop(); }, delay);
    playBtn.textContent = "❚❚ Pause";
  }
  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    playBtn.textContent = "▶ Play";
  }

  playBtn.onclick = function () { timer ? stop() : play(); };
  stepBtn.onclick = function () { stop(); stepFwd(); };
  resetBtn.onclick = function () { load(cur); };
  sel.onchange = function () { load(+sel.value); };

  if (!DATA.length) {
    document.querySelector(".sub").textContent =
      "No traces loaded (traces.js missing). Generate with src/export_traces.py.";
    return;
  }
  populateSelect();
  load(0);
})();
