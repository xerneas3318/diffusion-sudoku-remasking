/* Replays path-planning traces (window.PATH_TRACES) as an animated graph. Nodes sit on a circle;
   graph edges are gray; the current proposed path is drawn on top, blue when valid and red up to
   the first broken edge while re-planning. No model runs in the browser. */
(function () {
  "use strict";
  var DATA = (window.PATH_TRACES && window.PATH_TRACES.puzzles) ? window.PATH_TRACES.puzzles : [];
  var SVGNS = "http://www.w3.org/2000/svg";
  var svg = document.getElementById("graph");
  var sel = document.getElementById("puzzle");
  var playBtn = document.getElementById("play"), stepBtn = document.getElementById("step");
  var resetBtn = document.getElementById("reset"), speed = document.getElementById("speed");
  var stepInfo = document.getElementById("stepinfo"), meta = document.getElementById("meta");
  var cur = 0, idx = 0, timer = null, pos = {};

  function el(name, attrs) {
    var e = document.createElementNS(SVGNS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function layout(nodes) {
    pos = {};
    var cx = 240, cy = 240, R = 190, n = nodes.length;
    nodes.forEach(function (nd, i) {
      var a = -Math.PI / 2 + 2 * Math.PI * i / n;
      pos[nd] = [cx + R * Math.cos(a), cy + R * Math.sin(a)];
    });
  }
  function parsePath(str) {
    if (!str) return [];
    return str.split("/").map(function (e) { return e.split(","); })
      .filter(function (e) { return e.length === 2 && e[0] !== "" && e[1] !== ""; });
  }

  function render() {
    var p = DATA[cur];
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    // graph edges
    p.edges.forEach(function (e) {
      if (pos[e[0]] && pos[e[1]]) {
        svg.appendChild(el("line", {x1: pos[e[0]][0], y1: pos[e[0]][1], x2: pos[e[1]][0],
          y2: pos[e[1]][1], stroke: "var(--edge)", "stroke-width": 2}));
      }
    });
    var step = p.steps[Math.min(idx, p.steps.length - 1)];
    var pe = parsePath(step.path);
    var color = step.valid ? "var(--path)" : "var(--bad)";
    pe.forEach(function (e) {
      if (pos[e[0]] && pos[e[1]]) {
        svg.appendChild(el("line", {x1: pos[e[0]][0], y1: pos[e[0]][1], x2: pos[e[1]][0],
          y2: pos[e[1]][1], stroke: color, "stroke-width": 5, "stroke-linecap": "round",
          opacity: 0.9}));
      }
    });
    // nodes
    p.nodes.forEach(function (nd) {
      var pt = pos[nd]; if (!pt) return;
      var fill = "var(--node)", ring = "var(--line)";
      if (nd === p.start) ring = "var(--start)";
      else if (nd === p.goal) ring = "var(--goal)";
      svg.appendChild(el("circle", {cx: pt[0], cy: pt[1], r: 15, fill: fill, stroke: ring,
        "stroke-width": 3}));
      var t = el("text", {x: pt[0], y: pt[1] + 4, "text-anchor": "middle",
        "font-size": 13, fill: "var(--ink)", "font-weight": 600});
      t.textContent = nd; svg.appendChild(t);
    });
    stepInfo.textContent = "round " + (idx + 1) + " / " + p.steps.length;
    meta.innerHTML = "NFE " + p.nfe + " &nbsp;·&nbsp; start " + p.start + " → goal " + p.goal +
      (step.valid ? ' <span class="tag ok">valid path</span>'
                  : ' <span class="tag bad">broken — re-planning</span>');
  }

  function stepFwd() {
    var p = DATA[cur];
    if (idx < p.steps.length - 1) { idx++; render(); return true; }
    return false;
  }
  function stop() { if (timer) { clearInterval(timer); timer = null; } playBtn.textContent = "▶ Play"; }
  function play() {
    stop();
    timer = setInterval(function () { if (!stepFwd()) stop(); }, 1250 - speed.value * 110);
    playBtn.textContent = "❚❚ Pause";
  }
  function load(i) { stop(); cur = i; idx = 0; layout(DATA[cur].nodes); render(); }

  playBtn.onclick = function () { timer ? stop() : play(); };
  stepBtn.onclick = function () { stop(); stepFwd(); };
  resetBtn.onclick = function () { load(cur); };
  sel.onchange = function () { load(+sel.value); };

  if (!DATA.length) {
    document.querySelector(".sub").textContent =
      "No path traces loaded (path_traces.js missing). Generate with src/export_path_traces.py.";
    return;
  }
  DATA.forEach(function (p, i) {
    var o = document.createElement("option"); o.value = i; o.textContent = "Puzzle " + (i + 1);
    sel.appendChild(o);
  });
  load(0);
})();
