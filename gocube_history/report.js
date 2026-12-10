"use strict";
const data = JSON.parse(document.getElementById("report-data").textContent);
const get = id => document.getElementById(id);
const colors = {text: "#acc2cb", grid: "#30424d", main: "#69e0bf", partial: "#f4bf72", line: "#648899", neutral: "#879aa5"};
const integer = value => Number(value).toLocaleString("en-US", {maximumFractionDigits: 0});
const decimal = value => Number(value).toLocaleString("en-US", {maximumFractionDigits: 2});
const percent = value => (value * 100).toFixed(2) + "%";
const millions = value => decimal(value / 1e6);
const name = key => key ? key.split("@")[0].split("/").pop() : "Unknown";
const stable = key => key ? key.split("@")[0] : "Unknown";
const history = new Map(data.history.map(item => [item.key, item]));
const add = (parent, tag, content) => {
  const node = document.createElement(tag);
  node.textContent = content ?? "";
  parent.append(node);
  return node;
};
const select = (id, values) => {
  Object.entries(values).forEach(([key, label]) => {
    const option = add(get(id), "option", label);
    option.value = key;
  });
};
const tableRow = (id, values) => {
  const row = add(get(id), "tr");
  values.forEach(value => add(row, "td", value));
};

function budgetText(item, divisor = 1) {
  return `${decimal(item.known / divisor)} known · ${decimal(item.exact / divisor)} counted · ${decimal(item.estimated / divisor)} calculated · ${item.counts.unknown} missing`;
}

function configText(item) {
  if (!item) return "";
  const {row} = item;
  const c = row.config;
  const planned = Number.isFinite(c.pcr?.full_probability) ? percent(c.pcr.full_probability) : "?";
  const pcr = c.pcr ? ` · PCR ${c.pcr.cheap_simulations ?? "?"}/${c.pcr.full_simulations ?? "?"} sims, ${planned} planned full` : "";
  return `${row.completed_at ?? "Completion date unavailable"}${row.date_source?.includes("modification time") ? " (file date)" : ""} · ${row.kind}\nLR ${c.lr ?? "?"} · batch ${c.batch ?? "?"} · komi ${c.komi ?? "?"} · ${c.input_channels ?? "?"} channels\n${c.mcts ?? "?"} configured sims${pcr} · ${row.metrics.games?.value ?? "?"} games\n${row.metrics.updates?.value ?? "?"} updates · replay ${c.replay?.generations ?? "?"} generations`;
}

class Chart {
  constructor(section, tooltip = true) {
    this.canvas = document.querySelector(`#${section} canvas`);
    this.tip = document.querySelector(`#${section} .tooltip`);
    this.ctx = this.canvas.getContext("2d");
    this.points = [];
    this.zoomRange = null;
    this.options = {};
    this.canvas.addEventListener("pointermove", event => {
      if (this.drag) {
        this.drag.end = event.offsetX;
        this.draw();
      } else if (tooltip) this.hover(event);
    });
    this.canvas.addEventListener("pointerleave", () => { this.tip.hidden = true; });
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }
  enableZoom() {
    this.canvas.addEventListener("wheel", event => {
      if (!event.shiftKey || !this.bounds) return;
      event.preventDefault();
      const center = this.unmap(event.offsetX);
      this.zoom(event.deltaY < 0 ? 0.77 : 1.3, center);
    }, {passive: false});
    this.canvas.addEventListener("pointerdown", event => {
      if (!this.bounds || event.button !== 0) return;
      this.drag = {start: event.offsetX, end: event.offsetX};
      this.tip.hidden = true;
      this.canvas.setPointerCapture(event.pointerId);
    });
    this.canvas.addEventListener("pointerup", () => {
      if (!this.drag) return;
      const {start, end} = this.drag;
      this.drag = null;
      if (Math.abs(start - end) > 9) {
        this.zoomRange = [this.unmap(Math.min(start, end)), this.unmap(Math.max(start, end))];
      }
      this.draw();
    });
    this.canvas.addEventListener("pointercancel", () => { this.drag = null; this.draw(); });
  }
  set(points, options, reset = true) {
    this.points = points;
    this.options = options;
    if (reset) this.zoomRange = null;
    this.draw();
  }
  reset() { this.zoomRange = null; this.draw(); }
  unmap(pixel) {
    return this.bounds.xMin + (this.bounds.xMax - this.bounds.xMin) *
      Math.max(0, Math.min(1, (pixel - this.bounds.left) / this.bounds.width));
  }
  zoom(factor, center) {
    if (!this.bounds) return;
    const {xMin, xMax} = this.bounds;
    center ??= (xMin + xMax) / 2;
    this.zoomRange = [center + (xMin - center) * factor, center + (xMax - center) * factor];
    this.draw();
  }
  hover(event) {
    if (!this.screen?.length) return;
    let best = null;
    let distance = 22;
    this.screen.forEach(point => {
      const d = Math.hypot(event.offsetX - point.sx, event.offsetY - point.sy);
      if (d < distance) { distance = d; best = point; }
    });
    this.tip.hidden = !best;
    if (!best) return;
    this.tip.textContent = best.label;
    this.tip.style.left = Math.max(4, Math.min(best.sx + 12, this.canvas.clientWidth - this.tip.offsetWidth - 4)) + "px";
    this.tip.style.top = Math.max(2, Math.min(best.sy + 12, this.canvas.clientHeight - this.tip.offsetHeight - 3)) + "px";
  }
  draw() {
    const {ctx, canvas, options} = this;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.font = "12px system-ui, sans-serif";
    this.screen = [];
    this.bounds = null;
    const transform = options.log ? Math.log10 : x => x;
    const points = this.points.filter(point => Number.isFinite(point.x) && Number.isFinite(point.y) && (!options.log || point.x > 0));
    if (!points.length) {
      ctx.fillStyle = colors.text;
      ctx.fillText(options.empty ?? "No observations with sufficient evidence.", 10, 36);
      return;
    }
    const anchors = (options.anchors ?? []).filter(value => Number.isFinite(value) && (!options.log || value > 0));
    const allX = [...points.map(point => transform(point.x)), ...anchors.map(transform)];
    let xMin = Math.min(...allX), xMax = Math.max(...allX);
    const pad = (xMax - xMin || (options.xlabel === "Completion date (UTC)" ? 86400000 : 1)) * .055;
    xMin -= pad;
    xMax += pad;
    if (options.domain) [xMin, xMax] = options.domain.map(transform);
    if (this.zoomRange) {
      const [a, b] = this.zoomRange;
      if (Math.min(b, xMax) > Math.max(a, xMin)) {
        xMin = Math.max(a, xMin);
        xMax = Math.min(b, xMax);
      }
    }
    const part = points.filter(p => transform(p.x) >= xMin && transform(p.x) <= xMax);
    const yPoints = part.length ? part : points;
    let yMin = Math.min(...yPoints.map(p => p.lo ?? p.y), options.baseline ?? Infinity);
    let yMax = Math.max(...yPoints.map(p => p.hi ?? p.y), options.baseline ?? -Infinity);
    const yPad = (yMax - yMin || 1) * .13;
    yMin -= yPad;
    yMax += yPad;
    const left = 69, right = w - 18, bottom = h - 48, top = 24;
    const width = right - left;
    const mapX = value => left + width * (transform(value) - xMin) / (xMax - xMin);
    const mapY = value => bottom - (bottom - top) * (value - yMin) / (yMax - yMin);
    this.bounds = {xMin, xMax, left, width};
    const stroke = (x1, y1, x2, y2, color) => {
      ctx.beginPath();ctx.moveTo(x1, y1);ctx.lineTo(x2, y2);ctx.strokeStyle = color;ctx.stroke();
    };
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const y = yMin + (yMax - yMin) * i / 4;
      const py = mapY(y);
      stroke(left, py, right, py, colors.grid);
      ctx.fillStyle = colors.text;
      ctx.fillText((options.formatY ?? decimal)(y), left - 8, py, left - 12);
    }
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    const count = Math.max(2, Math.min(6, Math.floor(width / 93)));
    for (let i = 0; i <= count; i++) {
      const t = xMin + (xMax - xMin) * i / count;
      const x = options.log ? 10 ** t : t;
      const px = mapX(x);
      stroke(px, top, px, bottom, colors.grid);
      ctx.fillStyle = colors.text;
      const text = (options.formatX ?? decimal)(x);
      if (text !== undefined) ctx.fillText(text, px, bottom + 8, 88);
    }
    ctx.fillText(options.xlabel ?? "", (left + right) / 2, bottom + 29);
    if (options.highlight) {
      const [a, b] = options.highlight.map(mapX);
      ctx.fillStyle = "rgba(244,191,114,.10)";
      ctx.fillRect(Math.max(a, left), top, Math.max(0, Math.min(b, right) - Math.max(a, left)), bottom - top);
    }
    if (options.baseline !== undefined) {
      ctx.setLineDash([4, 5]);
      stroke(left, mapY(options.baseline), right, mapY(options.baseline), colors.neutral);
      ctx.setLineDash([]);
    }
    if (options.markers) {
      ctx.setLineDash([2, 4]);
      for (const marker of options.markers.filter(Number.isFinite)) {
        if (options.log && marker <= 0) continue;
        const sx = mapX(marker);
        if (sx >= left && sx <= right) stroke(sx, top, sx, bottom, colors.partial);
      }
      ctx.setLineDash([]);
    }
    let previous;
    points.forEach(point => {
      const sx = mapX(point.x), sy = mapY(point.y);
      if (sx < left || sx > right) { previous = null; return; }
      const color = point.partial ? colors.partial : colors.main;
      if (options.connect && previous && previous.segment === point.segment) {
        stroke(previous.sx, previous.sy, sx, sy, colors.line);
      }
      if (point.span) {
        stroke(Math.max(left, mapX(point.span[0])), sy, Math.min(right, mapX(point.span[1])), sy, color);
      }
      if (point.lo !== undefined && point.hi !== undefined) {
        const lo = mapY(point.lo), hi = mapY(point.hi);
        stroke(sx, lo, sx, hi, color);
        stroke(sx - 3, lo, sx + 3, lo, color);
        stroke(sx - 3, hi, sx + 3, hi, color);
      }
      ctx.beginPath();
      ctx.arc(sx, sy, options.dot ?? 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      previous = {...point, sx, sy};
      this.screen.push(previous);
    });
    if (this.drag) {
      ctx.fillStyle = "rgba(105,224,191,.18)";
      ctx.fillRect(Math.min(this.drag.start, this.drag.end), top, Math.abs(this.drag.start - this.drag.end), bottom - top);
    }
  }
}

get("lineage").textContent = `${data.lineage} · ${name(data.latest)} · ${data.history.length} checkpoints on the recorded ancestry`;
[
  [`${millions(data.totals.simulations.known)}M`, "Recovered self-play simulations"],
  [integer(data.checkpoints), "Checkpoints in catalog"],
  [integer(data.ranked_arenas), "Arena reports used for Elo"],
  [integer(data.ranked.length), "Independent rating components"],
].forEach(([value, label]) => {
  const card = add(get("summary"), "div");
  add(card, "strong", value);
  add(card, "small", label);
});

const checkpointSettings = ["kind", "architecture", "input_channels", "komi", "driver", "lr", "batch", "configured_games", "mcts", "search_mode", "tree_reuse", "replay", "configured_updates"];
function settingsSignature(row) {
  const c = row.config;
  return JSON.stringify([...checkpointSettings.map(key => key === "kind" ? row.kind : c[key]),
    c.pcr?.cheap_simulations, c.pcr?.full_simulations, c.pcr?.full_probability]);
}
const transitions = data.history.filter((item, i) => i && settingsSignature(item.row) !== settingsSignature(data.history[i-1].row));
const markers = transitions.map(item => item.totals.simulations.known);
const strength = new Chart("strength");
strength.enableZoom();
const efficiency = new Chart("efficiency");
const recent = new Chart("recent");
const compute = new Chart("compute");
const config = new Chart("config");
const componentNames = data.ranked.map((segment, i) => {
  const {komi, simulations} = segment.protocol;
  return `${i + 1}. ${simulations} sims · komi ${komi} · 0 at ${name(segment.anchor)} · ${segment.arena_count} Arena`;
});
select("component", Object.fromEntries(componentNames.map((label, i) => [i, label])));
const currentComponent = data.ranked.findIndex(segment => stable(segment.anchor) === data.reference && segment.main_count >= 2);
if (currentComponent >= 0) get("component").value = currentComponent;

function drawStrength(reset = true) {
  const segment = data.ranked[Number(get("component").value)];
  const all = get("scope").value === "all";
  const log = get("scale").value === "log";
  const points = Object.entries(segment?.points ?? {}).flatMap(([key, point]) => {
    const info = history.get(key);
    if (!all && !info) return [];
    const budget = point.budget;
    const [y, lo, hi] = point.elo;
    if (budget.counts.exact + budget.counts.estimated === 0) return [];
    return [{x: budget.known, y, lo, hi, partial: !!budget.counts.unknown,
      segment: info ? budget.counts.unknown : key, label: `${stable(key)}\nElo ${decimal(y)} [${decimal(lo)}, ${decimal(hi)}]\nSimulations · ${budgetText(budget, 1e6)} M\n${configText(info)}`}];
  }).sort((a, b) => a.x - b.x);
  strength.set(points, {log, markers, connect: !all, baseline: 0, formatX: millions, xlabel: "Recovered self-play simulations (millions)"}, reset);
  const missing = points.filter(point => point.partial).length;
  get("strength-note").textContent = segment
    ? `${points.length} checkpoints with known compute · ${missing} incomplete subtotals in amber · ${segment.arena_count} Arena reports · dotted lines mark configuration changes. Drag to zoom or hold Shift and scroll.`
    : "No connected Arena comparisons with sufficient identity and protocol evidence.";
  drawEfficiency();
}

function drawEfficiency() {
  const segment = data.ranked[Number(get("component").value)];
  const unit = get("efficiency-unit").value;
  const rows = (segment?.efficiency ?? []).filter(interval => interval.values[unit]);
  const points = rows.map((interval, i) => {
    const [y, lo, hi] = interval.values[unit];
    return {x: i, y, lo, hi, label: `${name(interval.start)} → ${name(interval.end)}\n${decimal(y)} Elo [${decimal(lo)}, ${decimal(hi)}]\n${budgetText(interval.spend, 1e6)} M simulations`};
  });
  efficiency.set(points, {baseline: 0, xlabel: "Comparable intervals", formatX: x => rows[Math.round(x)] ? name(rows[Math.round(x)].end) : "",
    empty: "No comparable intervals with enough recovered compute for this unit."});
  get("efficiency-note").textContent = unit === "doubling"
    ? "Doubling requires complete cumulative spend at both checkpoints."
    : "Intervals use the recovered spend between endpoints. Earlier gaps outside the interval do not contribute to the denominator.";
}

get("reference").textContent = `Reference ${data.reference} · score counts each draw as half a win.`;
recent.set(data.recent.map((row, i) => {
  const [y, lo, hi, method] = row.interval;
  return {x: i, y, lo, hi, label: `${row.candidate.id} · ${row.wld.join(" / ")}\n${percent(y)} [${percent(lo)}, ${percent(hi)}]\n${method}\n${row.commit ?? "Execution commit unavailable"}`};
}), {baseline: .5, formatX: x => data.recent[Math.round(x)]?.candidate.id, formatY: percent, xlabel: "Candidate checkpoint"});
data.recent.forEach(row => {
  const [p, lo, hi, method] = row.interval;
  tableRow("recent-table", [row.candidate.id, row.wld.join(" / "), percent(p), `${percent(lo)}–${percent(hi)}`,
    `${row.search} sims · komi ${row.komi}`, method]);
});

const computes = {games: "Self-play games", moves: "Played moves", simulations: "MCTS simulations (millions)",
  inference_requests: "Neural requests (millions)", updates: "Optimizer updates", samples: "Sampled positions (millions)",
  time: "Self-play + training time (hours)", selfplay_seconds: "Self-play time (hours)", training_seconds: "Training time (hours)",
  reanalysis_simulations: "Reanalysis simulations (millions)"};
select("compute-metric", computes);
get("compute-metric").value = "simulations";

function combine(a, b) {
  return Object.fromEntries(["exact", "estimated", "known", "counts"].map(key =>
    [key, key === "counts" ? Object.fromEntries(Object.keys(a.counts).map(k => [k, a.counts[k] + b.counts[k]])) : a[key] + b[key]]));
}
const ordinal = x => data.history[Math.round(x)]?.row.checkpoint.id;
function timeOf(item) {
  return get("time-axis").value === "date" ? Date.parse(item.row.completed_at ?? "") : item.order;
}
function timeOptions() {
  return get("time-axis").value === "date" ?
    {xlabel: "Completion date (UTC)", formatX: x => new Date(x).toISOString().slice(0, 10)} :
    {xlabel: "Checkpoint order", formatX: ordinal};
}
function drawCompute() {
  const key = get("compute-metric").value;
  const unit = computes[key].includes("(millions)") ? 1e6 : computes[key].includes("(hours)") ? 3600 : 1;
  const getBudget = totals => key === "time" ? combine(totals.selfplay_seconds, totals.training_seconds) : totals[key];
  const points = data.history.flatMap(item => {
    const budget = getBudget(item.totals);
    if (!(budget.counts.exact + budget.counts.estimated)) return [];
    return [{x: timeOf(item), y: budget.known / unit, partial: !!budget.counts.unknown, segment: budget.counts.unknown,
      label: `${item.row.checkpoint.id}\n${budgetText(budget, unit)}\n${configText(item)}`}];
  });
  compute.set(points, {connect: get("time-axis").value === "order", dot: 2.3, ...timeOptions()});
  get("compute-note").textContent = computes[key] + " · " + budgetText(getBudget(data.totals), unit);
}

const parameters = {lr: "Learning rate", games: "Self-play games", mcts: "Configured MCTS simulations", pcr_cheap: "PCR cheap budget",
  pcr_full: "PCR full budget", pcr_mix: "PCR observed full share", replay: "Replay generations", replay_cap: "Replay position cap",
  batch: "Batch size", updates: "Optimizer updates", komi: "Komi", input_channels: "Model input channels"};
select("config-metric", parameters);
function valueFor(item, key) {
  const {row} = item;
  const c = row.config;
  const p = c.pcr;
  const selected = {
    games: row.metrics.games?.value, updates: row.metrics.updates?.value, replay: c.replay?.generations,
    replay_cap: c.replay?.cap ?? c.replay?.max_positions, pcr_cheap: p?.cheap_simulations, pcr_full: p?.full_simulations,
    pcr_mix: p?.full_moves / (p?.cheap_moves + p?.full_moves),
  };
  return key in selected ? selected[key] : c[key];
}
function drawConfig() {
  const key = get("config-metric").value;
  let group = 0;
  const points = data.history.flatMap(item => {
    const y = valueFor(item, key);
    if (!Number.isFinite(y)) { group++; return []; }
    return [{x: timeOf(item), y, segment: group,
      label: `${item.row.checkpoint.id} · ${parameters[key]} ${key === "pcr_mix" ? percent(y) : y}\n${configText(item)}`}];
  });
  config.set(points, {connect: get("time-axis").value === "order", dot: 2.3, ...timeOptions(),
    formatY: key === "pcr_mix" ? percent : key === "lr" ? x => x.toExponential(1) : decimal,
    markers: transitions.map(timeOf)});
}
transitions.forEach(item => {
  const before = data.history[item.order - 1].row;
  const after = item.row;
  const keys = [...checkpointSettings, "pcr"];
  const value = (row, key) => key === "kind" ? row.kind : key === "pcr" ?
    [row.config.pcr?.cheap_simulations, row.config.pcr?.full_simulations, row.config.pcr?.full_probability] :
    row.config[key];
  const changes = keys.filter(key => JSON.stringify(value(before, key)) !== JSON.stringify(value(after, key)));
  const values = changes.map(key => `${key.replaceAll("_", " ")} ${JSON.stringify(value(after, key)) ?? "unrecorded"}`);
  add(get("changes"), "li", `${after.checkpoint.id} · ${values.join(" · ")}`);
});

const coverage = data.coverage;
get("coverage-note").textContent = `${data.history.length} ancestry checkpoints: ${coverage.exact ?? 0} exact or explicit zero, ${coverage.estimated ?? 0} reconstructed, ${coverage.unknown ?? 0} missing simulation counts. ${data.valid_arenas} of ${data.arenas} cataloged Arena reports passed outcome validation. ${data.ranked_arenas} also met rating requirements.`;
[
  ["Selected model · self-play", data.totals.simulations],
  ["Selected model · reanalysis", data.totals.reanalysis_simulations],
  ["Project · self-play across all branches", data.project.simulations],
  ["Project · reanalysis across all branches", data.project.reanalysis_simulations],
  ["Project · Arena", data.arena_totals.simulations],
].forEach(([label, item]) => tableRow("budget-table", [label, integer(item.exact), integer(item.estimated), item.counts.unknown]));
data.gaps.forEach(gap => add(get("gaps"), "li", gap));
if (!data.gaps.length) add(get("gaps"), "li", "No unresolved references in the recorded ancestry.");

get("component").addEventListener("change", () => drawStrength());
get("scope").addEventListener("change", () => drawStrength());
get("scale").addEventListener("change", () => drawStrength());
get("zoom-narrow").addEventListener("click", () => strength.zoom(.65));
get("zoom-wide").addEventListener("click", () => strength.zoom(1.5));
get("zoom-reset").addEventListener("click", () => strength.reset());
get("efficiency-unit").addEventListener("change", drawEfficiency);
get("compute-metric").addEventListener("change", drawCompute);
get("time-axis").addEventListener("change", () => { drawCompute(); drawConfig(); });
get("config-metric").addEventListener("change", drawConfig);
drawStrength();
drawCompute();
drawConfig();
