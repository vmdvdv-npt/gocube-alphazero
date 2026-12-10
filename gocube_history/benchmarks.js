const benchmarks = data.benchmarks;
const benchmarkSeries = [...benchmarks.external, ...benchmarks.gocube];
const benchmarkMarker = benchmarks.marker?.known;
const benchmarkCharts = Object.fromEntries(["curve", "rate", "slow", "near"].map(key => [key, new Chart("benchmark-" + key)]));
const benchmarkDefault = "rgsc-scratch-az";
const budgetKinds = {counted: "counted", nominal: "nominal", derived_estimate: "reconstructed / proxy"};
const inBillions = value => decimal(value / 1e9) + "B";
const searchLabel = "Cumulative self-play MCTS simulations (billions)";
const noRates = "No comparable simulation-based Elo intervals for this series.";
const rateDescription = {
  "100m": "Elo per 100M simulations",
  "1b": "Elo per 1B simulations",
  doubling: "Elo per doubling"
};

function renderBenchmarkBudgets() {
  const known = benchmarkSeries.filter(series => series.simulation_total != null);
  const max = Math.max(1, benchmarkMarker ?? 0, ...known.map(series => series.simulation_total));
  const sims = benchmarks.totals.simulations;
  const games = benchmarks.totals.games.known;
  const moves = benchmarks.totals.moves.known;
  const go = {name: "GoCube · " + name(benchmarks.latest), stage: "scratch",
    simulation_total: benchmarkMarker,
    budget: {kind: sims.estimated > 0 ? "derived_estimate" : "counted"},
    totals: {selfplay_games: games, selfplay_positions: moves}, current: true};
  for (const series of [go, ...benchmarks.external]) {
    const row = add(get("benchmark-" + series.stage), "div", "");
    row.className = "budget-row" + (series.current ? " current" : "");
    const total = series.simulation_total;
    const value = total == null ? "search budget unknown" : `${inBillions(total)} · ${budgetKinds[series.budget.kind]}`;
    add(row, "strong", `${series.name} · ${value}`);
    if (total != null) {
      const meter = add(row, "meter", "");
      meter.max = max;
      meter.value = total;
      meter.setAttribute("aria-label", `${series.name}: ${value}`);
    }
    const counters = series.totals;
    const facts = [];
    if (counters.selfplay_games != null) facts.push(integer(counters.selfplay_games) + " games");
    if (counters.selfplay_positions != null) facts.push(integer(counters.selfplay_positions) + (series.current ? " moves" : " accepted positions"));
    if (counters.selfplay_target_positions != null) facts.push(integer(counters.selfplay_target_positions) + " target positions");
    if (counters.selfplay_frames != null) facts.push(integer(counters.selfplay_frames) + " frames");
    if (counters.nominal_simulations_per_move != null) facts.push(counters.nominal_simulations_per_move + " configured sims/move");
    if (counters.gpu_hours) facts.push(`≈${counters.gpu_hours.value} ${counters.gpu_hours.accelerator} GPU-hours`);
    if (counters.pretraining_gpu_hours) facts.push(`≈${counters.pretraining_gpu_hours} GPU-hours of prior training`);
    if (series.current && sims.counts.unknown) facts.push(`${sims.counts.unknown} missing inputs`);
    add(row, "div", facts.join(" · "));
  }
}

function observation(series, point, useSims) {
  const axis = point.sims == null ? "Simulation budget unknown" : `${integer(point.sims)} simulations`;
  const bounds = point.lo == null ? "" : ` (${decimal(point.lo)} to ${decimal(point.hi)})`;
  const settings = point.key ? configText(history.get(point.key)) : series.model;
  const estimate = point.strength == null ? " · published limit" : "";
  const count = point.positions == null ? "" : ` · ${integer(point.positions)} accepted positions`;
  return {
    x: useSims ? point.sims ?? NaN : point.x, y: point.y, lo: point.lo, hi: point.hi,
    partial: point.partial || point.strength == null,
    label: `${series.name}\n${point.checkpoint ?? integer(point.x) + " " + series.original_unit} · ${axis}${count}\n` +
      `${series.metric}: ${decimal(point.y)}${bounds}${estimate}\n${settings}\n${series.point_source}`
  };
}

function earlyWindows(series) {
  return series.intervals.filter(item => item.values["1b"] > 0 && item.start > 0).slice(0, 3);
}

function boundsText(interval) {
  return `${inBillions(interval.start)}–${inBillions(interval.end)}`;
}

function updateBenchmarkEarly(series) {
  get("benchmark-early").replaceChildren();
  select("benchmark-early", Object.fromEntries(earlyWindows(series).map((item, i) => [i, boundsText(item)])));
  get("benchmark-early").disabled = !earlyWindows(series).length;
}

function drawBenchmarkRates(series, log) {
  const unit = get("benchmark-unit").value;
  const slider = get("benchmark-early");
  const base = earlyWindows(series)[Number(slider.value)];
  const items = series.intervals.filter(item => Number.isFinite(item.values[unit]));
  const ratePoints = items.map(item => {
    const [lo, hi] = item.bounds?.[unit] ?? [];
    return {x: (item.start + item.end) / 2, y: item.values[unit], lo, hi,
      span: log && !item.start ? undefined : [item.start, item.end],
      label: `${item.first} → ${item.last} · ${boundsText(item)}\n${decimal(item.values[unit])} ${rateDescription[unit]}`};
  });
  const options = {formatX: x => decimal(x / 1e9), xlabel: searchLabel, log, empty: noRates};
  benchmarkCharts.rate.set(ratePoints, {...options, baseline: 0});
  get("benchmark-rate-note").textContent = series.intervals.length ?
    (series.min_checkpoints ?
      `${rateDescription[unit]}. Non-overlapping windows span at least ${series.min_checkpoints} observations and ${millions(series.min_span_simulations)}M simulations. Each uses endpoint ΔElo. Doubling requires a positive starting budget.` :
      `${rateDescription[unit]}. GoCube intervals use the existing Arena-component analysis and its 95% intervals.`) : noRates;
  const earlyRate = base?.values["1b"];
  const slowdown = earlyRate ? series.intervals.filter(item => item.start >= base.start).map(item => {
    const ratio = item.values["1b"] / earlyRate;
    return {x: (item.start + item.end) / 2, y: ratio, span: [item.start, item.end],
      label: `${boundsText(item)} · ${percent(ratio)} of early rate` +
        (ratio > 0 ? ` · ${decimal(1 / ratio)}× early rate divided by local rate` : " · zero or negative growth")};
  }) : [];
  benchmarkCharts.slow.set(slowdown, {...options, baseline: 1, formatY: percent,
    empty: "No positive early reference and subsequent simulation intervals."});
  get("benchmark-slow-note").textContent = base ?
    `Window ${boundsText(base)} sets 100% at ${decimal(earlyRate)} Elo per billion. Signed rates preserve declines. The menu tests sensitivity to the first three positive eligible windows.` :
    "A positive early eligible window is required for the ratio.";
}

function drawAroundBudget(selected, options, points) {
  const available = Number.isFinite(benchmarkMarker) && benchmarkMarker > 0;
  const comparable = available && selected.stage === "scratch" && selected.budget;
  const band = available ? [benchmarkMarker * .7, benchmarkMarker * 1.3] : [];
  const nearby = comparable ? points.filter(point => point.x >= band[0] && point.x <= band[1]) : [];
  benchmarkCharts.near.set(nearby, comparable ? {...options, domain: band, highlight: band,
    empty: "This series has no observations in the displayed budget window."} :
    {empty: "This series has no compatible from-scratch search axis."});
  get("benchmark-near-note").textContent = available ?
    `GoCube ${name(benchmarks.latest)} · ${inBillions(benchmarkMarker)} ${benchmarks.marker.counts.unknown ? "recovered subtotal" : "recovered simulations"}. Window ±30%. The table uses observed endpoints inside the window and reports later growth from the first observation at or above the marker.` :
    "The selected GoCube lineage has no recovered search marker.";
  const table = get("benchmark-near-table");
  table.replaceChildren();
  if (!available) return;
  const currentArena = benchmarks.gocube.filter(item => item.points.some(p => p.sims >= band[0]));
  const comparableSeries = [...benchmarks.external.filter(item => item.rates && item.stage === "scratch"), ...currentArena];
  for (const series of comparableSeries) {
    const observed = series.points.filter(p => p.strength != null && p.sims != null && !p.partial);
    const within = observed.filter(p => p.sims >= band[0] && p.sims <= band[1]);
    const first = within[0], last = within[within.length - 1];
    const enough = first && within.length >= (series.min_checkpoints ?? 3) &&
      last.sims - first.sims >= (series.min_span_simulations ?? 1e8);
    // Published external series have one sampling protocol per curve. For
    // GoCube use prequalified intervals and keep Arena components independent.
    const local = enough && (series.rates || series.intervals.some(a => a.start >= first.sims && a.end <= last.sims));
    const delta = local ? last.strength - first.strength : null;
    const rate = local ? delta * 1e9 / (last.sims - first.sims) : null;
    const early = earlyWindows(series)[series === selected ? Number(get("benchmark-early").value) : 0];
    const after = observed.filter(p => p.sims >= benchmarkMarker);
    const later = after.length >= (series.min_checkpoints ?? 3) && after[after.length - 1].sims - after[0].sims >= (series.min_span_simulations ?? 1e8);
    const fmt = value => value == null ? "—" : decimal(value);
    tableRow("benchmark-near-table", [
      series.name,
      local ? `${inBillions(first.sims)}–${inBillions(last.sims)} · ${within.length} points` : "Insufficient observations",
      fmt(delta), fmt(rate), early && rate != null ? percent(rate / early.values["1b"]) : "—",
      later ? `${fmt(after[after.length - 1].strength - after[0].strength)} Elo through ${inBillions(after[after.length - 1].sims)}` : "Insufficient observations"
    ]);
  }
}

function drawBenchmarks() {
  const series = benchmarkSeries.find(item => item.id === get("benchmark-series").value);
  if (!series) return;
  const useSims = Boolean(series.budget);
  const canMark = useSims && series.stage === "scratch" && Number.isFinite(benchmarkMarker);
  const log = get("benchmark-scale").value === "log";
  const markers = canMark ? [benchmarkMarker] : [];
  const xlabel = useSims ? (series.stage === "continued" ? "Additional self-play MCTS simulations (billions)" : searchLabel) : series.original_unit;
  const options = {formatX: useSims ? x => decimal(x / 1e9) : integer, xlabel,
    log, markers, connect: true, dot: series.points.length > 70 ? 2 : 4};
  const points = series.points.map(point => observation(series, point, useSims));
  benchmarkCharts.curve.set(points, {...options, anchors: markers});
  get("benchmark-metadata").textContent = `${series.model}. ${series.protocol ?? series.metric} ${series.limits}`;
  const sources = get("benchmark-sources");
  sources.replaceChildren();
  if (series.source) {
    add(sources, "a", `${series.source.title} · ${series.figure}`).href = series.source.url;
    add(sources, "span", " · ");
  }
  add(sources, "a", series.quality.replaceAll("_", " ") + " points").href = series.point_source;
  const rateType = series.budget ? `${budgetKinds[series.budget.kind]} axis · ${series.budget.formula}.` :
    "Original horizontal unit shown because a simulation conversion is unavailable.";
  get("benchmark-curve-note").textContent = `${series.metric} · ${series.points.length} observations. ${series.interval ?? "No published uncertainty band"}. ${rateType}` +
    (log ? " The logarithmic axis omits zero-budget points." : "") +
    (canMark ? ` Amber marks GoCube at ${inBillions(benchmarkMarker)}.` : "");
  drawBenchmarkRates(series, log);
  drawAroundBudget(series, options, points);
}

renderBenchmarkBudgets();
select("benchmark-series", Object.fromEntries(benchmarkSeries.map(series => [
  series.id, series.name + (series.stage === "continued" ? " · continuation" : "")
])));
if (benchmarkSeries.some(series => series.id === benchmarkDefault)) get("benchmark-series").value = benchmarkDefault;
function changeBenchmarkSeries() {
  const series = benchmarkSeries.find(item => item.id === get("benchmark-series").value);
  if (!series) return;
  updateBenchmarkEarly(series);
  drawBenchmarks();
}
get("benchmark-series").addEventListener("change", changeBenchmarkSeries);
for (const id of ["benchmark-scale", "benchmark-unit", "benchmark-early"]) get(id).addEventListener("change", drawBenchmarks);
changeBenchmarkSeries();
