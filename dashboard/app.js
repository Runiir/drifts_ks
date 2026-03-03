const state = {
  sessionId: null,
  timer: null,
};

const colors = {
  live: "#4fd1c5",
  control: "#f59e0b",
  ink: "#132238",
  grid: "rgba(19, 34, 56, 0.14)",
  paper: "#fffaf1",
  current: "#1b8a7a",
  baseline: "#d1495b",
};

const elements = {
  startButton: document.getElementById("startButton"),
  trafficCount: document.getElementById("trafficCount"),
  ksReject: document.getElementById("ksReject"),
  crossEdges: document.getElementById("crossEdges"),
  components: document.getElementById("components"),
  headline: document.getElementById("headline"),
  meanDistance: document.getElementById("meanDistance"),
  medianP: document.getElementById("medianP"),
  overlapRatio: document.getElementById("overlapRatio"),
  eigengap: document.getElementById("eigengap"),
  evidenceTable: document.getElementById("evidenceTable"),
  scalarChart: document.getElementById("scalarChart"),
  topologyChart: document.getElementById("topologyChart"),
  projectionChart: document.getElementById("projectionChart"),
};

function format(value, digits = 3) {
  return Number(value).toFixed(digits);
}

function drawAxes(ctx, width, height, yMin, yMax, ticks) {
  const pad = { top: 18, right: 22, bottom: 32, left: 48 };
  const innerWidth = width - pad.left - pad.right;
  const innerHeight = height - pad.top - pad.bottom;

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = colors.paper;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = colors.grid;
  ctx.lineWidth = 1;
  ctx.font = "12px 'IBM Plex Mono', 'Courier New', monospace";
  ctx.fillStyle = colors.ink;

  for (let i = 0; i <= ticks; i += 1) {
    const ratio = i / ticks;
    const y = pad.top + innerHeight * ratio;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const value = yMax - (yMax - yMin) * ratio;
    ctx.fillText(value.toFixed(2), 8, y + 4);
  }

  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.strokeStyle = colors.ink;
  ctx.stroke();

  return {
    pad,
    innerWidth,
    innerHeight,
    projectX(index, count) {
      if (count <= 1) {
        return pad.left;
      }
      return pad.left + (index / (count - 1)) * innerWidth;
    },
    projectY(value) {
      if (yMax === yMin) {
        return pad.top + innerHeight / 2;
      }
      return pad.top + ((yMax - value) / (yMax - yMin)) * innerHeight;
    },
  };
}

function drawSeriesChart(canvas, liveSeries, controlSeries, keys) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const values = [];
  [liveSeries, controlSeries].forEach((series) => {
    series.forEach((point) => {
      keys.forEach((entry) => values.push(point[entry.key]));
    });
  });
  const yMin = Math.min(...values, 0);
  const yMax = Math.max(...values, 1);
  const axes = drawAxes(ctx, width, height, yMin, yMax, 4);

  keys.forEach((entry) => {
    [
      { series: controlSeries, color: colors.control, dash: [8, 6] },
      { series: liveSeries, color: colors.live, dash: [] },
    ].forEach(({ series, color, dash }) => {
      ctx.beginPath();
      ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.lineWidth = entry.width || 2;
      series.forEach((point, index) => {
        const x = axes.projectX(index, series.length);
        const y = axes.projectY(point[entry.key]);
        if (index === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
      ctx.setLineDash([]);
    });
  });

  ctx.font = "18px 'IBM Plex Mono', 'Courier New', monospace";
  ctx.fillStyle = colors.ink;
  liveSeries.forEach((point, index) => {
    const x = axes.projectX(index, liveSeries.length);
    if (index < liveSeries.length - 1) {
      return;
    }
    ctx.fillText(`${point.window_size} pts`, x - 22, height - 10);
  });

  ctx.font = "18px 'IBM Plex Mono', 'Courier New', monospace";
  const legendItems = keys.map((entry) => ({
    ...entry,
    width: 16 + 12 + ctx.measureText(entry.label).width,
  }));
  const totalLegendWidth =
    legendItems.reduce((sum, entry) => sum + entry.width, 0) + (legendItems.length - 1) * 18;
  let legendX = Math.max(axes.pad.left, width - axes.pad.right - totalLegendWidth);

  legendItems.forEach((entry) => {
    ctx.fillStyle = entry.labelColor;
    ctx.fillRect(legendX, 12, 16, 16);
    ctx.fillStyle = colors.ink;
    ctx.fillText(entry.label, legendX + 28, 27);
    legendX += entry.width + 18;
  });
}

function withNormalizedMetric(series, key, normalizedKey, divisor) {
  return series.map((point) => ({
    ...point,
    [normalizedKey]: divisor === 0 ? 0 : point[key] / divisor,
  }));
}

function drawProjection(canvas, projection) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fffaf1";
  ctx.fillRect(0, 0, width, height);

  const allPoints = [...projection.reference, ...projection.current];
  const xs = allPoints.map((point) => point[0]);
  const ys = allPoints.map((point) => point[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const pad = 36;
  const projectX = (value) => pad + ((value - minX) / ((maxX - minX) || 1)) * (width - pad * 2);
  const projectY = (value) =>
    height - pad - ((value - minY) / ((maxY - minY) || 1)) * (height - pad * 2);

  ctx.strokeStyle = colors.grid;
  ctx.beginPath();
  ctx.moveTo(pad, height / 2);
  ctx.lineTo(width - pad, height / 2);
  ctx.moveTo(width / 2, pad);
  ctx.lineTo(width / 2, height - pad);
  ctx.stroke();

  projection.reference.forEach((point) => {
    ctx.fillStyle = "rgba(209, 73, 91, 0.72)";
    ctx.beginPath();
    ctx.arc(projectX(point[0]), projectY(point[1]), 4, 0, Math.PI * 2);
    ctx.fill();
  });

  projection.current.forEach((point) => {
    ctx.fillStyle = "rgba(27, 138, 122, 0.78)";
    ctx.beginPath();
    ctx.arc(projectX(point[0]), projectY(point[1]), 4, 0, Math.PI * 2);
    ctx.fill();
  });

  const projectionLegend = [
    { label: "reference baseline", color: colors.baseline },
    { label: "live topology drift", color: colors.current },
  ];
  ctx.font = "16px 'IBM Plex Mono', 'Courier New', monospace";
  const legendWidths = projectionLegend.map(
    (entry) => 16 + 12 + ctx.measureText(entry.label).width,
  );
  const totalWidth = legendWidths.reduce((sum, widthValue) => sum + widthValue, 0) + 20;
  let legendX = Math.max(36, width - totalWidth - 20);
  projectionLegend.forEach((entry, index) => {
    ctx.fillStyle = entry.color;
    ctx.fillRect(legendX, 10, 16, 16);
    ctx.fillStyle = colors.ink;
    ctx.fillText(entry.label, legendX + 28, 24);
    legendX += legendWidths[index] + 20;
  });
}

function renderEvidence(live, control) {
  elements.evidenceTable.innerHTML = `
    <div class="row"><span>Mean shift control L2 distance</span><strong>${format(control.mean_l2)}</strong></div>
    <div class="row"><span>Live topology drift L2 distance</span><strong>${format(live.mean_l2)}</strong></div>
    <div class="row"><span>Live KS reject ratio</span><strong>${format(live.ks_reject_ratio)}</strong></div>
    <div class="row"><span>Live cross-window edge ratio</span><strong>${format(live.cross_window_edge_ratio)}</strong></div>
    <div class="row"><span>Live same-window neighbor ratio</span><strong>${format(live.same_window_neighbor_ratio)}</strong></div>
    <div class="row"><span>Live connected components</span><strong>${live.component_count}</strong></div>
    <div class="row"><span>Live spectral entropy</span><strong>${format(live.laplacian_spectral_entropy)}</strong></div>
    <div class="row"><span>Live fragmentation eigengap</span><strong>${format(live.fragmentation_eigengap)}</strong></div>
  `;
}

function render(payload) {
  const liveSeries = payload.history;
  const controlSeries = payload.control_series.slice(0, liveSeries.length);
  const latest = payload.latest;
  const controlLatest = payload.control_latest;
  const meanL2Max = Math.max(...payload.control_series.map((point) => point.mean_l2), 1);
  const eigengapMax = Math.max(
    ...payload.history.map((point) => point.fragmentation_eigengap),
    ...payload.control_series.map((point) => point.fragmentation_eigengap),
    1,
  );
  const scalarLive = withNormalizedMetric(liveSeries, "mean_l2", "mean_l2_normalized", meanL2Max);
  const scalarControl = withNormalizedMetric(
    controlSeries,
    "mean_l2",
    "mean_l2_normalized",
    meanL2Max,
  );
  const topologyLive = withNormalizedMetric(
    liveSeries,
    "fragmentation_eigengap",
    "fragmentation_eigengap_normalized",
    eigengapMax,
  );
  const topologyControl = withNormalizedMetric(
    controlSeries,
    "fragmentation_eigengap",
    "fragmentation_eigengap_normalized",
    eigengapMax,
  );

  elements.trafficCount.textContent = latest.traffic;
  elements.ksReject.textContent = format(latest.ks_reject_ratio);
  elements.crossEdges.textContent = format(latest.cross_window_edge_ratio);
  elements.components.textContent = latest.component_count;
  elements.headline.textContent = payload.headline;
  elements.meanDistance.textContent = format(latest.mean_l2);
  elements.medianP.textContent = format(latest.ks_median_p_value);
  elements.overlapRatio.textContent = format(latest.local_overlap_ratio);
  elements.eigengap.textContent = format(latest.fragmentation_eigengap);

  drawSeriesChart(elements.scalarChart, scalarLive, scalarControl, [
    { key: "mean_l2_normalized", label: "mean L2 (norm.)", labelColor: "#c97a08" },
    { key: "ks_reject_ratio", label: "KS reject", labelColor: "#0b8f85", width: 3 },
  ]);

  drawSeriesChart(elements.topologyChart, topologyLive, topologyControl, [
    { key: "cross_window_edge_ratio", label: "cross edges", labelColor: "#c97a08" },
    {
      key: "fragmentation_eigengap_normalized",
      label: "eigengap",
      labelColor: "#0b8f85",
      width: 3,
    },
  ]);

  drawProjection(elements.projectionChart, payload.projection);
  renderEvidence(latest, controlLatest);

  if (payload.done && state.timer) {
    clearTimeout(state.timer);
    state.timer = null;
    elements.startButton.disabled = false;
    elements.startButton.textContent = "Run Simulation Again";
  }
}

async function pollStatus() {
  const response = await fetch(`/api/status?session=${state.sessionId}`);
  if (!response.ok) {
    throw new Error("Failed to load simulation status");
  }
  const payload = await response.json();
  render(payload);
  if (!payload.done) {
    state.timer = setTimeout(pollStatus, 700);
  }
}

async function startSimulation() {
  elements.startButton.disabled = true;
  elements.startButton.textContent = "Streaming…";
  const response = await fetch("/api/start", { method: "POST" });
  const payload = await response.json();
  state.sessionId = payload.session_id;
  if (state.timer) {
    clearTimeout(state.timer);
  }
  await pollStatus();
}

elements.startButton.addEventListener("click", () => {
  startSimulation().catch((error) => {
    console.error(error);
    elements.headline.textContent = "Failed to start the simulation. Check the server logs.";
    elements.startButton.disabled = false;
    elements.startButton.textContent = "Retry Simulation";
  });
});
