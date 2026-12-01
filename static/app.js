"use strict";

const plotConfig = { responsive: true, displaylogo: false };
const plotLayout = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "DM Sans, sans-serif", size: 10, color: "#657786" },
  margin: { l: 48, r: 16, t: 12, b: 42 },
  xaxis: { gridcolor: "#edf1f3", zerolinecolor: "#dce5e9", linecolor: "#dce5e9" },
  yaxis: { gridcolor: "#edf1f3", zerolinecolor: "#dce5e9", linecolor: "#dce5e9" },
  legend: { orientation: "h", y: 1.13, x: 0, font: { size: 9 } },
};

let recordings = [];
let historyRuns = [];
let selectedRecordingId = "";
let latestAnalysis = null;

const byId = (id) => document.getElementById(id);

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`The server returned an unreadable response (${response.status}).`);
  }
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status}).`);
  }
  return payload;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function formatNumber(value, digits = 3) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function formatTimestamp(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? String(value)
    : date.toLocaleString([], { dateStyle: "short", timeStyle: "short" });
}

function setImportStatus(message, visible = true) {
  byId("importStatus").hidden = !visible;
  byId("importStatusText").textContent = message;
}

async function loadSettings() {
  const settings = await requestJson("/api/settings");
  byId("samplingRate").value = settings.sampling_rate_hz;
  byId("sensorSpacing").value = settings.sensor_spacing_m;
  byId("frequencyThreshold").value = settings.frequency_threshold_hz;
  byId("harmonicBandwidth").value = settings.harmonic_bandwidth_hz;
  byId("waveSpeed").textContent = `${settings.wave_speed_m_per_s} m/s`;
  byId("coherenceThreshold").textContent = settings.coherence_threshold;
  byId("welchSettings").textContent =
    `${settings.welch_segment_length.toLocaleString()} max · ${settings.welch_overlap * 100}% overlap`;
}

async function loadRecordings(preferredId = selectedRecordingId) {
  const response = await requestJson("/api/recordings");
  recordings = response.recordings;
  const select = byId("recordingSelect");
  select.replaceChildren();

  if (!recordings.length) {
    select.add(new Option("No CSV recordings found", ""));
    selectedRecordingId = "";
    byId("analyzeButton").disabled = true;
    byId("recordingMeta").innerHTML =
      '<span class="meta-placeholder">Import a Red Pitaya recording or add a CSV under data/ or a Test* folder.</span>';
    return;
  }

  for (const recording of recordings) {
    const option = new Option(
      `${recording.name} · ${recording.folder} · ${formatTimestamp(recording.modified)}`,
      recording.id,
    );
    select.add(option);
  }

  const nextId = recordings.some((recording) => recording.id === preferredId)
    ? preferredId
    : recordings[0].id;
  select.value = nextId;
  if (selectedRecordingId !== nextId || !byId("recordingMeta").dataset.loaded) {
    selectedRecordingId = nextId;
    await loadRecordingPreview(nextId);
  } else {
    selectedRecordingId = nextId;
  }
  byId("analyzeButton").disabled = false;
}

async function loadRecordingPreview(recordingId) {
  selectedRecordingId = recordingId;
  byId("analyzeButton").disabled = true;
  byId("recordingMeta").textContent = "Loading recording preview…";
  try {
    const samplingRate = encodeURIComponent(byId("samplingRate").value || "20000");
    const data = await requestJson(
      `/api/recording?id=${encodeURIComponent(recordingId)}&sampling_rate_hz=${samplingRate}`,
    );
    byId("recordingMeta").dataset.loaded = "true";
    byId("recordingMeta").innerHTML =
      `<strong>${escapeHtml(data.sample_count.toLocaleString())} samples</strong> · ` +
      `${formatNumber(data.duration_s, 3)} s`;
    byId("recordingDuration").innerHTML = `${formatNumber(data.duration_s, 2)}<small>s</small>`;
    byId("sampleCount").textContent = `${data.sample_count.toLocaleString()} samples`;
    renderRawChart(data);
  } catch (error) {
    byId("recordingMeta").textContent = error.message;
    byId("recordingMeta").dataset.loaded = "";
  } finally {
    byId("analyzeButton").disabled = false;
  }
}

function renderRawChart(data) {
  const traces = [
    {
      x: data.time_s,
      y: data.channel_1,
      type: "scatter",
      mode: "lines",
      name: "Channel 1",
      line: { color: "#087f82", width: 1.15 },
    },
    {
      x: data.time_s,
      y: data.channel_2,
      type: "scatter",
      mode: "lines",
      name: "Channel 2",
      line: { color: "#e0874b", width: 1.15 },
    },
  ];
  Plotly.react("rawChart", traces, {
    ...plotLayout,
    xaxis: { ...plotLayout.xaxis, title: { text: "Time (s)", standoff: 8 } },
    yaxis: { ...plotLayout.yaxis, title: { text: "Amplitude (V)", standoff: 8 } },
  }, plotConfig);
}

function analysisPayload() {
  const reference = byId("referenceDistance").value.trim();
  return {
    recording_id: selectedRecordingId,
    sampling_rate_hz: byId("samplingRate").value,
    sensor_spacing_m: byId("sensorSpacing").value,
    frequency_threshold_hz: byId("frequencyThreshold").value,
    harmonic_bandwidth_hz: byId("harmonicBandwidth").value,
    reference_distance_m: reference === "" ? null : reference,
  };
}

async function runAnalysis() {
  if (!selectedRecordingId) return;
  const button = byId("analyzeButton");
  button.disabled = true;
  byId("analysisStatus").textContent = "Calculating analysis and saving this run…";
  try {
    const result = await requestJson("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(analysisPayload()),
    });
    latestAnalysis = result;
    renderAnalysis(result);
    await loadHistory();
    byId("analysisStatus").textContent = "Analysis complete. Run saved to local history.";
  } catch (error) {
    byId("analysisStatus").textContent = error.message;
  } finally {
    button.disabled = !selectedRecordingId;
  }
}

function renderAnalysis(result) {
  byId("result-title").textContent = result.recording_name;
  byId("resultTag").textContent = `RUN ${result.history.run_id} · ${result.history.session_id}`;
  byId("resultTag").classList.add("complete");
  byId("estimatedDistance").innerHTML =
    `${formatNumber(result.estimated_distance_m)}<small>m</small>`;
  byId("peakDelay").innerHTML =
    `${formatNumber(result.peak_lag_s * 1000, 3)}<small>ms</small>`;
  byId("recordingDuration").innerHTML =
    `${formatNumber(result.duration_s, 2)}<small>s</small>`;
  byId("sampleCount").textContent = `${result.sample_count.toLocaleString()} samples`;
  byId("welchSettings").textContent =
    `${result.fixed_settings.welch_segment_length.toLocaleString()} samples · ${result.fixed_settings.welch_overlap * 100}% overlap`;
  if (result.reference_distance_m === null) {
    byId("referenceDifference").innerHTML = `—<small>m</small>`;
    byId("distanceFootnote").textContent =
      `From channel 2: ${formatNumber(result.estimated_distance_from_channel_2_m)} m`;
  } else {
    const difference = result.estimated_distance_m - result.reference_distance_m;
    byId("referenceDifference").innerHTML =
      `${difference >= 0 ? "+" : ""}${formatNumber(difference)}<small>m</small>`;
    byId("distanceFootnote").textContent =
      `From channel 2: ${formatNumber(result.estimated_distance_from_channel_2_m)} m`;
  }
  renderAnalysisCharts(result);
}

function renderAnalysisCharts(result) {
  const selectedFrequencies = result.frequency_hz.filter((_, index) => result.leak_band[index]);
  const selectedMagnitudes = result.cross_spectrum_magnitude.filter((_, index) => result.leak_band[index]);
  const threshold = result.fixed_settings.coherence_threshold;
  Plotly.react("spectrumChart", [
    {
      x: result.frequency_hz,
      y: result.cross_spectrum_magnitude,
      type: "scatter",
      mode: "lines",
      name: "Cross-spectrum magnitude",
      line: { color: "#41677d", width: 1.1 },
      yaxis: "y",
    },
    {
      x: result.frequency_hz,
      y: result.coherence,
      type: "scatter",
      mode: "lines",
      name: "Coherence",
      line: { color: "#df8a50", width: 1.4 },
      yaxis: "y2",
    },
    {
      x: selectedFrequencies,
      y: selectedMagnitudes,
      type: "scatter",
      mode: "markers",
      name: "Selected leak band",
      marker: { color: "#087f82", size: 3 },
      yaxis: "y",
    },
  ], {
    ...plotLayout,
    margin: { l: 48, r: 45, t: 20, b: 42 },
    xaxis: { ...plotLayout.xaxis, title: { text: "Frequency (Hz)" }, range: [0, Math.min(5000, result.settings.sampling_rate_hz / 2)] },
    yaxis: { ...plotLayout.yaxis, title: { text: "Magnitude" } },
    yaxis2: { title: "Coherence", overlaying: "y", side: "right", range: [0, 1], showgrid: false },
    shapes: [{
      type: "line",
      x0: 0,
      x1: Math.min(5000, result.settings.sampling_rate_hz / 2),
      y0: threshold,
      y1: threshold,
      yref: "y2",
      line: { color: "#df8a50", width: 1, dash: "dot" },
    }],
  }, plotConfig);

  Plotly.react("correlationChart", [
    {
      x: result.lag_ms,
      y: result.correlation,
      type: "scatter",
      mode: "lines",
      name: "Correlation",
      line: { color: "#41677d", width: 1.15 },
    },
    {
      x: result.lag_ms,
      y: result.envelope,
      type: "scatter",
      mode: "lines",
      name: "Envelope",
      line: { color: "#df8a50", width: 1.4 },
    },
  ], {
    ...plotLayout,
    xaxis: { ...plotLayout.xaxis, title: { text: "Lag (ms)" } },
    yaxis: { ...plotLayout.yaxis, title: { text: "Correlation" } },
  }, plotConfig);
}

async function importLatest() {
  const button = byId("importLatest");
  button.disabled = true;
  setImportStatus("Checking Red Pitaya, downloading, and converting the latest recording…");
  try {
    const imported = await requestJson("/api/import/latest", { method: "POST" });
    await loadRecordings(imported.recording_id);
    const warningText = imported.warnings.length
      ? ` Imported with ${imported.warnings.length} validation warning(s).`
      : " Imported and validated.";
    setImportStatus(`${imported.name} · ${imported.sample_count.toLocaleString()} samples.${warningText}`);
  } catch (error) {
    setImportStatus(error.message);
  } finally {
    button.disabled = false;
  }
}

function historyValue(run, key) {
  const value = run[key];
  return value === null || value === undefined || value === "" ? null : value;
}

function renderHistory(runs) {
  historyRuns = runs;
  const body = byId("historyBody");
  if (!runs.length) {
    body.innerHTML = '<tr><td class="empty-table" colspan="9">No analysis runs have been saved yet.</td></tr>';
    byId("comparisonStatus").textContent = "Choose at least two runs to compare.";
    byId("compareButton").disabled = true;
    return;
  }

  body.innerHTML = runs.map((run, index) => {
    const reference = historyValue(run, "reference_distance_m");
    const estimate = historyValue(run, "estimated_distance_m");
    return `<tr>
      <td><input class="compare-checkbox" type="checkbox" data-index="${index}" aria-label="Select run ${escapeHtml(run.run_id)} for comparison"></td>
      <td>${escapeHtml(run.run_id)} · ${escapeHtml(formatTimestamp(run.timestamp))}</td>
      <td title="${escapeHtml(run.recording)}">${escapeHtml(run.recording || "—")}</td>
      <td>${formatNumber(run.sampling_rate_hz, 0)} Hz</td>
      <td>${formatNumber(run.sensor_spacing_m, 2)} m</td>
      <td>${formatNumber(run.frequency_threshold_hz, 0)} Hz</td>
      <td>${formatNumber(run.harmonic_bandwidth_hz, 2)} Hz</td>
      <td><strong>${formatNumber(estimate)} m</strong></td>
      <td>${reference === null ? "—" : `${formatNumber(reference)} m`}</td>
    </tr>`;
  }).join("");

  body.querySelectorAll(".compare-checkbox").forEach((checkbox) => {
    checkbox.addEventListener("change", updateCompareAvailability);
  });
  updateCompareAvailability();
}

async function loadHistory() {
  try {
    const response = await requestJson("/api/history");
    renderHistory(response.runs);
  } catch (error) {
    byId("historyBody").innerHTML =
      `<tr><td class="empty-table" colspan="9">${escapeHtml(error.message)}</td></tr>`;
  }
}

function selectedHistoryRuns() {
  const indices = [...document.querySelectorAll(".compare-checkbox:checked")]
    .map((checkbox) => Number(checkbox.dataset.index));
  return indices.map((index) => historyRuns[index]).filter(Boolean);
}

function updateCompareAvailability() {
  const count = selectedHistoryRuns().length;
  byId("compareButton").disabled = count < 2;
  byId("comparisonStatus").textContent = count < 2
    ? "Choose at least two runs to compare."
    : `${count} runs selected.`;
}

function compareSelected() {
  const selected = selectedHistoryRuns();
  if (selected.length < 2) return;
  byId("comparisonWrap").hidden = false;
  const labels = selected.map((run) =>
    `Run ${run.run_id} · ${String(run.recording || "").split("/").pop()}`,
  );
  const estimates = selected.map((run) => Number(run.estimated_distance_m));
  const references = selected.map((run) => {
    const value = historyValue(run, "reference_distance_m");
    return value === null ? null : Number(value);
  });
  const hasReferences = references.some((value) => value !== null);
  const traces = [{
    x: labels,
    y: estimates,
    type: "bar",
    name: "Estimated location",
    marker: { color: "#087f82" },
    hovertemplate: "%{x}<br>Estimate: %{y:.3f} m<extra></extra>",
  }];
  if (hasReferences) {
    traces.push({
      x: labels,
      y: references,
      type: "scatter",
      mode: "markers",
      name: "Entered reference",
      marker: { color: "#e0874b", size: 11, symbol: "diamond" },
      hovertemplate: "%{x}<br>Reference: %{y:.3f} m<extra></extra>",
    });
  }
  Plotly.react("comparisonChart", traces, {
    ...plotLayout,
    barmode: "group",
    xaxis: { ...plotLayout.xaxis, tickangle: -20 },
    yaxis: { ...plotLayout.yaxis, title: { text: "Distance (m)" } },
  }, plotConfig);
  byId("comparisonWrap").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

byId("recordingSelect").addEventListener("change", (event) => {
  byId("recordingMeta").dataset.loaded = "";
  loadRecordingPreview(event.target.value);
});
byId("samplingRate").addEventListener("change", () => {
  if (selectedRecordingId) loadRecordingPreview(selectedRecordingId);
});
byId("analyzeButton").addEventListener("click", runAnalysis);
byId("importLatest").addEventListener("click", importLatest);
byId("compareButton").addEventListener("click", compareSelected);

async function initialize() {
  try {
    await loadSettings();
    await Promise.all([loadRecordings(""), loadHistory()]);
  } catch (error) {
    byId("analysisStatus").textContent = error.message;
  }
}

initialize();
