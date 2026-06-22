let chart;
let currentJobId, currentSortId, currentPrepId, currentThinId;
let currentSortSkipReview = false;

// Chart.js cannot read CSS custom properties, so these hex values mirror the
// design tokens in style.css. Keep them in sync if the palette changes.
const CHART_COLORS = {
  grid: '#2c2f36',        // mirrors --border
  tick: '#9aa0a6',        // mirrors --muted
  legend: '#e6e7e9',      // mirrors --text
  trainLoss: '#e0883a',   // mirrors --warn (azure/amber accent line)
  valLoss: '#d6504a',     // mirrors --danger
  valAcc: '#3fb98c',      // mirrors --success
};

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  return r.json();
}

// Disable a button, swap to a busy label while asyncFn runs, then restore the
// original label and enabled state in finally. Defensive when btnEl is null.
async function withBusy(btnEl, busyLabel, asyncFn) {
  let prevLabel, prevDisabled;
  if (btnEl) {
    prevLabel = btnEl.textContent;
    prevDisabled = btnEl.disabled;
    btnEl.disabled = true;
    btnEl.textContent = busyLabel;
  }
  try {
    return await asyncFn();
  } finally {
    if (btnEl) {
      btnEl.textContent = prevLabel;
      btnEl.disabled = prevDisabled;
    }
  }
}

// Resolve the button that fired an inline onclick handler. Inline handlers
// receive `event` implicitly; fall back to the focused element.
function evtBtn() {
  const e = typeof event !== 'undefined' ? event : null;
  return (e && (e.currentTarget || e.target)) || document.activeElement || null;
}

// On load, mark the header/stepper anchor matching the current path as active.
function setActiveNav() {
  const path = location.pathname;
  document.querySelectorAll('header a[href], .stepper a[href], nav a[href]').forEach(a => {
    const href = a.getAttribute('href');
    if (!href) return;
    const match = href === '/' ? path === '/' : (path === href || path.startsWith(href + '/'));
    if (match) { a.classList.add('active'); a.setAttribute('aria-current', 'page'); }
    else { a.classList.remove('active'); a.removeAttribute('aria-current'); }
  });
}

async function loadDevice() {
  const el = document.getElementById('device-badge');
  if (!el) return;
  try { const d = await api('/api/device');
    el.textContent = d.device === 'cuda' ? `GPU: ${d.name}` : 'CPU';
  } catch (e) { el.textContent = 'Device unavailable'; }
}

// Reset the Train right column so stale results never persist across folders.
function resetTrainColumn() {
  const ph = document.getElementById('step-train-placeholder');
  if (ph) { ph.classList.remove('hidden'); ph.style.display = ''; }
  const train = document.getElementById('step-train');
  if (train) { train.classList.add('hidden'); train.style.display = 'none'; }
  for (const id of ['progress-text', 'warnings', 'metrics-grid']) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = '';
  }
}

async function scan() {
  const btn = evtBtn();
  const data_dir = document.getElementById('data_dir').value.trim();
  const result = document.getElementById('scan-result');
  if (!data_dir) {
    if (result) result.innerHTML = `<p class="warn">Warning: enter a data folder (one subfolder per class) before scanning.</p>`;
    return;
  }
  await withBusy(btn, 'Scanning...', async () => {
    try {
      const res = await api('/api/scan', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({data_dir})});
      // Fresh scan: clear any prior live-training output in the right column.
      resetTrainColumn();
      let html = `<p>Found ${res.total} images in ${res.class_names.length} classes:</p><ul>`;
      for (const c of res.class_names) html += `<li>${c}: ${res.counts[c]}</li>`;
      html += '</ul>';
      for (const w of res.warnings) html += `<p class="warn">Warning: ${w}</p>`;
      if (result) result.innerHTML = html;
      const goal = document.getElementById('step-goal');
      const action = document.getElementById('step-train-action');
      // Reveal the goal and train steps together only when the scan succeeds, so
      // the left column never shows "1 ... 3" with a gap before scanning.
      const blocked = (res.errors && res.errors.length) || !res.class_names.length;
      if (goal) goal.style.display = blocked ? 'none' : 'block';
      if (action) action.classList.toggle('hidden', blocked);
    } catch (e) {
      if (result) result.innerHTML = `<p class="warn">Error: ${e.message}</p>`;
      const goal = document.getElementById('step-goal');
      if (goal) goal.style.display = 'none';
      const action = document.getElementById('step-train-action');
      if (action) action.classList.add('hidden');
    }
  });
}

function overrides() {
  const o = {};
  const e = document.getElementById('adv_epochs').value; if (e) o.epochs = +e;
  const b = document.getElementById('adv_batch').value; if (b) o.batch_size = +b;
  const lr = document.getElementById('adv_lr').value; if (lr) o.lr = +lr;
  const a = document.getElementById('adv_arch').value; if (a) o.arch = a;
  const w = document.getElementById('adv_workers').value; if (w !== '') o.num_workers = +w;
  if (document.getElementById('adv_class_weighted').checked) o.class_weighted = true;
  return o;
}

function trainError(msg) {
  const zone = document.getElementById('train-error');
  if (zone) zone.innerHTML = msg ? `<div class="warn" role="alert">Error: ${msg}</div>` : '';
}

async function startTraining() {
  const btn = evtBtn();
  trainError('');
  const checked = document.querySelector('input[name=preset]:checked');
  const data_dir = document.getElementById('data_dir').value.trim();
  if (!data_dir) { trainError('enter a data folder (one subfolder per class) before training.'); return; }
  if (!checked) { trainError('pick a goal (Fast, Balanced, or Best) before training.'); return; }
  const preset = checked.value;
  // Disable the start button up front; it is re-enabled by pollJob's terminal state.
  if (btn) { btn.disabled = true; btn.dataset.busyLabel = btn.textContent; btn.textContent = 'Training...'; }
  try {
    const res = await api('/api/jobs', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({data_dir, preset, overrides: overrides()})});
    const ph = document.getElementById('step-train-placeholder');
    if (ph) { ph.classList.add('hidden'); ph.style.display = 'none'; }
    const train = document.getElementById('step-train');
    if (train) { train.classList.remove('hidden'); train.style.display = 'block'; }
    currentJobId = res.job_id;
    const stop = document.getElementById('stop-train');
    if (stop) { stop.style.display = 'inline-block'; stop.disabled = false; }
    pollJob(res.job_id, btn);
  } catch (e) {
    trainError(e.message);
    if (btn) { btn.disabled = false; if (btn.dataset.busyLabel) btn.textContent = btn.dataset.busyLabel; }
  }
}

// Restore a start button after a long job reaches a terminal state.
function restoreStartBtn(btn) {
  if (!btn) return;
  btn.disabled = false;
  if (btn.dataset.busyLabel) { btn.textContent = btn.dataset.busyLabel; delete btn.dataset.busyLabel; }
}

async function stopTraining() {
  if (!currentJobId) return;
  const stop = document.getElementById('stop-train');
  if (stop) stop.disabled = true;
  try { await api(`/api/jobs/${currentJobId}/stop`, {method: 'POST'}); }
  catch (e) { if (stop) stop.disabled = false; }
}

function ensureChart() {
  if (chart) return chart;
  const ctx = document.getElementById('chart');
  const grid = CHART_COLORS.grid, tick = CHART_COLORS.tick;
  chart = new Chart(ctx, {
    type: 'line',
    data: {labels: [], datasets: [
      {label: 'train loss', data: [], borderColor: CHART_COLORS.trainLoss, backgroundColor: CHART_COLORS.trainLoss, yAxisID: 'loss', tension: 0.25, pointRadius: 2},
      {label: 'val loss', data: [], borderColor: CHART_COLORS.valLoss, backgroundColor: CHART_COLORS.valLoss, yAxisID: 'loss', tension: 0.25, pointRadius: 2},
      {label: 'val accuracy', data: [], borderColor: CHART_COLORS.valAcc, backgroundColor: CHART_COLORS.valAcc, yAxisID: 'acc', tension: 0.25, pointRadius: 2},
    ]},
    options: {
      animation: false, responsive: true, maintainAspectRatio: false,
      interaction: {mode: 'index', intersect: false},
      scales: {
        loss: {type: 'linear', position: 'left', beginAtZero: true,
               title: {display: true, text: 'loss', color: tick},
               ticks: {color: tick}, grid: {color: grid}},
        acc: {type: 'linear', position: 'right', min: 0, max: 1,
              title: {display: true, text: 'accuracy', color: tick},
              ticks: {color: tick}, grid: {drawOnChartArea: false}},
        x: {title: {display: true, text: 'epoch', color: tick},
            ticks: {color: tick}, grid: {color: grid}},
      },
      plugins: {legend: {labels: {color: CHART_COLORS.legend}}},
    },
  });
  return chart;
}

function banner(level, msg) { return `<div class="banner ${level}">${msg}</div>`; }

// Inspect the loss/grad/utilization history and surface plain-language warnings.
function diagnose(ev) {
  if (!ev || ev.length < 2) return '';
  const out = [];
  const last = ev[ev.length - 1];
  const tl = ev.map(e => e.train_loss);

  if (tl.some(v => v == null || !isFinite(v))) {
    out.push(banner('danger', 'Training loss is NaN or infinite — the run is diverging. Lower the learning rate.'));
  }

  // Overfitting: validation loss has climbed back above its best for a while.
  const vl = ev.filter(e => e.val_loss != null);
  if (vl.length >= 4) {
    let minV = Infinity, minIdx = 0;
    ev.forEach((e, i) => { if (e.val_loss != null && e.val_loss < minV) { minV = e.val_loss; minIdx = i; } });
    const sinceMin = (ev.length - 1) - minIdx;
    if (sinceMin >= 3 && last.val_loss > minV * 1.05) {
      out.push(banner('warn-level',
        `Overfitting: validation loss is ${((last.val_loss / minV - 1) * 100).toFixed(0)}% above its best (epoch ${ev[minIdx].epoch}) while training kept improving. The best weights are kept; consider stopping early or adding augmentation.`));
    }
  }

  // Generalization gap: val loss much higher than train loss.
  if (last.val_loss != null && last.train_loss > 0 &&
      last.val_loss > 2 * last.train_loss && last.val_loss - last.train_loss > 0.1) {
    out.push(banner('warn-level',
      `Large train/val gap (val loss ${last.val_loss.toFixed(3)} vs train ${last.train_loss.toFixed(3)}) — the model fits training data far better than it generalizes. More data or regularization may help.`));
  }

  // Underfitting: training loss flat and still high.
  if (ev.length >= 5) {
    const recent = tl.slice(-4);
    if (recent[0] - recent[recent.length - 1] < 0.01 && last.train_loss > 0.5) {
      out.push(banner('warn-level',
        'Underfitting: training loss has stopped falling and is still high. Try a higher learning rate, more epochs, or unfreezing the backbone.'));
    }
  }

  // Gradient health.
  if (last.grad_norm != null) {
    if (last.grad_norm > 1e3) {
      out.push(banner('warn-level',
        `Exploding gradients (norm ${last.grad_norm.toFixed(0)}). Consider gradient clipping or a lower learning rate.`));
    } else if (last.grad_norm > 0 && last.grad_norm < 1e-4) {
      out.push(banner('info',
        `Very small gradients (norm ${last.grad_norm.toExponential(1)}) — learning may have stalled (vanishing gradients).`));
    }
  }

  // Data-loading bottleneck.
  if (last.gpu_util != null && last.gpu_util < 50) {
    out.push(banner('info',
      `GPU utilization ${last.gpu_util}% — the GPU is waiting on data loading. More data-loader workers or prepared (resized) data would speed this up.`));
  }

  if (!out.length) {
    out.push(banner('ok', 'Healthy: training and validation loss are both improving, no overfitting detected.'));
  }
  return out.join('');
}

function metric(k, v) { return `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`; }

// Seconds -> compact "2m 05s" / "45s" for an epoch ETA.
function fmtEta(s) {
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), r = s % 60;
  return `${m}m ${String(r).padStart(2, '0')}s`;
}

// Show the learning rate as a plain decimal (0.0003), not 3.0e-4.
function fmtLr(v) {
  if (v === 0) return '0';
  return v.toFixed(6).replace(/0+$/, '').replace(/\.$/, '');
}

function renderMetrics(e) {
  if (!e) return '';
  const out = [];
  if (e.lr != null) out.push(metric('Learning rate', fmtLr(e.lr)));
  if (e.grad_norm != null) out.push(metric('Grad norm', e.grad_norm.toFixed(2)));
  if (e.throughput != null) out.push(metric('Throughput', `${e.throughput.toFixed(0)} img/s`));
  if (e.epoch_time_s != null) out.push(metric('Epoch time', `${e.epoch_time_s.toFixed(1)} s`));
  if (e.gpu_util != null) out.push(metric('GPU util', `${e.gpu_util}%`));
  if (e.gpu_mem_used_gb != null) out.push(metric('VRAM', `${e.gpu_mem_used_gb} / ${e.gpu_mem_total_gb} GB`));
  if (e.ram_used_gb != null) out.push(metric('RAM', `${e.ram_used_gb} / ${e.ram_total_gb} GB`));
  return out.join('');
}

async function pollJob(jobId, startBtn) {
  const c = ensureChart();
  const timer = setInterval(async () => {
    let s;
    try { s = await api(`/api/jobs/${jobId}`); }
    catch (e) {
      clearInterval(timer);
      const pt = document.getElementById('progress-text');
      if (pt) pt.innerHTML = '';
      trainError(`lost contact with the training job: ${e.message}`);
      const stop = document.getElementById('stop-train'); if (stop) stop.style.display = 'none';
      restoreStartBtn(startBtn);
      return;
    }
    const ev = s.events;
    c.data.labels = ev.map(e => e.epoch);
    c.data.datasets[0].data = ev.map(e => e.train_loss);
    c.data.datasets[1].data = ev.map(e => e.val_loss);
    c.data.datasets[2].data = ev.map(e => e.val_accuracy);
    c.update();
    const last = s.latest;
    let progressHtml = last
      ? `Epoch ${last.epoch}: val acc ${(last.val_accuracy * 100).toFixed(1)}% · train loss ${last.train_loss.toFixed(3)} · val loss ${(last.val_loss ?? 0).toFixed(3)}`
      : 'Starting...';
    const p = s.progress;
    if (s.status === 'running' && p && p.total_batches) {
      const pct = Math.round(100 * p.batch / p.total_batches);
      const eta = p.eta_s != null ? ` · ~${fmtEta(p.eta_s)} left` : '';
      progressHtml +=
        `<div class="epoch-progress">Epoch ${p.epoch}/${p.total_epochs} · batch ${p.batch}/${p.total_batches} (${pct}%)${eta}` +
        `<div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><div class="bar" style="width:${pct}%"></div></div></div>`;
    }
    document.getElementById('progress-text').innerHTML = progressHtml;
    document.getElementById('warnings').innerHTML = diagnose(ev);
    document.getElementById('metrics-grid').innerHTML = renderMetrics(last);
    if (s.status === 'succeeded') { clearInterval(timer); restoreStartBtn(startBtn); window.location = `/runs/${jobId}`; }
    if (s.status === 'cancelled') { clearInterval(timer);
      const stop = document.getElementById('stop-train'); if (stop) stop.style.display = 'none';
      document.getElementById('progress-text').innerHTML =
        `<span class="warn">Warning: training stopped.</span>`;
      restoreStartBtn(startBtn); }
    if (s.status === 'failed') { clearInterval(timer);
      const stop = document.getElementById('stop-train'); if (stop) stop.style.display = 'none';
      document.getElementById('progress-text').innerHTML =
        `<span class="warn">Error: training failed: ${s.error ? s.error.error : 'see the container logs (lines prefixed EPOCH/ERROR)'}</span>`;
      restoreStartBtn(startBtn); }
  }, 1000);
}

async function loadResults(runId) {
  const summary = document.getElementById('summary');
  try {
    const run = await api(`/api/runs/${runId}`);
    const m = run.metrics || {};
    let html = `<p>Accuracy: ${((m.accuracy||0)*100).toFixed(1)}%</p>`;
    if (m.per_class) { html += '<table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr>';
      for (const [k,v] of Object.entries(m.per_class))
        html += `<tr><td>${k}</td><td>${v.precision.toFixed(2)}</td><td>${v.recall.toFixed(2)}</td><td>${v.f1.toFixed(2)}</td></tr>`;
      html += '</table>'; }
    if (summary) summary.innerHTML = html;
  } catch (e) {
    if (summary) summary.innerHTML = `<p class="warn">Error: could not load results: ${e.message}</p>`;
  }
}

function renderPrediction(res) {
  let html = `<p>Prediction: <b>${res.class_name}</b> (${(res.confidence*100).toFixed(1)}%, ${res.inference_ms} ms)</p>`;
  for (const [k,v] of Object.entries(res.probabilities)) {
    const pct = (v*100).toFixed(0);
    html += `<div class="prob-row"><span>${k}</span>` +
      `<div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><div class="bar" style="width:${pct}%"></div></div>` +
      `<span>${(v*100).toFixed(1)}%</span></div>`;
  }
  document.getElementById('try-result').innerHTML = html;
}

async function tryUrl(runId) {
  const btn = evtBtn();
  const result = document.getElementById('try-result');
  const image_url = document.getElementById('try_url').value.trim();
  if (!image_url) { if (result) result.innerHTML = `<span class="warn">Warning: enter an image URL first.</span>`; return; }
  await withBusy(btn, 'Predicting...', async () => {
    try { renderPrediction(await api(`/api/runs/${runId}/predict`,
      {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({image_url})}));
    } catch (e) { if (result) result.innerHTML = `<span class="warn">Error: ${e.message}</span>`; }
  });
}

async function tryUpload(runId) {
  const btn = evtBtn();
  const result = document.getElementById('try-result');
  const f = document.getElementById('try_file').files[0];
  if (!f) { if (result) result.innerHTML = `<span class="warn">Warning: choose an image file first.</span>`; return; }
  const fd = new FormData(); fd.append('file', f);
  await withBusy(btn, 'Predicting...', async () => {
    try { renderPrediction(await api(`/api/runs/${runId}/predict-upload`, {method:'POST', body: fd}));
    } catch (e) { if (result) result.innerHTML = `<span class="warn">Error: ${e.message}</span>`; }
  });
}

// ---- Sort images page ----
async function loadSortRuns() {
  const sel = document.getElementById('sort_run');
  if (!sel) return;
  try {
    const runs = await api('/api/runs');
    const done = runs.filter(r => r.status === 'succeeded');
    if (!done.length) { sel.innerHTML = '<option value="">no completed runs yet</option>'; return; }
    sel.innerHTML = done.map(r =>
      `<option value="${r.id}">${r.id} (${r.num_classes} classes, acc ${((r.accuracy||0)*100).toFixed(0)}%)</option>`).join('');
  } catch (e) { sel.innerHTML = `<option value="">error: ${e.message}</option>`; }
}

async function startSort() {
  const btn = evtBtn();
  const done = document.getElementById('sort-done');
  const run_id = document.getElementById('sort_run').value;
  if (!run_id) { if (done) done.innerHTML = '<span class="warn">Warning: pick a trained model first.</span>'; return; }
  const source_dir = document.getElementById('sort_source').value.trim();
  if (!source_dir) { if (done) done.innerHTML = '<span class="warn">Warning: enter a source folder (images to classify).</span>'; return; }
  const out_dir = document.getElementById('sort_out').value.trim() || null;
  const threshold = parseFloat(document.getElementById('sort_threshold').value);
  if (isNaN(threshold) || threshold < 0 || threshold > 1) {
    if (done) done.innerHTML = '<span class="warn">Warning: confidence threshold must be a number between 0 and 1.</span>';
    return;
  }
  const skip_review = document.getElementById('sort_skip_review').checked;
  currentSortSkipReview = skip_review;
  if (done) done.innerHTML = '';
  document.getElementById('sort-counts').innerHTML = '';
  if (btn) { btn.disabled = true; btn.dataset.busyLabel = btn.textContent; btn.textContent = 'Sorting...'; }
  try {
    const res = await api('/api/sort', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({run_id, source_dir, out_dir, threshold, skip_review})});
    currentSortId = res.sort_job_id;
    const stop = document.getElementById('stop-sort');
    if (stop) { stop.style.display = 'inline-block'; stop.disabled = false; }
    pollSort(res.sort_job_id, res.out_dir, btn);
  } catch (e) {
    if (done) done.innerHTML = `<span class="warn">Error: ${e.message}</span>`;
    restoreStartBtn(btn);
  }
}

function updateSortHint() {
  const skip = document.getElementById('sort_skip_review').checked;
  const hint = document.getElementById('sort_threshold_hint');
  if (hint) hint.textContent = skip ? 'Below this is dropped (not kept)' : 'Below this goes to _review';
}

async function stopSort() {
  if (!currentSortId) return;
  const stop = document.getElementById('stop-sort');
  if (stop) stop.disabled = true;
  try { await api(`/api/sort/${currentSortId}/stop`, {method: 'POST'}); }
  catch (e) { if (stop) stop.disabled = false; }
}

function renderCounts(counts) {
  let entries = Object.entries(counts || {});
  // In "keep only high-confidence" mode there is no _review folder; the _review
  // tally is the dropped count, shown in the summary line instead of this table.
  if (currentSortSkipReview) entries = entries.filter(([k]) => k !== '_review');
  if (!entries.length) return '';
  return '<table><tr><th>Class</th><th>Count</th></tr>' +
    entries.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('') + '</table>';
}

async function pollSort(sortId, outDir, startBtn) {
  const timer = setInterval(async () => {
    let s;
    try { s = await api(`/api/sort/${sortId}`); }
    catch (e) { clearInterval(timer); document.getElementById('sort-done').innerHTML = `<span class="warn">Error: ${e.message}</span>`; restoreStartBtn(startBtn); return; }
    const pct = s.total ? Math.round(100 * s.processed / s.total) : 0;
    const prog = document.getElementById('sort-progress');
    prog.textContent = `Sorting: ${s.processed}/${s.total} (${pct}%)`;
    prog.setAttribute('role', 'progressbar');
    prog.setAttribute('aria-valuemin', '0'); prog.setAttribute('aria-valuemax', '100');
    prog.setAttribute('aria-valuenow', String(pct));
    document.getElementById('sort-counts').innerHTML = renderCounts(s.counts);
    if (s.status === 'succeeded') {
      clearInterval(timer);
      const stop = document.getElementById('stop-sort'); if (stop) stop.style.display = 'none';
      const sum = s.summary || {};
      const errs = (sum.errors || []).length;
      const dropped = currentSortSkipReview ? ((sum.counts || {})['_review'] || 0) : 0;
      const review = currentSortSkipReview ? 0 : ((sum.counts || {})['_review'] || 0);
      const kept = sum.total - errs - dropped;
      document.getElementById('sort-done').innerHTML =
        `<p>OK: done. Copied ${kept} of ${sum.total} images into class folders under <code>${s.out_dir || outDir}</code>.` +
        (review ? ` ${review} low-confidence images went to the <code>_review</code> folder.` : '') +
        (dropped ? ` ${dropped} dropped below the ${document.getElementById('sort_threshold').value} threshold.` : '') +
        (errs ? ` ${errs} skipped (unreadable).` : '') +
        ` A predictions.csv manifest was written there. Review the <code>_review</code> folder, then point Prepare or Train at this output.</p>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'cancelled') {
      clearInterval(timer);
      const stop = document.getElementById('stop-sort'); if (stop) stop.style.display = 'none';
      document.getElementById('sort-done').innerHTML =
        `<span class="warn">Warning: sort stopped after ${s.processed} of ${s.total} images.</span>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'failed') {
      clearInterval(timer);
      const stop = document.getElementById('stop-sort'); if (stop) stop.style.display = 'none';
      document.getElementById('sort-done').innerHTML = `<span class="warn">Error: sort failed: ${s.error || 'see the container logs (lines prefixed EPOCH/ERROR)'}</span>`;
      restoreStartBtn(startBtn);
    }
  }, 700);
}

// ---- Thin frames page ----
async function startThin() {
  const btn = evtBtn();
  const done = document.getElementById('thin-done');
  const source_dir = document.getElementById('thin_source').value.trim();
  if (!source_dir) { if (done) done.innerHTML = '<span class="warn">Warning: enter a source folder (raw frames).</span>'; return; }
  const out_dir = document.getElementById('thin_out').value.trim() || null;
  const min_interval_sec = parseInt(document.getElementById('thin_interval').value, 10);
  const hash_threshold = parseInt(document.getElementById('thin_hash').value, 10);
  if (done) done.innerHTML = '';
  document.getElementById('thin-counts').innerHTML = '';
  if (btn) { btn.disabled = true; btn.dataset.busyLabel = btn.textContent; btn.textContent = 'Thinning...'; }
  try {
    const res = await api('/api/thin', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({source_dir, out_dir, min_interval_sec, hash_threshold})});
    currentThinId = res.thin_job_id;
    const stop = document.getElementById('stop-thin');
    if (stop) { stop.style.display = 'inline-block'; stop.disabled = false; }
    pollThin(res.thin_job_id, res.out_dir, btn);
  } catch (e) {
    if (done) done.innerHTML = `<span class="warn">Error: ${e.message}</span>`;
    restoreStartBtn(btn);
  }
}

async function stopThin() {
  if (!currentThinId) return;
  const stop = document.getElementById('stop-thin');
  if (stop) stop.disabled = true;
  try { await api(`/api/thin/${currentThinId}/stop`, {method: 'POST'}); }
  catch (e) { if (stop) stop.disabled = false; }
}

async function pollThin(jobId, outDir, startBtn) {
  const timer = setInterval(async () => {
    let s;
    try { s = await api(`/api/thin/${jobId}`); }
    catch (e) { clearInterval(timer); document.getElementById('thin-done').innerHTML = `<span class="warn">Error: ${e.message}</span>`; restoreStartBtn(startBtn); return; }
    const pct = s.total ? Math.round(100 * s.processed / s.total) : 0;
    const prog = document.getElementById('thin-progress');
    prog.textContent = `Thinning: ${s.processed}/${s.total} (${pct}%)`;
    prog.setAttribute('role', 'progressbar');
    prog.setAttribute('aria-valuemin', '0'); prog.setAttribute('aria-valuemax', '100');
    prog.setAttribute('aria-valuenow', String(pct));
    document.getElementById('thin-counts').innerHTML = renderCounts(s.counts);
    if (s.status === 'succeeded') {
      clearInterval(timer);
      const stop = document.getElementById('stop-thin'); if (stop) stop.style.display = 'none';
      const sum = s.summary || {};
      const kept = sum.kept != null ? sum.kept : ((sum.counts || {})['kept'] || 0);
      const pctKept = sum.total ? Math.round(100 * kept / sum.total) : 0;
      document.getElementById('thin-done').innerHTML =
        `<p>OK: done. Kept ${kept} of ${sum.total} frames (${pctKept}%) in <code>${s.out_dir || outDir}</code>.` +
        ` Point Sort at that folder next.</p>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'cancelled') {
      clearInterval(timer);
      const stop = document.getElementById('stop-thin'); if (stop) stop.style.display = 'none';
      document.getElementById('thin-done').innerHTML =
        `<span class="warn">Warning: thin stopped after ${s.processed} of ${s.total} frames.</span>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'failed') {
      clearInterval(timer);
      const stop = document.getElementById('stop-thin'); if (stop) stop.style.display = 'none';
      document.getElementById('thin-done').innerHTML = `<span class="warn">Error: thin failed: ${s.error || 'see the container logs (lines prefixed EPOCH/ERROR)'}</span>`;
      restoreStartBtn(startBtn);
    }
  }, 700);
}

// ---- Prepare data page ----
async function startPrepare() {
  const btn = evtBtn();
  const done = document.getElementById('prep-done');
  const source_dir = document.getElementById('prep_source').value.trim();
  if (!source_dir) { if (done) done.innerHTML = '<span class="warn">Warning: enter a source folder (full-size dataset).</span>'; return; }
  const out_dir = document.getElementById('prep_out').value.trim() || null;
  if (done) done.innerHTML = '';
  document.getElementById('prep-counts').innerHTML = '';
  if (btn) { btn.disabled = true; btn.dataset.busyLabel = btn.textContent; btn.textContent = 'Preparing...'; }
  try {
    const res = await api('/api/prepare', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({source_dir, out_dir})});
    currentPrepId = res.prepare_job_id;
    const stop = document.getElementById('stop-prep');
    if (stop) { stop.style.display = 'inline-block'; stop.disabled = false; }
    pollPrepare(res.prepare_job_id, res.out_dir, btn);
  } catch (e) {
    if (done) done.innerHTML = `<span class="warn">Error: ${e.message}</span>`;
    restoreStartBtn(btn);
  }
}

async function stopPrepare() {
  if (!currentPrepId) return;
  const stop = document.getElementById('stop-prep');
  if (stop) stop.disabled = true;
  try { await api(`/api/prepare/${currentPrepId}/stop`, {method: 'POST'}); }
  catch (e) { if (stop) stop.disabled = false; }
}

async function pollPrepare(jobId, outDir, startBtn) {
  const timer = setInterval(async () => {
    let s;
    try { s = await api(`/api/prepare/${jobId}`); }
    catch (e) { clearInterval(timer); document.getElementById('prep-done').innerHTML = `<span class="warn">Error: ${e.message}</span>`; restoreStartBtn(startBtn); return; }
    const pct = s.total ? Math.round(100 * s.processed / s.total) : 0;
    const prog = document.getElementById('prep-progress');
    prog.textContent = `Resizing: ${s.processed}/${s.total} (${pct}%)`;
    prog.setAttribute('role', 'progressbar');
    prog.setAttribute('aria-valuemin', '0'); prog.setAttribute('aria-valuemax', '100');
    prog.setAttribute('aria-valuenow', String(pct));
    document.getElementById('prep-counts').innerHTML = renderCounts(s.counts);
    if (s.status === 'succeeded') {
      clearInterval(timer);
      const stop = document.getElementById('stop-prep'); if (stop) stop.style.display = 'none';
      const sum = s.summary || {};
      const errs = (sum.errors || []).length;
      document.getElementById('prep-done').innerHTML =
        `<p>OK: done. Wrote ${sum.total - errs} of ${sum.total} resized images to <code>${s.out_dir || outDir}</code>.` +
        (errs ? ` ${errs} skipped.` : '') +
        ` Set the Train page's Data folder to that path for fast epochs.</p>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'cancelled') {
      clearInterval(timer);
      const stop = document.getElementById('stop-prep'); if (stop) stop.style.display = 'none';
      document.getElementById('prep-done').innerHTML =
        `<span class="warn">Warning: prepare stopped after ${s.processed} of ${s.total} images.</span>`;
      restoreStartBtn(startBtn);
    }
    if (s.status === 'failed') {
      clearInterval(timer);
      const stop = document.getElementById('stop-prep'); if (stop) stop.style.display = 'none';
      document.getElementById('prep-done').innerHTML = `<span class="warn">Error: prepare failed: ${s.error || 'see the container logs (lines prefixed EPOCH/ERROR)'}</span>`;
      restoreStartBtn(startBtn);
    }
  }, 700);
}

// ---- Overview & Runs pages ----
function runRowHtml(r) {
  const acc = r.accuracy != null ? `${((r.accuracy || 0) * 100).toFixed(0)}%` : '-';
  const classes = r.num_classes != null ? r.num_classes : '-';
  return `<a class="run-row" href="/runs/${r.id}">` +
    `<span class="run-id">${r.id}</span>` +
    `<span class="run-status">${r.status || 'unknown'}</span>` +
    `<span class="run-classes">${classes} classes</span>` +
    `<span class="run-acc">acc ${acc}</span></a>`;
}

const RUNS_EMPTY = 'No runs yet. Start with Thin frames, or go straight to Train if your images are already sorted into class folders.';

async function loadRecentRuns() {
  const el = document.getElementById('recent-runs');
  if (!el) return;
  try {
    const runs = await api('/api/runs');
    if (!runs.length) { el.innerHTML = `<p class="muted">${RUNS_EMPTY}</p>`; return; }
    el.innerHTML = `<div class="runs-list">${runs.slice(0, 5).map(runRowHtml).join('')}</div>`;
  } catch (e) {
    el.innerHTML = `<p class="warn">Error: could not load recent runs: ${e.message}</p>`;
  }
}

async function loadRuns() {
  const el = document.getElementById('runs-list');
  if (!el) return;
  try {
    const runs = await api('/api/runs');
    if (!runs.length) { el.innerHTML = `<p class="muted">${RUNS_EMPTY}</p>`; return; }
    el.innerHTML = `<div class="runs-list">${runs.map(runRowHtml).join('')}</div>`;
  } catch (e) {
    el.innerHTML = `<p class="warn">Error: could not load runs: ${e.message}</p>`;
  }
}

setActiveNav();
loadDevice();
