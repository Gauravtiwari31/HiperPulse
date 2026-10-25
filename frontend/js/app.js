import { FIRST_ESTIMATE_S, LIVE_WINDOW_S, THRESHOLDS as TH } from './config.js';
import { analyzeFaceWindow, analyzeFingerWindow, HrSmoother, median } from './dsp.js';
import { sampleFace, sampleFinger, headPose } from './roi.js';
import { drawWave, drawSpectrum, drawTimeline, drawBlandAltman, levelColor } from './charts.js';
import * as vlog from './validation.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const WORK_WIDTH = 320;
const MOTION_WINDOW_MS = 2000;

const S = {
  mode: 'face',
  stream: null,
  landmarker: null,
  landmarkerPromise: null,
  running: false,
  recording: false,
  replayTimer: null,
  durationS: 30,
  recStart: 0,
  buf: null,
  poses: [],
  recent: [], // last ~2 s of frame metrics for chips/coach
  lastLive: 0,
  prevHz: null,
  smoother: new HrSmoother(),
  frameTimes: [],
  lastMediaTime: -1,
  lastTs: 0,
  result: null,
  lastTrace: null,
  wakeLock: null,
  config: null,
};

// ------------------------------------------------------------------ helpers

function toast(msg, ms = 3500) {
  const t = $('#toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.hidden = true; }, ms);
}

const fmt = (v, d = 0) => (v == null || Number.isNaN(v) ? '--' : Number(v).toFixed(d));

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}

async function api(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg).join('; ') : `HTTP ${r.status}`);
  }
  return data;
}

const effectiveMode = () => (S.mode === 'sample' ? S.replayMode : S.mode);

function newBuffer() {
  return { t: [], r: [], g: [], b: [], face: [], motion: [], luma: [], clip: [], sat: [] };
}

function setTab(name) {
  $$('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  $$('.tab-panel').forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
  if (name === 'validation') renderValidation();
  if (name === 'results' && S.result) renderResultCharts();
}

// ------------------------------------------------------------------ camera & models

async function ensureLandmarker() {
  if (S.landmarker) return S.landmarker;
  if (!S.landmarkerPromise) {
    S.landmarkerPromise = (async () => {
      const { FilesetResolver, FaceLandmarker } = await import('../vendor/mediapipe/vision_bundle.mjs');
      const fileset = await FilesetResolver.forVisionTasks(new URL('../vendor/mediapipe/wasm', import.meta.url).href);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: new URL('../models/face_landmarker.task', import.meta.url).href, delegate },
        runningMode: 'VIDEO', numFaces: 1,
      });
      try { S.landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
      catch (e) { console.warn('GPU delegate failed, using CPU', e); S.landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
      return S.landmarker;
    })();
  }
  return S.landmarkerPromise;
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast('Camera needs a secure page (https:// or localhost).', 6000);
    return;
  }
  stopCamera();
  const btn = $('#btn-camera');
  btn.disabled = true; btn.textContent = 'Starting…';
  try {
    const facing = S.mode === 'finger' ? 'environment' : 'user';
    S.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    });
    const video = $('#video');
    video.srcObject = S.stream;
    await video.play();
    $('#stage').classList.toggle('mirror', S.mode === 'face');
    if (S.mode === 'face') {
      $('#stage-hint').textContent = 'Loading face tracker…';
      await ensureLandmarker();
    } else {
      await setTorch(true);
    }
    $('#stage-msg').hidden = true;
    S.running = true;
    S.recent = []; S.poses = []; S.frameTimes = [];
    $('#btn-measure').disabled = false;
    $('#btn-coach').disabled = S.mode !== 'face';
    $('#live-reason').textContent = S.mode === 'face'
      ? 'When the checks below the video look good, press Measure.'
      : 'Cover the rear camera and flash with your fingertip, press lightly, then press Measure.';
    scheduleFrame();
  } catch (e) {
    console.error(e);
    const msg = e.name === 'NotAllowedError' ? 'Camera permission was denied.' : `Could not start camera: ${e.message}`;
    toast(msg, 6000);
    $('#stage-msg').hidden = false;
    stopCamera();
  } finally {
    btn.disabled = false; btn.textContent = 'Start camera';
  }
}

async function setTorch(on) {
  const track = S.stream?.getVideoTracks()[0];
  if (!track) return;
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  if (caps.torch) {
    try { await track.applyConstraints({ advanced: [{ torch: on }] }); return; } catch (e) { console.warn(e); }
  }
  if (on) toast('This browser cannot switch on the flash. Hold your fingertip under a bright lamp instead.', 6000);
}

function stopCamera() {
  S.running = false;
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  S.stream = null;
  const v = $('#video'); v.srcObject = null;
  const o = $('#overlay'); o.getContext('2d').clearRect(0, 0, o.width, o.height);
  $('#btn-measure').disabled = S.mode !== 'sample';
  $('#btn-coach').disabled = true;
}

function scheduleFrame() {
  const video = $('#video');
  if (!S.running) return;
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    video.requestVideoFrameCallback((now, meta) => { onFrame(now, meta); scheduleFrame(); });
  } else {
    requestAnimationFrame((now) => { onFrame(now, { mediaTime: video.currentTime }); scheduleFrame(); });
  }
}

// ------------------------------------------------------------------ per-frame processing

function onFrame(now, meta) {
  const video = $('#video');
  if (!S.running || video.readyState < 2 || !video.videoWidth) return;
  const mediaTime = meta?.mediaTime ?? video.currentTime;
  if (mediaTime === S.lastMediaTime) return; // duplicate frame
  S.lastMediaTime = mediaTime;
  // Prefer the frame's own presentation time; fall back to the callback clock.
  let ts = mediaTime > 0 ? mediaTime * 1000 : now;
  if (ts <= S.lastTs) ts = S.lastTs + 1;
  S.lastTs = ts;

  S.frameTimes.push(now);
  while (S.frameTimes.length && now - S.frameTimes[0] > 1000) S.frameTimes.shift();

  const work = $('#work');
  const w = WORK_WIDTH, h = Math.round((video.videoHeight / video.videoWidth) * w);
  if (work.width !== w || work.height !== h) { work.width = w; work.height = h; }
  const ctx = work.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);

  let frame;
  if (S.mode === 'face') {
    const res = S.landmarker.detectForVideo(video, Math.round(now));
    const lm = res.faceLandmarks?.[0];
    const sample = lm ? sampleFace(img, lm) : null;
    let motion = null;
    if (lm) {
      const p = headPose(lm, w, h);
      S.poses.push({ ts, ...p });
      while (S.poses.length && ts - S.poses[0].ts > MOTION_WINDOW_MS) S.poses.shift();
      if (S.poses.length > 5) {
        const sd = (k) => { const m = S.poses.reduce((s, q) => s + q[k], 0) / S.poses.length; return Math.sqrt(S.poses.reduce((s, q) => s + (q[k] - m) ** 2, 0) / S.poses.length); };
        motion = Math.hypot(sd('x'), sd('y')) / (p.iod || 1);
      }
    } else {
      S.poses = [];
    }
    drawOverlay(sample?.polys, w, h);
    frame = { ts, face: sample ? 1 : 0, rgb: sample?.rgb, luma: sample?.luma ?? null, clip: sample?.clip ?? null, motion };
  } else {
    const f = sampleFinger(img);
    frame = { ts, face: 1, rgb: f.rgb, luma: f.luma, sat: f.sat };
  }
  ingest(frame);
}

function drawOverlay(polys, w, h) {
  const o = $('#overlay');
  const r = o.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (o.width !== Math.round(r.width * dpr)) { o.width = Math.round(r.width * dpr); o.height = Math.round(r.height * dpr); }
  const ctx = o.getContext('2d');
  ctx.clearRect(0, 0, o.width, o.height);
  if (!polys) return;
  // object-fit: cover mapping from work-canvas coords to overlay pixels
  const scale = Math.max(o.width / w, o.height / h);
  const ox = (o.width - w * scale) / 2, oy = (o.height - h * scale) / 2;
  ctx.lineWidth = 1.5 * dpr;
  ctx.strokeStyle = 'rgba(255,255,255,0.9)';
  ctx.fillStyle = 'rgba(214,70,58,0.14)';
  for (const p of polys) {
    ctx.beginPath();
    p.forEach(([x, y], i) => (i ? ctx.lineTo(ox + x * scale, oy + y * scale) : ctx.moveTo(ox + x * scale, oy + y * scale)));
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }
}

/** Shared by live camera and sample replay. */
function ingest(frame) {
  S.recent.push(frame);
  while (S.recent.length && frame.ts - S.recent[0].ts > 2000) S.recent.shift();
  updateChips();

  if (!S.recording) return;
  const B = S.buf;
  const last = B.r.length ? [B.r[B.r.length - 1], B.g[B.g.length - 1], B.b[B.b.length - 1]] : null;
  const rgb = frame.rgb || last;
  if (!rgb) return; // nothing usable yet
  B.t.push(frame.ts); B.r.push(rgb[0]); B.g.push(rgb[1]); B.b.push(rgb[2]);
  B.face.push(frame.rgb ? frame.face : 0);
  B.motion.push(frame.motion ?? (B.motion.length ? B.motion[B.motion.length - 1] : 0));
  B.luma.push(frame.luma ?? (B.luma.length ? B.luma[B.luma.length - 1] : 0));
  B.clip.push(frame.clip ?? 0);
  B.sat.push(frame.sat ?? 0);

  const elapsed = (frame.ts - B.t[0]) / 1000;
  $('#progress-bar').style.width = `${Math.min(100, (100 * elapsed) / S.durationS)}%`;
  if (elapsed >= FIRST_ESTIMATE_S && frame.ts - S.lastLive >= 1000) {
    S.lastLive = frame.ts;
    liveUpdate();
  } else if (elapsed < FIRST_ESTIMATE_S) {
    setLive(null, 'none', `Collecting signal… first estimate in ${Math.ceil(FIRST_ESTIMATE_S - elapsed)} s`);
  }
  if (elapsed >= S.durationS) finishRecording();
}

function updateChips() {
  const rec = S.recent;
  if (!rec.length) return;
  const set = (key, text, lvl) => {
    const c = $(`[data-chip="${key}"]`);
    c.textContent = text; c.className = `chip ${lvl || ''}`;
  };
  set('fps', `${S.mode === 'sample' ? 'replay' : S.frameTimes.length} fps`, S.mode !== 'sample' && S.frameTimes.length < 15 ? 'fair' : '');
  const luma = median(rec.map((f) => f.luma).filter((v) => v != null));
  if (S.mode === 'finger') {
    const last = rec[rec.length - 1];
    const ok = last.rgb && last.rgb[0] >= TH.finger_red_min && last.rgb[0] > 1.5 * Math.max(last.rgb[1], last.rgb[2]);
    set('face', ok ? 'Finger in place' : 'Cover lens and flash', ok ? 'good' : 'poor');
    const sat = median(rec.map((f) => f.sat ?? 0));
    set('light', sat > TH.finger_sat_max ? 'Over-exposed' : 'Exposure ok', sat > TH.finger_sat_max ? 'fair' : 'good');
    set('motion', 'Keep finger still', '');
    return;
  }
  const present = rec.filter((f) => f.face).length / rec.length;
  set('face', present > 0.9 ? 'Face found' : present > 0.5 ? 'Face unsteady' : 'No face', present > 0.9 ? 'good' : present > 0.5 ? 'fair' : 'poor');
  if (luma == null) set('light', 'Light —', '');
  else if (luma < TH.luma_min) set('light', 'Too dark', 'poor');
  else if (luma > TH.luma_max) set('light', 'Too bright', 'poor');
  else set('light', luma < 80 ? 'Light dim' : 'Light ok', luma < 80 ? 'fair' : 'good');
  const mo = median(rec.map((f) => f.motion).filter((v) => v != null));
  if (mo == null) set('motion', 'Motion —', '');
  else set('motion', mo > TH.motion_fair ? 'Moving' : mo > TH.motion_good ? 'Slight motion' : 'Still',
    mo > TH.motion_fair ? 'poor' : mo > TH.motion_good ? 'fair' : 'good');
}

function liveUpdate() {
  const B = S.buf;
  const tEnd = B.t[B.t.length - 1];
  let i0 = B.t.length - 1;
  while (i0 > 0 && tEnd - B.t[i0 - 1] <= LIVE_WINDOW_S * 1000) i0--;
  const sl = (a) => a.slice(i0);
  const win = { t: sl(B.t), r: sl(B.r), g: sl(B.g), b: sl(B.b), face: sl(B.face), motion: sl(B.motion), luma: sl(B.luma), clip: sl(B.clip), sat: sl(B.sat) };
  let res;
  try {
    res = effectiveMode() === 'finger' ? analyzeFingerWindow(win, S.prevHz) : analyzeFaceWindow(win, S.prevHz);
  } catch (e) { console.warn(e); return; }
  drawWave($('#live-wave'), Array.from(res.signal.slice(-Math.round(8 * 30))), res.level);
  const spec = res.spec;
  const bpm = Array.from(spec.freqs, (f) => f * 60), pw = Array.from(spec.psd);
  drawSpectrum($('#live-spec'), bpm, pw, res.level !== 'poor' ? res.hr : null);
  $('[data-m="pos"]').textContent = fmt(res.hr);
  $('[data-m="chrom"]').textContent = fmt(res.hrChrom);
  $('[data-m="green"]').textContent = fmt(res.hrGreen);
  $('[data-m="snr"]').textContent = `${fmt(res.snr, 1)} dB`;
  if (res.level === 'poor' || res.hr == null) {
    setLive(null, 'poor', res.reasons[0] || 'Signal too weak');
    return;
  }
  S.prevHz = res.hr / 60;
  const v = S.smoother.push(res.hr);
  setLive(v, res.level, res.reasons[0] || 'Signal looks good – keep still');
}

function setLive(bpm, level, reason) {
  const b = $('#live-bpm');
  b.textContent = bpm == null ? '—' : Math.round(bpm);
  b.classList.toggle('withheld', bpm == null);
  b.classList.toggle('approx-val', level === 'fair');
  $('#live-approx').hidden = level !== 'fair';
  const heart = $('#live-heart');
  heart.classList.toggle('beating', bpm != null);
  if (bpm != null) heart.style.setProperty('--beat', `${(60 / bpm).toFixed(3)}s`);
  heart.dataset.level = level;
  const q = $('#live-quality');
  q.className = `badge q-${level}`;
  q.textContent = level === 'none' ? (S.recording ? 'Measuring' : 'Waiting')
    : level === 'poor' ? 'Poor signal · number hidden' : `${level[0].toUpperCase()}${level.slice(1)} signal`;
  $('#live-reason').textContent = reason || '';
}

// ------------------------------------------------------------------ recording

async function beginRecording() {
  S.durationS = Number($('#duration').value);
  $('#btn-measure').disabled = true;
  $('#btn-stop').disabled = false;
  if (S.mode !== 'sample') {
    try { S.wakeLock = await navigator.wakeLock?.request('screen'); } catch { /* optional */ }
    const cd = $('#countdown');
    cd.hidden = false;
    for (const n of [3, 2, 1]) { cd.textContent = n; await new Promise((r) => setTimeout(r, 700)); }
    cd.hidden = true;
    if (!S.running) return;
  }
  S.buf = newBuffer();
  S.smoother.reset();
  S.prevHz = null;
  S.lastLive = 0;
  S.recording = true;
  setLive(null, 'none', 'Hold still and breathe normally…');
}

function finishRecording(aborted = false) {
  if (!S.recording) return;
  S.recording = false;
  clearInterval(S.replayTimer); S.replayTimer = null;
  S.wakeLock?.release?.().catch(() => {}); S.wakeLock = null;
  $('#btn-stop').disabled = true;
  $('#btn-measure').disabled = !(S.running || S.mode === 'sample');
  $('#progress-bar').style.width = '0%';
  const B = S.buf;
  const dur = B.t.length ? (B.t[B.t.length - 1] - B.t[0]) / 1000 : 0;
  if (aborted && dur < 10) { setLive(null, 'none', 'Stopped.'); return; }
  const mode = effectiveMode();
  const t0 = B.t[0];
  const trace = {
    mode, t: B.t.map((v) => +(v - t0).toFixed(2)), rgb: B.r.map((r, i) => [+r.toFixed(3), +B.g[i].toFixed(3), +B.b[i].toFixed(3)]),
    synthetic: S.mode === 'sample' && !!S.replaySynthetic,
    device: navigator.userAgent.slice(0, 120),
    recorded_at: new Date().toISOString(),
  };
  if (mode === 'face') Object.assign(trace, { face_present: B.face, motion: B.motion.map((v) => +v.toFixed(4)), luma: B.luma.map((v) => +v.toFixed(2)), clip: B.clip.map((v) => +v.toFixed(4)) });
  else trace.sat = B.sat.map((v) => +v.toFixed(4));
  analyzeSession(trace);
}

async function analyzeSession(trace) {
  setLive(null, 'none', 'Analysing on the server…');
  S.lastTrace = trace;
  const payload = { ...trace };
  delete payload.device; delete payload.recorded_at; delete payload.label; delete payload.true_hr_bpm;
  try {
    S.result = await api('/api/analyze', payload);
  } catch (e) {
    setLive(null, 'poor', `Analysis failed: ${e.message}`);
    toast(`Analysis failed: ${e.message}`, 6000);
    return;
  }
  setLive(null, 'none', 'Done – see the Results tab.');
  renderResults();
  setTab('results');
  explain();
}

// ------------------------------------------------------------------ sample replay

async function playSample(src) {
  let tr;
  try {
    tr = typeof src === 'string' ? await (await fetch(src)).json() : src;
    if (!Array.isArray(tr.t) || !Array.isArray(tr.rgb) || tr.t.length !== tr.rgb.length) throw new Error('not a HiperPulse trace');
  } catch (e) { toast(`Could not load trace: ${e.message}`); return; }
  S.replayMode = tr.mode === 'finger' ? 'finger' : 'face';
  S.replaySynthetic = !!tr.synthetic;
  const dur = (tr.t[tr.t.length - 1] - tr.t[0]) / 1000;
  $('#duration').value = String(Math.min(60, Math.max(20, Math.floor(dur))));
  S.durationS = dur - 0.05;
  await beginRecording();
  S.durationS = dur - 0.05;
  let i = 0;
  const start = performance.now(), t0 = tr.t[0];
  S.replayTimer = setInterval(() => {
    const target = performance.now() - start;
    while (i < tr.t.length && tr.t[i] - t0 <= target) {
      ingest({
        ts: tr.t[i] - t0 + 1, rgb: tr.rgb[i], face: tr.face_present ? tr.face_present[i] : 1,
        motion: tr.motion?.[i], luma: tr.luma?.[i], clip: tr.clip?.[i], sat: tr.sat?.[i],
      });
      i++;
    }
    if (i >= tr.t.length && S.recording) finishRecording();
  }, 33);
}

// ------------------------------------------------------------------ results & AI

function renderResults() {
  const r = S.result, s = r.summary;
  $('#results-empty').hidden = true;
  $('#results').hidden = false;
  $('#synthetic-banner').hidden = !r.synthetic;
  const b = $('#res-bpm');
  b.textContent = s.hr_bpm == null ? '—' : Math.round(s.hr_bpm);
  b.classList.toggle('withheld', s.hr_bpm == null);
  $('#res-mode').textContent = r.mode === 'finger' ? 'fingertip (contact PPG)' : 'face (rPPG, POS)';
  const q = $('#res-quality');
  q.className = `badge q-${s.level}`;
  q.textContent = s.hr_bpm == null ? 'Withheld · signal too weak' : `${s.level[0].toUpperCase()}${s.level.slice(1)} signal`;
  $('#res-iqr').textContent = s.hr_iqr ? `${s.hr_iqr[0]}–${s.hr_iqr[1]} bpm` : '--';
  $('#res-acc').textContent = `${Math.round(100 * s.accepted_fraction)}% of ${s.n_windows}`;
  $('#res-snr').textContent = s.snr_db_last30s != null ? `${s.snr_db_last30s} dB` : '--';
  $('#res-agree').textContent = s.pos_chrom_median_diff != null ? `±${s.pos_chrom_median_diff} bpm` : 'n/a';
  $('#res-dur').textContent = `${s.duration_s} s`;
  $('#res-issues').textContent = s.top_issues?.length ? s.top_issues.slice(0, 2).join('; ') : 'none';
  $('#res-disclaimer').textContent = r.disclaimer;
  $('#ref-bpm').value = '';
  $('#explain-out').replaceChildren();
  $('#ask-out').replaceChildren();
  renderResultCharts();
}

function renderResultCharts() {
  const r = S.result;
  if (!r) return;
  drawWave($('#res-wave'), r.waveform.y, r.summary.level);
  drawTimeline($('#res-timeline'), r.windows, r.reference_bpm);
  drawSpectrum($('#res-spec'), r.spectrum.bpm, r.spectrum.power, r.summary.hr_bpm);
}

function aiMeta(res) {
  const src = res.source === 'model' || res.source === 'cache' ? `Generated by ${res.model}` : 'Rule-based fallback';
  const lat = res.latency_ms ? ` · ${(res.latency_ms / 1000).toFixed(1)} s` : '';
  return el('div', {},
    res.note ? el('p', { class: 'note' }, res.note) : null,
    el('p', { class: 'meta' }, `${src}${lat}. ${res.disclaimer || ''}`));
}

async function explain() {
  const out = $('#explain-out');
  out.replaceChildren(el('span', { class: 'spinner' }, 'Gemma 4 is writing an explanation…'));
  const r = S.result;
  try {
    const res = await api('/api/explain', {
      mode: r.mode, summary: r.summary, reference_bpm: r.reference_bpm,
      windows: r.windows.map((w) => ({ level: w.level })),
    });
    const x = res.result;
    out.replaceChildren(
      el('p', { class: 'headline' }, x.headline),
      el('p', {}, x.summary),
      el('p', {}, el('b', {}, 'Uncertainty: '), x.uncertainty),
      el('p', {}, el('b', {}, 'Signal quality: '), x.quality_explanation),
      x.tips?.length ? el('ul', {}, x.tips.map((t) => el('li', {}, t))) : null,
      aiMeta(res));
  } catch (e) {
    out.replaceChildren(el('p', { class: 'note' }, `Explanation unavailable: ${e.message}`));
  }
}

async function ask(q) {
  const out = $('#ask-out');
  out.replaceChildren(el('span', { class: 'spinner' }, 'Thinking…'));
  try {
    const res = await api('/api/ask', { question: q, mode: S.result?.mode || 'face', summary: S.result?.summary });
    out.replaceChildren(el('p', {}, res.result.answer), aiMeta(res));
  } catch (e) {
    out.replaceChildren(el('p', { class: 'note' }, e.message));
  }
}

async function coach() {
  const video = $('#video');
  if (!video.videoWidth) return;
  const btn = $('#btn-coach');
  btn.disabled = true;
  const out = $('#coach-out');
  out.replaceChildren(el('span', { class: 'spinner' }, 'Gemma 4 is looking at your setup… (this can take 10–20 s)'));
  const c = document.createElement('canvas');
  c.width = 384; c.height = Math.round((video.videoHeight / video.videoWidth) * 384);
  c.getContext('2d').drawImage(video, 0, 0, c.width, c.height);
  const jpeg = c.toDataURL('image/jpeg', 0.8);
  const rec = S.recent;
  const m = (k) => median(rec.map((f) => f[k]).filter((v) => v != null));
  try {
    const res = await api('/api/coach', {
      image_jpeg_b64: jpeg, luma: m('luma'), clip: m('clip'), motion: m('motion'),
      face_present: rec.length ? rec.filter((f) => f.face).length / rec.length : null,
    });
    const x = res.result;
    const chip = (label, v) => el('span', { class: `chip ${v === 'good' ? 'good' : v === 'poor' ? 'poor' : 'fair'}` }, `${label}: ${v}`);
    out.replaceChildren(
      el('div', { class: 'coach-grid' }, chip('Lighting', x.lighting), chip('Framing', x.framing), el('span', { class: 'chip' }, `confidence: ${x.confidence}`)),
      x.issues.length ? el('p', {}, el('b', {}, 'Noticed: '), x.issues.join('; ')) : null,
      el('p', {}, el('b', {}, 'Try this:')),
      el('ul', {}, x.fixes.map((f) => el('li', {}, f))),
      aiMeta(res));
  } catch (e) {
    out.replaceChildren(el('p', { class: 'note' }, e.message));
  } finally {
    btn.disabled = !S.running || S.mode !== 'face';
  }
}

// ------------------------------------------------------------------ validation tab

function renderValidation() {
  const rows = vlog.load();
  const st = vlog.stats(rows);
  const box = $('#val-stats');
  const stat = (label, value, sub) => el('div', { class: 'stat' }, el('span', {}, label), el('b', {}, value),
    sub ? el('small', {}, sub) : null);
  const dash = '—';
  box.replaceChildren(
    stat('Paired sessions', st.n),
    stat('MAE', st.n ? `${st.mae.toFixed(1)} bpm` : dash),
    stat('RMSE', st.n ? `${st.rmse.toFixed(1)} bpm` : dash),
    stat('MAPE', st.n ? `${st.mape.toFixed(1)} %` : dash),
    stat('Pearson r', st.r != null ? st.r.toFixed(2) : dash, st.n && st.n < 3 ? 'needs 3+ sessions' : null),
    stat('Bias', st.n ? `${st.bias >= 0 ? '+' : ''}${st.bias.toFixed(1)} bpm` : dash,
      st.n > 1 ? `95% limits ${st.loaLo.toFixed(1)} to ${st.loaHi.toFixed(1)}` : null),
    stat('Within ±5 bpm', st.n ? `${st.within5.toFixed(0)} %` : dash));
  drawBlandAltman($('#val-ba'), st.pairs || [], st);
  const tb = $('#val-table tbody');
  tb.replaceChildren(...rows.map((r, i) => {
    const err = r.estimate_bpm != null ? (r.estimate_bpm - r.reference_bpm).toFixed(1) : 'withheld';
    const del = el('button', { title: 'Delete row', 'aria-label': 'Delete row' }, '✕');
    del.addEventListener('click', () => { vlog.remove(i); renderValidation(); });
    const q = el('span', { class: `chip ${r.quality}` }, r.quality);
    return el('tr', {}, el('td', {}, r.participant), el('td', {}, r.mode), el('td', {}, r.condition),
      el('td', {}, r.estimate_bpm ?? '--'), el('td', {}, r.reference_bpm), el('td', {}, err), el('td', {}, q), el('td', {}, del));
  }));
}

function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines.shift().split(',');
  return lines.map((line) => {
    const cells = []; let cur = '', q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (q) { if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch; }
      else if (ch === '"') q = true; else if (ch === ',') { cells.push(cur); cur = ''; } else cur += ch;
    }
    cells.push(cur);
    const o = Object.fromEntries(head.map((h, i) => [h, cells[i]]));
    for (const k of ['estimate_bpm', 'reference_bpm', 'accepted_fraction', 'snr_db']) o[k] = o[k] === '' || o[k] == null ? null : Number(o[k]);
    return o;
  });
}

// ------------------------------------------------------------------ wiring

function setMode(mode) {
  if (S.recording) return;
  stopCamera();
  S.mode = mode;
  $$('.seg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
  const sample = mode === 'sample';
  $('#sample-controls').hidden = !sample;
  $('#stage-msg').hidden = false;
  $('#btn-camera').hidden = sample;
  $('#stage').classList.toggle('mirror', mode === 'face');
  $('#btn-measure').textContent = sample ? 'Play trace' : 'Measure';
  $('#btn-measure').disabled = !sample;
  $('#stage-hint').textContent = sample
    ? 'Sample mode replays a saved colour trace through the same pipeline. No camera is used.'
    : mode === 'finger'
    ? 'Uses the rear camera with the flash on. Cover the lens and flash completely with a fingertip and press lightly.'
    : 'Sit 40–60 cm from the camera, facing a window or lamp. Keep still and don\'t talk while measuring.';
  $$('[data-chip]').forEach((c) => { c.className = 'chip'; });
  setLive(null, 'none', sample ? 'Choose a trace and press Play trace.' : 'Start the camera, then press Measure.');
}

async function init() {
  $$('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
  $$('.seg button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  $('#btn-camera').addEventListener('click', startCamera);
  $('#btn-measure').addEventListener('click', () => {
    if (S.mode === 'sample') playSample($('#sample-select').value);
    else beginRecording();
  });
  $('#btn-stop').addEventListener('click', () => finishRecording(true));
  $('#btn-coach').addEventListener('click', coach);
  $('#sample-file').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try { await playSample(JSON.parse(await f.text())); } catch (err) { toast(`Invalid trace file: ${err.message}`); }
    e.target.value = '';
  });
  $('#ask-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('#ask-q').value.trim();
    if (q.length >= 2) ask(q);
  });
  $('#ref-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const r = S.result;
    if (!r) return;
    const ref = Number($('#ref-bpm').value);
    vlog.add({
      timestamp: new Date().toISOString(), participant: $('#ref-who').value.trim(), mode: r.mode,
      condition: $('#ref-cond').value, estimate_bpm: r.summary.hr_bpm, reference_bpm: ref,
      quality: r.summary.hr_bpm == null ? 'withheld' : r.summary.level, accepted_fraction: r.summary.accepted_fraction,
      snr_db: r.summary.snr_db_last30s, device: /Mobi/.test(navigator.userAgent) ? 'phone' : 'laptop',
    });
    r.reference_bpm = ref;
    S.lastTrace && (S.lastTrace.reference_bpm = ref);
    drawTimeline($('#res-timeline'), r.windows, ref);
    toast('Saved to the validation log.');
  });
  $('#btn-download').addEventListener('click', () => {
    if (!S.lastTrace) return;
    download(`hiperpulse-${S.lastTrace.mode}-${Date.now()}.json`, JSON.stringify(S.lastTrace), 'application/json');
  });
  $('#btn-csv').addEventListener('click', () => download('hiperpulse-validation.csv', vlog.toCsv(vlog.load()), 'text/csv'));
  $('#csv-file').addEventListener('change', async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try { parseCsv(await f.text()).forEach((row) => vlog.add(row)); renderValidation(); toast('Imported.'); }
    catch (err) { toast(`Could not import: ${err.message}`); }
    e.target.value = '';
  });
  $('#btn-clear').addEventListener('click', () => {
    if (confirm('Delete all validation rows stored in this browser?')) { vlog.clear(); renderValidation(); }
  });
  // Redraw canvases after resize or rotation (debounced) so charts always fit their column.
  let resizeTimer;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (S.result && !$('#tab-results').hidden) renderResultCharts();
      if (!$('#tab-validation').hidden) renderValidation();
    }, 120);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden && S.recording && S.mode !== 'sample') finishRecording(true); });

  try {
    const r = await fetch('/api/config');
    S.config = await r.json();
    const chip = $('#ai-chip');
    chip.textContent = S.config.llm_provider === 'none' ? 'Gemma 4 offline' : 'Gemma 4 connected';
    chip.title = S.config.llm_provider === 'none' ? 'No API key set: explanations are rule-based' : `Model: ${S.config.model}`;
    chip.classList.add(S.config.llm_provider === 'none' ? 'fair' : 'good');
  } catch { $('#ai-chip').textContent = 'Server unreachable'; }
}

// ?debug exposes state for automated browser tests.
if (new URLSearchParams(location.search).has('debug')) window.__hp = S;

init();
