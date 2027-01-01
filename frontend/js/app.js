import { AUTO, EYE_DISTANCE_MIN_PX, FIRST_ESTIMATE_S, FPS_MIN, LIVE, LIVE_LEAD_S, LIVE_WINDOW_S, THRESHOLDS as TH, WEAK_UNSURE, mainsHz } from './config.js';
import { analyzeFaceWindow, analyzeFingerWindow, HrSmoother, median, RateTracker } from './dsp.js';
import { sampleBackground, sampleFace, sampleFinger, headPose, lumaOf, ROIS } from './roi.js';
import { drawWave, drawSpectrum, drawTimeline, drawBlandAltman, levelColor } from './charts.js';
import * as vlog from './validation.js';

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const WORK_WIDTH = 320;
const MOTION_WINDOW_MS = 2000;
const REGIONS = Object.keys(ROIS); // forehead, left_cheek, right_cheek
const EVEN_LIGHT_MAX = 35; // keep in sync with evidence.RULES.even_light_max

const S = {
  mode: 'face',
  stream: null,
  landmarker: null,
  landmarkerPromise: null,
  running: false,
  recording: false,
  replayTimer: null,
  durationS: 30,
  auto: false, // automatic length: stop as soon as the server sees a clear rate
  looks: [], // times (s) at which the server is still to be asked
  veto: null, // what the server objected to at the last look
  recStart: 0,
  buf: null,
  poses: [],
  recent: [], // last ~2 s of frame metrics for chips/coach
  lastLive: 0,
  tracker: new RateTracker(), // follows one steady rate from second to second
  smoother: new HrSmoother(),
  weak: new HrSmoother(4, 12), // slow and steady best guess while the signal is too weak
  guess: null, // the server's best guess at the last look
  frameTimes: [],
  lastMediaTime: -1,
  lastTs: 0,
  result: null,
  lastTrace: null,
  wakeLock: null,
  config: null,
  prevResult: null, // previous attempt, for the retake comparison
  challenges: [], // stress tests run on the current result (for the receipt)
  lastChallenge: null,
  lastExplain: null,
  aiKey: sessionStorage.getItem('hp.aikey') || '',
  videoUrl: null,
  videoName: '',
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
  const headers = { 'Content-Type': 'application/json' };
  if (S.aiKey) headers['X-Access-Token'] = S.aiKey;
  const r = await fetch(path, { method: 'POST', headers, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x) => x.msg).join('; ') : `HTTP ${r.status}`);
  }
  return data;
}

const effectiveMode = () => (S.mode === 'sample' ? S.replayMode : S.mode === 'video' ? 'face' : S.mode);

function newBuffer() {
  return { t: [], r: [], g: [], b: [], face: [], motion: [], luma: [], clip: [], sat: [], wall: [], head: [], eyes: [],
    reg: Object.fromEntries(REGIONS.map((k) => [k, []])) };
}

const lastOf = (a) => (a.length ? a[a.length - 1] : null);

function setTab(name) {
  if (name !== 'measure') releaseCamera();
  $$('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  $$('.tab-panel').forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
  if (name === 'validation') renderValidation();
  if (name === 'results' && S.result) { renderResultCharts(); renderStressCharts(); }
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
  let stream = null;
  try {
    const facing = S.mode === 'finger' ? 'environment' : 'user';
    stream = S.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
    });
    if ($('#tab-measure').hidden) { releaseCamera(); return; }
    const video = $('#video');
    video.srcObject = stream;
    await video.play();
    $('#stage').classList.toggle('mirror', S.mode === 'face');
    if (S.mode === 'face') {
      $('#stage-hint').textContent = 'Loading face tracker…';
      await ensureLandmarker();
    } else {
      await setTorch(true);
    }
    if (S.stream !== stream) return; // switched off again while it was starting
    $('#stage-msg').hidden = true;
    S.running = true;
    newClock(); S.frameTimes = [];
    $('#btn-measure').disabled = false;
    $('#btn-coach').disabled = S.mode !== 'face';
    $('#live-reason').textContent = S.mode === 'face'
      ? 'When the checks below the video look good, press Measure.'
      : 'Cover the rear camera and flash with your fingertip, press lightly, then press Measure.';
    scheduleFrame();
  } catch (e) {
    if (stream && S.stream !== stream) return;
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
  if (v.getAttribute('src')) { v.pause(); v.removeAttribute('src'); v.load(); }
  if (S.videoUrl) { URL.revokeObjectURL(S.videoUrl); S.videoUrl = null; }
  const o = $('#overlay'); o.getContext('2d').clearRect(0, 0, o.width, o.height);
  $('#btn-measure').disabled = S.mode !== 'sample';
  $('#btn-coach').disabled = true;
}

/** The camera goes off by itself when a measurement is done or another tab is opened. A running recording is not cut off. */
function releaseCamera() {
  if (!S.stream || S.recording) return;
  setMode(S.mode); // stops the camera and brings back the start screen
  $('#btn-stop').disabled = true;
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

/** Every camera start and every recording may bring a new clock. Frames of the old one must go: with
 * times that lie in the future they would never leave the lists below, and a still head would count as moving. */
function newClock() {
  S.lastTs = 0; S.lastMediaTime = -1;
  S.recent = []; S.poses = [];
}

function onFrame(now, meta) {
  const video = $('#video');
  if (!S.running || video.readyState < 2 || !video.videoWidth) return;
  const mediaTime = meta?.mediaTime ?? video.currentTime;
  if (mediaTime === S.lastMediaTime) return; // duplicate frame
  S.lastMediaTime = mediaTime;
  // Prefer the frame's own presentation time (a video file's timeline starts at 0);
  // fall back to the callback clock.
  let ts = (S.mode === 'video' || mediaTime > 0) ? mediaTime * 1000 : now;
  // A clock that jumps back (first frame on another clock) starts anew; a small step back is only jitter.
  if (!S.recording && S.lastTs - ts > 1000) { newClock(); S.lastMediaTime = mediaTime; }
  if (ts <= S.lastTs) ts = S.lastTs + 1;
  S.lastTs = ts;
  if (S.mode === 'video' && S.recording) adaptPlayback(mediaTime);

  S.frameTimes.push(now);
  while (S.frameTimes.length && now - S.frameTimes[0] > 1000) S.frameTimes.shift();

  const work = $('#work');
  const w = WORK_WIDTH, h = Math.round((video.videoHeight / video.videoWidth) * w);
  if (work.width !== w || work.height !== h) { work.width = w; work.height = h; }
  const ctx = work.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(video, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);

  let frame;
  if (S.mode === 'face' || S.mode === 'video') {
    const res = S.landmarker.detectForVideo(video, Math.round(now));
    const lm = res.faceLandmarks?.[0];
    const sample = lm ? sampleFace(img, lm) : null;
    let motion = null, p = null;
    if (lm) {
      p = headPose(lm, w, h);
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
    frame = { ts, face: sample ? 1 : 0, rgb: sample?.rgb, regions: sample?.regions, luma: sample?.luma ?? null, clip: sample?.clip ?? null, motion,
      wall: lm ? sampleBackground(img, lm) : null, head: p && [p.x, p.y], eyes: p?.iod };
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
  if (frame.regions) B.hasRegions = true; // older traces only carry the overall colour
  for (const k of REGIONS) B.reg[k].push(frame.regions?.[k] || lastOf(B.reg[k]) || rgb);
  B.wall.push(frame.wall || null); B.head.push(frame.head || null); B.eyes.push(frame.eyes || null);

  const elapsed = (frame.ts - B.t[0]) / 1000;
  $('#progress-bar').style.width = `${Math.min(100, (100 * elapsed) / S.durationS)}%`;
  if (elapsed >= FIRST_ESTIMATE_S && frame.ts - S.lastLive >= 1000) {
    const dtS = S.lastLive ? (frame.ts - S.lastLive) / 1000 : 1;
    S.lastLive = frame.ts;
    liveUpdate(dtS);
  } else if (elapsed < FIRST_ESTIMATE_S) {
    setLive(null, 'none', `Collecting signal… first estimate in ${Math.ceil(FIRST_ESTIMATE_S - elapsed)} s`);
  }
  if (elapsed >= S.durationS) finishRecording();
  else if (elapsed >= S.looks[0]) { S.looks.shift(); lookEarly(); }
}

function updateChips() {
  const rec = S.recent;
  if (!rec.length) return;
  const set = (key, text, lvl) => {
    const c = $(`[data-chip="${key}"]`);
    c.textContent = text; c.className = `chip ${lvl || ''}`;
  };
  // In weak light a webcam takes fewer pictures per second and brightens them, so the picture still looks fine.
  const slow = S.running && S.frameTimes.length < 15 && rec[rec.length - 1].ts - rec[0].ts > 1500;
  set('fps', `${S.mode === 'sample' ? 'replay' : S.frameTimes.length} fps${slow && S.mode === 'face' ? ' · add light' : ''}`, slow ? 'fair' : '');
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
  const eyes = median(rec.map((f) => f.eyes).filter((v) => v != null));
  const far = eyes != null && eyes < EYE_DISTANCE_MIN_PX;
  if (present > 0.9) set('face', far ? 'Come closer' : 'Face found', far ? 'fair' : 'good');
  else set('face', present > 0.5 ? 'Face unsteady' : 'No face', present > 0.5 ? 'fair' : 'poor');
  // Left vs right cheek brightness: one side in shadow is a common, fixable problem.
  const uneven = median(rec.filter((f) => f.regions?.left_cheek && f.regions?.right_cheek)
    .map((f) => Math.abs(lumaOf(f.regions.left_cheek) - lumaOf(f.regions.right_cheek))));
  if (luma == null) set('light', 'Light —', '');
  else if (luma < TH.luma_min) set('light', 'Too dark', 'poor');
  else if (luma > TH.luma_max) set('light', 'Too bright', 'poor');
  else if (uneven != null && uneven > EVEN_LIGHT_MAX) set('light', 'One side in shadow', 'fair');
  else set('light', luma < 80 ? 'Light dim' : 'Light ok', luma < 80 ? 'fair' : 'good');
  const mo = median(rec.map((f) => f.motion).filter((v) => v != null));
  if (mo == null) set('motion', 'Motion —', '');
  else set('motion', mo > TH.motion_fair ? 'Moving' : mo > TH.motion_good ? 'Slight motion' : 'Still',
    mo > TH.motion_fair ? 'poor' : mo > TH.motion_good ? 'fair' : 'good');
}

function liveUpdate(dtS) {
  const B = S.buf;
  const tEnd = B.t[B.t.length - 1];
  let i0 = B.t.length - 1;
  while (i0 > 0 && tEnd - B.t[i0 - 1] <= (LIVE_WINDOW_S + LIVE_LEAD_S) * 1000) i0--;
  if (1000 * (B.t.length - 1 - i0) < FPS_MIN * (tEnd - B.t[i0])) {
    S.tracker.reset();
    setLive(null, 'poor', 'Too few camera pictures per second – close other apps or add light');
    return;
  }
  const sl = (a) => a.slice(i0);
  const win = { t: sl(B.t), r: sl(B.r), g: sl(B.g), b: sl(B.b), face: sl(B.face), motion: sl(B.motion), luma: sl(B.luma), clip: sl(B.clip), sat: sl(B.sat) };
  if (B.hasRegions) {
    win.regions = Object.fromEntries(REGIONS.map((k) => {
      const px = sl(B.reg[k]);
      return [k, { r: px.map((v) => v[0]), g: px.map((v) => v[1]), b: px.map((v) => v[2]) }];
    }));
  }
  const wall = filled(sl(B.wall));
  if (wall?.length) win.wall = { r: wall.map((v) => v[0]), g: wall.map((v) => v[1]), b: wall.map((v) => v[2]) };
  let res;
  try {
    res = effectiveMode() === 'finger' ? analyzeFingerWindow(win, S.tracker, dtS) : analyzeFaceWindow(win, S.tracker, dtS);
  } catch (e) { console.warn(e); return; }
  drawWave($('#live-wave'), Array.from(res.signal.slice(-Math.round(8 * 30))), res.level);
  const spec = res.spec;
  const bpm = Array.from(spec.freqs, (f) => f * 60), pw = Array.from(spec.psd);
  drawSpectrum($('#live-spec'), bpm, pw, res.level !== 'poor' ? res.hr : null);
  $('[data-m="pos"]').textContent = fmt(res.hr);
  $('[data-m="chrom"]').textContent = fmt(res.hrChrom);
  $('[data-m="green"]').textContent = fmt(res.hrGreen);
  $('[data-m="snr"]').textContent = `${fmt(res.snr, 1)} dB`;
  // Another rhythm (a lamp, nodding) drowns the pulse here. The server's guess has that rhythm taken out.
  if (S.veto) { setLive(null, 'poor', pretty(S.veto), S.guess); return; }
  if (res.level === 'poor' || res.hr == null) {
    const live = res.hr != null && windowHasSubject(win) ? S.weak.push(res.hr) : null;
    const guess = live != null ? S.guess ?? live : null; // the server looks more closely, from 30 s on
    if (res.waiting && tEnd - B.t[0] < 1000 * LIVE.patience_s) setLive(null, 'none', 'Looking for one clear rate – keep still', guess);
    else setLive(null, 'poor', pretty(res.reasons[0] || 'Signal too weak'), guess);
    return;
  }
  const v = S.smoother.push(res.hr);
  const longer = S.auto && S.looks.length < AUTO.looks_s.length;
  setLive(v, res.level, longer ? 'Measuring a little longer to be sure – keep still' : pretty(res.reasons[0] || 'Signal looks good – keep still'));
}

/** Is there a face or a finger in most of the pictures? Without one there is nothing to guess. */
function windowHasSubject(win) {
  if (effectiveMode() === 'finger') return median(win.r) >= TH.finger_red_min && median(win.r) > 1.5 * median(win.g);
  return win.face.filter(Boolean).length > 0.5 * win.face.length;
}

/** `guess`: small number to show when the signal is too weak for a normal one. */
function setLive(bpm, level, reason, guess = null) {
  const b = $('#live-bpm'), weak = bpm == null && guess != null;
  b.textContent = weak ? `~${Math.round(guess)}` : bpm == null ? '—' : Math.round(bpm);
  b.classList.toggle('withheld', bpm == null && !weak);
  b.classList.toggle('weak-val', weak);
  b.classList.toggle('approx-val', level === 'fair');
  $('#live-approx').hidden = level !== 'fair';
  const heart = $('#live-heart');
  heart.classList.toggle('beating', bpm != null);
  if (bpm != null) heart.style.setProperty('--beat', `${(60 / bpm).toFixed(3)}s`);
  heart.dataset.level = level;
  const q = $('#live-quality');
  q.className = `badge q-${level}`;
  q.textContent = level === 'none' ? (S.recording ? 'Measuring' : 'Waiting') + (weak ? ' · first guess' : '')
    : weak ? 'Weak signal · best guess' : level === 'poor' ? 'Poor signal · number hidden' : `${level[0].toUpperCase()}${level.slice(1)} signal`;
  $('#live-reason').textContent = reason || '';
}

// ------------------------------------------------------------------ recording

async function beginRecording() {
  const choice = $('#duration').value;
  S.auto = choice === 'auto' && (S.mode === 'face' || S.mode === 'finger');
  S.durationS = S.auto ? AUTO.max_s : Number(choice) || 30;
  S.looks = S.auto ? [...AUTO.looks_s] : [];
  S.veto = S.guess = null;
  $('#btn-measure').disabled = true;
  $('#btn-stop').disabled = false;
  newClock();
  if (S.mode === 'video') return beginVideo();
  if (S.mode !== 'sample') {
    try { S.wakeLock = await navigator.wakeLock?.request('screen'); } catch { /* optional */ }
    const cd = $('#countdown'), stream = S.stream;
    cd.hidden = false;
    for (const n of [3, 2, 1]) { cd.textContent = n; await new Promise((r) => setTimeout(r, 700)); }
    cd.hidden = true;
    if (!S.running || S.stream !== stream) return;
  }
  S.buf = newBuffer();
  S.smoother.reset(); S.weak.reset();
  S.tracker.reset();
  S.lastLive = 0;
  S.recording = true;
  setLive(null, 'none', 'Hold still and breathe normally…');
}

/** Automatic length: ask the server whether the rate is already clear. If it is, that result counts. */
async function lookEarly() {
  const buf = S.buf, trace = buildTrace();
  let result;
  try { result = await api('/api/analyze', apiTrace(trace)); } catch { return; } // the analysis at the end reports problems
  if (!S.recording || S.buf !== buf) return;
  if (result.summary.hr_bpm != null) { stopRecording(); showResult(result, trace); return; }
  S.veto = result.evidence.checks.find((c) => !c.pass && ['light_rhythm', 'head_rhythm'].includes(c.id))?.action || null;
  S.guess = result.summary.rough_bpm ?? result.summary.weak_bpm ?? null;
}

function stopRecording() {
  S.recording = false;
  clearInterval(S.replayTimer); S.replayTimer = null;
  S.wakeLock?.release?.().catch(() => {}); S.wakeLock = null;
  $('#btn-stop').disabled = true;
  $('#btn-measure').disabled = !(S.running || S.mode === 'sample');
  $('#progress-bar').style.width = '0%';
  if (S.mode === 'video') $('#video').pause();
}

function finishRecording(aborted = false) {
  if (!S.recording) return;
  stopRecording();
  if ($('#tab-measure').hidden) releaseCamera();
  const B = S.buf;
  const dur = B.t.length ? (B.t[B.t.length - 1] - B.t[0]) / 1000 : 0;
  if (aborted && dur < 10) { setLive(null, 'none', 'Stopped.'); return; }
  if (B.t.length < 30 || dur < 8) {
    setLive(null, 'poor', S.mode === 'video' ? 'No usable face was found in this video - it needs a clearly visible, front-facing face.'
      : 'Too little signal was recorded - keep your face in view and try again.');
    return;
  }
  analyzeSession(buildTrace());
}

/** The recording so far in the format of /api/analyze. */
function buildTrace() {
  const B = S.buf, mode = effectiveMode(), t0 = B.t[0];
  const rgb3 = (px) => [+px[0].toFixed(3), +px[1].toFixed(3), +px[2].toFixed(3)];
  const source = S.mode === 'sample' ? (S.replaySource || 'sample') : S.mode === 'video' ? 'video' : 'camera';
  const trace = {
    mode, t: B.t.map((v) => +(v - t0).toFixed(2)), rgb: B.r.map((r, i) => rgb3([r, B.g[i], B.b[i]])),
    synthetic: S.mode === 'sample' && !!S.replaySynthetic,
    source, mains_hz: source === 'camera' ? mainsHz() : null,
    device: navigator.userAgent.slice(0, 120),
    recorded_at: new Date().toISOString(),
  };
  if (S.mode === 'sample' && S.replayDeclared) trace.declared_source = S.replayDeclared;
  if (S.mode === 'video') trace.video_name = S.videoName.slice(0, 80);
  if (mode === 'face') {
    Object.assign(trace, { face_present: B.face, motion: B.motion.map((v) => +v.toFixed(4)), luma: B.luma.map((v) => +v.toFixed(2)), clip: B.clip.map((v) => +v.toFixed(4)) });
    if (B.hasRegions && REGIONS.every((k) => B.reg[k].length === B.t.length)) {
      trace.regions = Object.fromEntries(REGIONS.map((k) => [k, B.reg[k].map(rgb3)]));
    }
    // Two references without a heartbeat: the wall behind the person and the position of the head.
    const wall = filled(B.wall), head = filled(B.head), eyes = median(B.eyes.filter((v) => v));
    if (wall) trace.background = wall.map(rgb3);
    if (head && eyes) trace.head = head.map(([x, y]) => [+((x - head[0][0]) / eyes).toFixed(4), +((y - head[0][1]) / eyes).toFixed(4)]);
    else if (head) trace.head = head; // a saved trace: already in eye distances
  } else trace.sat = B.sat.map((v) => +v.toFixed(4));
  return trace;
}

/** Repeats the last value where a frame has none; null when more than 10% of the frames have none. */
function filled(values) {
  if (values.filter(Boolean).length < 0.9 * values.length) return null;
  let last = values.find(Boolean);
  return values.map((v) => (last = v || last));
}

/** The subset of a stored trace the API accepts (metadata such as device stays local). */
function apiTrace(trace) {
  const keep = ['mode', 't', 'rgb', 'face_present', 'motion', 'luma', 'clip', 'sat', 'regions', 'background', 'head', 'mains_hz', 'reference_bpm', 'synthetic', 'source'];
  return Object.fromEntries(keep.filter((k) => trace[k] != null).map((k) => [k, trace[k]]));
}

async function analyzeSession(trace) {
  releaseCamera();
  setLive(null, 'none', 'Analysing on the server…');
  let result;
  try {
    result = await api('/api/analyze', apiTrace(trace));
  } catch (e) {
    setLive(null, 'poor', `Analysis failed: ${e.message}`);
    toast(`Analysis failed: ${e.message}`, 6000);
    return;
  }
  showResult(result, trace);
}

function showResult(result, trace) {
  if (S.result) S.prevResult = S.result;
  S.result = result;
  S.lastTrace = trace;
  S.challenges = []; S.lastChallenge = null; S.lastExplain = null;
  setLive(null, 'none', 'Done – see the Results tab.');
  renderResults();
  setTab('results');
  explain();
}

// ------------------------------------------------------------------ optional video file input
// The live camera is the main way to measure. A recorded video is an optional extra for
// testing without a camera: it is decoded and analysed in this browser and never uploaded.

async function openVideoFile(file) {
  if (!file) return;
  if (!(file.type || '').startsWith('video/') && !/\.(mp4|m4v|mov|webm|ogv|mkv)$/i.test(file.name)) {
    toast('Please choose a video file.'); return;
  }
  stopCamera();
  const video = $('#video');
  S.videoUrl = URL.createObjectURL(file);
  S.videoName = file.name || 'video';
  $('#stage-hint').textContent = 'Loading the video and the face tracker…';
  try {
    await new Promise((resolve, reject) => {
      video.onloadedmetadata = resolve;
      video.onerror = () => reject(new Error('this browser cannot decode it - try MP4 (H.264) or WebM'));
      video.src = S.videoUrl;
    });
    // WebM files written by browsers (MediaRecorder) often report an infinite duration
    // until the end has been seeked once.
    if (!Number.isFinite(video.duration)) {
      await new Promise((r) => {
        video.addEventListener('durationchange', r, { once: true });
        setTimeout(r, 3000);
        video.currentTime = 1e7;
      });
      await new Promise((r) => { video.addEventListener('seeked', r, { once: true }); video.currentTime = 0; });
    }
    const d = video.duration;
    if (!Number.isFinite(d) || d < 10) throw new Error('it must be at least 10 seconds long');
    if (d > 120) toast('Only the first 60 seconds will be analysed.', 5000);
    video.pause();
    await ensureLandmarker();
    $('#stage-msg').hidden = true;
    S.running = true; newClock(); S.frameTimes = [];
    $('#btn-measure').disabled = false;
    setLive(null, 'none', `${S.videoName} · ${Math.round(d)} s. Press Analyse video – it plays once while the colour trace is extracted.`);
    scheduleFrame();
  } catch (e) {
    toast(`Could not open the video: ${e.message}`, 6000);
    stopCamera();
    $('#stage-msg').hidden = false;
    $('#stage-hint').textContent = 'Choose a video file below.';
  }
}

/**
 * Face tracking can be slower than the video. Frame timestamps come from the video's own
 * timeline, so playing it slower lets every frame be analysed without distorting timing.
 */
function adaptPlayback(mediaTime) {
  const v = S.vid, video = $('#video');
  if (!v || v.done) return;
  v.frames.push(mediaTime);
  while (v.frames.length && mediaTime - v.frames[0] > 2) v.frames.shift();
  if (mediaTime - v.lastCheck < 2 || v.frames.length < 3) return;
  v.lastCheck = mediaTime;
  const eff = (v.frames.length - 1) / (v.frames[v.frames.length - 1] - v.frames[0]); // frames per video second
  if (v.prevEff != null && eff < v.prevEff * 1.25) { v.done = true; return; } // the file itself has few frames
  if (eff < 24 && video.playbackRate > 0.25) {
    v.prevEff = eff;
    video.playbackRate /= 2;
    v.frames = [];
    $('#live-reason').textContent = `Reading the video at ${video.playbackRate}× speed so every frame can be analysed…`;
  } else v.done = true;
}

async function beginVideo() {
  const video = $('#video');
  if (!video.getAttribute('src')) return;
  S.durationS = Math.min(60, video.duration - 0.1);
  video.pause();
  if (video.currentTime > 0) {
    await new Promise((r) => { video.addEventListener('seeked', r, { once: true }); video.currentTime = 0; });
  }
  S.buf = newBuffer();
  S.smoother.reset(); S.weak.reset();
  S.tracker.reset();
  S.lastLive = 0;
  newClock();
  S.vid = { frames: [], lastCheck: 0, prevEff: null, done: false };
  video.playbackRate = 1;
  S.recording = true;
  video.onended = () => { if (S.recording) finishRecording(); };
  setLive(null, 'none', 'Reading the video…');
  try { await video.play(); } catch (e) { toast(`Playback failed: ${e.message}`); finishRecording(true); }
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
  S.replaySource = typeof src === 'string' ? 'sample' : 'import';
  S.replayDeclared = typeof src === 'string' ? null : (tr.source || null);
  const reg = tr.regions && REGIONS.every((k) => tr.regions[k]?.length === tr.t.length) ? tr.regions : null;
  const dur = (tr.t[tr.t.length - 1] - tr.t[0]) / 1000;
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
        regions: reg ? Object.fromEntries(REGIONS.map((k) => [k, reg[k][i]])) : null,
        wall: tr.background?.[i], head: tr.head?.[i],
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
  const rough = s.hr_bpm == null && s.rough_bpm != null, weak = !rough && s.hr_bpm == null && s.weak_bpm != null;
  b.textContent = s.hr_bpm != null ? Math.round(s.hr_bpm) : rough ? `~${Math.round(s.rough_bpm)}` : weak ? `~${Math.round(s.weak_bpm)}` : '—';
  b.classList.toggle('withheld', s.hr_bpm == null && !rough && !weak);
  b.classList.toggle('approx-val', rough);
  b.classList.toggle('weak-val', weak);
  $('#res-rough').hidden = !rough;
  $('#res-weak').hidden = !weak;
  $('#res-weak-low').hidden = !(weak && s.weak_certainty < WEAK_UNSURE);
  $('#res-mode').textContent = r.mode === 'finger' ? 'fingertip (contact PPG)' : 'face (rPPG)';
  const q = $('#res-quality');
  q.className = `badge q-${rough ? 'fair' : s.level}`;
  q.textContent = rough ? 'Rough estimate · faint pulse' : weak ? 'Weak signal · best guess' : s.hr_bpm == null ? (s.withheld_by?.length ? 'Withheld · a critical check failed' : 'Withheld · signal too weak')
    : `${s.level[0].toUpperCase()}${s.level.slice(1)} signal`;
  $('#res-iqr').textContent = s.hr_iqr ? `${s.hr_iqr[0]}–${s.hr_iqr[1]} bpm` : '--';
  $('#res-acc').textContent = `${Math.round(100 * s.accepted_fraction)}% of ${s.n_windows}`;
  $('#res-end').textContent = s.hr_end_bpm != null ? `${s.hr_end_bpm} bpm` : '--';
  $('#res-snr').textContent = s.snr_db_last30s != null ? `${s.snr_db_last30s} dB` : '--';
  $('#res-agree').textContent = s.pos_chrom_median_diff != null ? `±${s.pos_chrom_median_diff} bpm` : 'n/a';
  $('#res-dur').textContent = s.used_part_s ? `${Math.round(s.duration_s)} s used (${Math.round(s.used_part_s[0])}–${Math.round(s.used_part_s[1])} s), the rest was disturbed` : `${s.duration_s} s`;
  $('#res-issues').textContent = s.withheld_by?.length ? `${rough ? 'Only rough because of' : weak ? 'Only a guess because of' : 'Hidden by'}: ${s.withheld_by.join('; ')}`
    : s.top_issues?.length ? s.top_issues.slice(0, 2).join('; ') : 'none';
  $('#res-checks').textContent = r.evidence ? `${r.evidence.passed} of ${r.evidence.total} passed` : '--';
  $('#res-disclaimer').textContent = r.disclaimer;
  $('#res-hash').textContent = r.receipt
    ? `Signal SHA-256 ${r.receipt.signal_sha256.slice(0, 16)}… · ${r.receipt.algorithm} · v${r.receipt.app_version}` : '';
  $('#ref-bpm').value = '';
  $('#explain-out').replaceChildren();
  $('#ask-out').replaceChildren();
  renderEvidence();
  renderRetake();
  renderStressButtons();
  $('#stress-out').hidden = true;
  renderResultCharts();
}

// ------------------------------------------------------------------ evidence checks

function fmtCheck(c) {
  const v = c.value;
  if (v == null) return '--';
  if (['face_presence', 'windows_accepted', 'overexposure', 'saturation'].includes(c.id)) return `${Math.round(100 * v)}%`;
  if (c.id === 'rate_certainty') return `${Math.min(99, Math.floor(100 * v))}%`; // never claim 100%
  if (c.unit === '%') return `${v.toFixed(2)}%`;
  if (c.id === 'region_consensus') return `${v} agree`;
  if (c.unit === 'fps') return `${Math.round(v)} fps`;
  if (c.unit === 's') return `${v.toFixed(c.id === 'duration' ? 0 : 2)} s`;
  if (c.unit === 'bpm') return `${v.toFixed(1)} bpm`;
  if (c.unit === 'dB') return `${v.toFixed(1)} dB`;
  return Number(v).toFixed(Math.abs(v) >= 10 ? 0 : 2);
}

// Server text uses ASCII; show proper symbols.
const pretty = (t) => String(t ?? '').replace(/>=/g, '≥').replace(/<=/g, '≤').replace(/ - /g, ' – ');

function checkRow(c) {
  return el('li', { class: `check ${c.pass ? 'pass' : 'fail'}` },
    el('span', { class: 'check-name' }, c.label, c.critical ? el('span', { class: 'crit' }, 'critical') : null),
    el('span', { class: 'check-val' }, fmtCheck(c)),
    el('span', { class: 'check-rule' }, `needs ${pretty(c.rule)}`),
    c.detail ? el('span', { class: 'check-detail' }, pretty(c.detail)) : null,
    !c.pass ? el('span', { class: 'check-action' }, pretty(c.action)) : null);
}

/** Failed checks stay visible; the full list sits one click deeper. */
function renderEvidence() {
  const ev = S.result.evidence;
  const box = $('#checks');
  if (!ev) { box.replaceChildren(el('p', { class: 'fine' }, 'No evidence checks for this result.')); return; }
  const failed = ev.checks.filter((c) => !c.pass);
  const groups = new Map();
  for (const c of ev.checks) { if (!groups.has(c.group)) groups.set(c.group, []); groups.get(c.group).push(c); }
  box.replaceChildren(
    failed.length
      ? el('ul', { class: 'checks failed-list' }, failed.map(checkRow))
      : el('p', { class: 'all-pass' }, `All ${ev.total} checks passed.`),
    el('details', { class: 'details checks-all' },
      el('summary', {}, `All checks · ${ev.passed} of ${ev.total} passed`),
      ...[...groups].map(([g, list]) => el('div', { class: 'check-group' },
        el('h3', {}, g), el('ul', { class: 'checks' }, list.map(checkRow))))));
}

function renderRetake() {
  const ev = S.result.evidence;
  const adv = ev?.advice;
  $('#retake-head').textContent = adv ? adv.headline : '';
  $('#retake-text').textContent = adv ? pretty(adv.text) : '';
  $('#retake-steps').replaceChildren(...(adv?.steps || []).map((t) => el('li', {}, pretty(t))));
  const prev = S.prevResult, cur = S.result;
  const box = $('#compare');
  if (!prev?.evidence || !ev || prev.receipt?.signal_sha256 === cur.receipt?.signal_sha256) { box.hidden = true; return; }
  box.hidden = false;
  const bpm = (r) => (r.summary.hr_bpm != null ? `${Math.round(r.summary.hr_bpm)} bpm`
    : r.summary.rough_bpm != null ? `~${Math.round(r.summary.rough_bpm)} bpm (rough)`
      : r.summary.weak_bpm != null ? `~${Math.round(r.summary.weak_bpm)} bpm (guess)` : 'hidden');
  const fact = (k, v) => el('div', {}, el('dt', {}, k), el('dd', {}, v));
  $('#compare-facts').replaceChildren(
    fact('Estimate', `${bpm(prev)} → ${bpm(cur)}`),
    fact('Checks passed', `${prev.evidence.passed}/${prev.evidence.total} → ${ev.passed}/${ev.total}`),
    fact('Grade', `${prev.summary.level} → ${cur.summary.level}`));
  const passedPrev = new Set(prev.evidence.checks.filter((c) => c.pass).map((c) => c.id));
  const passedNow = new Set(ev.checks.filter((c) => c.pass).map((c) => c.id));
  const label = (id) => ev.checks.find((c) => c.id === id)?.label || id;
  const fixed = [...passedNow].filter((id) => !passedPrev.has(id) && prev.evidence.checks.some((c) => c.id === id)).map(label);
  const broke = [...passedPrev].filter((id) => !passedNow.has(id) && ev.checks.some((c) => c.id === id)).map(label);
  const notes = [];
  if (fixed.length) notes.push(`Now passing: ${fixed.join(', ')}.`);
  if (broke.length) notes.push(`Now failing: ${broke.join(', ')}.`);
  if (prev.mode !== cur.mode) notes.push(`Different modes (${prev.mode} → ${cur.mode}), so some checks differ.`);
  $('#compare-notes').textContent = notes.join(' ') || 'The same checks passed both times.';
}

// ------------------------------------------------------------------ stress tests

function renderStressButtons() {
  const box = $('#stress-buttons');
  const all = S.config?.challenges || {};
  const r = S.result;
  box.replaceChildren(...Object.entries(all).map(([kind, c]) => {
    const okMode = c.modes.includes(r.mode);
    const okRegions = !c.needs_regions || !!S.lastTrace?.regions;
    const b = el('button', {
      class: 'btn ghost', type: 'button', 'data-kind': kind,
      title: !okMode ? `Not available in ${r.mode} mode` : !okRegions ? 'Needs a recording made with this version (per-region colours)' : c.description,
    }, c.title);
    b.disabled = !(okMode && okRegions);
    b.addEventListener('click', () => runChallenge(kind));
    return b;
  }));
}

function challengeVerdict(kind, orig, ch) {
  const o = orig.summary.hr_bpm, c = ch.summary.hr_bpm;
  const round = (v) => Math.round(v);
  const by = ch.summary.withheld_by || [];
  const hiddenBy = by.length ? `the “${by.join('” and “')}” check${by.length > 1 ? 's' : ''}` : 'the quality gate';
  if (kind === 'one_sided' && c != null && o != null && Math.abs(c - o) <= 3) {
    return { tone: 'good', text: `Outvoted. The forehead and the other cheek still agree, so the flickering cheek was given little weight and the estimate stayed at ${round(c)} bpm.` };
  }
  if (kind === 'dropout' || kind === 'one_sided') {
    return c == null
      ? { tone: 'good', text: `Caught. ${hiddenBy[0].toUpperCase()}${hiddenBy.slice(1)} failed, so the number was hidden instead of showing a corrupted value.` }
      : { tone: 'poor', text: `Not caught: the changed copy still reported ${round(c)} bpm.` };
  }
  if (kind === 'flicker') {
    const g = ch.summary.hr_green_last30s;
    if (c != null && o != null && Math.abs(c - o) <= 3) {
      return { tone: 'good', text: `It held: still ${round(c)} bpm. The GREEN baseline alone would now read ${g != null ? round(g) : '--'} bpm. That is why HiperPulse combines all three colours.` };
    }
    return { tone: c == null ? 'good' : 'fair', text: c == null ? `The flicker made the checks hide the number (${hiddenBy}).` : `The estimate moved to ${round(c)} bpm.` };
  }
  if (c != null && o != null && Math.abs(c - o) <= 3) {
    return { tone: 'good', text: `Removed. The wall behind you showed the same light, so the app could take it out and the estimate stayed at ${round(c)} bpm. A light that reaches only your face would still pass. The checks can show that a signal is clean and consistent. They can't prove it comes from a heartbeat.` };
  }
  if (c != null) {
    return { tone: 'fair', text: `Not caught. This is a known limitation. The fake light read ${round(c)} bpm and ${ch.evidence.passed} of ${ch.evidence.total} checks passed. The checks can show that a signal is clean and consistent. They can't prove it comes from a heartbeat.` };
  }
  if (by.includes('Room light not pulsing')) {
    return { tone: 'good', text: 'Caught. The wall behind you pulsed in the same rhythm, so the “Room light not pulsing” check hid the number. A light that reaches only your face would still pass. The checks can show that a signal is clean and consistent. They can\'t prove it comes from a heartbeat.' };
  }
  return { tone: 'good', text: `This time the checks hid the number (${hiddenBy}).` };
}

async function runChallenge(kind) {
  const r = S.result, tr = S.lastTrace;
  if (!r || !tr) return;
  const buttons = $$('#stress-buttons button');
  const was = buttons.map((b) => b.disabled);
  buttons.forEach((b) => { b.disabled = true; });
  $('#stress-out').hidden = false;
  $('#stress-title').textContent = S.config.challenges[kind].title;
  $('#stress-desc').replaceChildren(el('span', { class: 'spinner' }, 'Analysing a changed copy…'));
  $('#stress-facts').replaceChildren();
  $('#stress-verdict').textContent = '';
  try {
    const ch = await api('/api/challenge', { kind, trace: apiTrace(tr) });
    if (S.result !== r) return; // a new measurement arrived meanwhile
    const v = challengeVerdict(kind, r, ch);
    const bpm = (x) => (x.summary.hr_bpm == null ? 'hidden' : `${Math.round(x.summary.hr_bpm)} bpm`);
    const failed = ch.evidence.checks.filter((c) => !c.pass).map((c) => c.label);
    const fact = (k, val) => el('div', {}, el('dt', {}, k), el('dd', {}, val));
    $('#stress-desc').textContent = pretty(`${ch.challenge.description} Expected: ${ch.challenge.expect}`);
    $('#stress-facts').replaceChildren(
      fact('Estimate', `${bpm(r)} → ${bpm(ch)}`),
      fact('Checks passed', `${r.evidence.passed}/${r.evidence.total} → ${ch.evidence.passed}/${ch.evidence.total}`),
      fact('Failed in the copy', failed.length ? failed.join(', ') : 'none'));
    const verdict = $('#stress-verdict');
    verdict.textContent = v.text;
    verdict.className = `verdict ${v.tone}`;
    S.lastChallenge = ch;
    renderStressCharts();
    S.challenges = S.challenges.filter((x) => x.kind !== kind);
    S.challenges.push({
      kind, title: ch.challenge.title, transformation: ch.challenge.description,
      original_signal_sha256: r.receipt.signal_sha256, changed_signal_sha256: ch.receipt.signal_sha256,
      estimate_bpm: ch.summary.hr_bpm, withheld_by: ch.summary.withheld_by,
      checks_passed: ch.evidence.passed, checks_total: ch.evidence.total, failed_checks: failed,
      outcome: v.text, run_at: new Date().toISOString(),
    });
  } catch (e) {
    $('#stress-desc').textContent = `Stress test failed: ${e.message}`;
  } finally {
    buttons.forEach((b, i) => { b.disabled = was[i]; });
  }
}

function renderStressCharts() {
  const r = S.result, ch = S.lastChallenge;
  if (!r || !ch || $('#stress-out').hidden) return;
  drawWave($('#stress-wave'), r.waveform.y, r.summary.level, ch.waveform.y);
  drawSpectrum($('#stress-spec'), r.spectrum.bpm, r.spectrum.power, null, ch.spectrum);
}

// ------------------------------------------------------------------ evidence receipt

function buildReceipt() {
  const r = S.result, s = r.summary, ev = r.evidence || { checks: [] };
  const provenance = {
    declared_source: r.source || 'unknown',
    synthetic: !!r.synthetic,
    authenticated: false,
    note: 'The source is declared by the browser and is not authenticated. signal_sha256 identifies the exact numbers analysed (rounded to 3 decimals); it is not a signature and does not prove the trace came from a camera or a person.',
  };
  if (S.lastTrace?.declared_source) provenance.declared_by_imported_file = S.lastTrace.declared_source;
  if (S.lastTrace?.video_name) provenance.video_file = S.lastTrace.video_name;
  return {
    application: 'HiperPulse',
    app_version: r.receipt?.app_version, algorithm: r.receipt?.algorithm, git_sha: r.receipt?.git_sha,
    analyzed_at: r.receipt?.analyzed_at, receipt_created_at: new Date().toISOString(),
    signal_sha256: r.receipt?.signal_sha256, frames: r.receipt?.frames,
    mode: r.mode, provenance,
    result: {
      estimate_bpm: s.hr_bpm, withheld: s.hr_bpm == null, rough_estimate_bpm: s.hr_bpm == null ? s.rough_bpm ?? null : null,
      weak_signal_guess_bpm: s.weak_bpm ?? null, grade: s.level,
      last_10_seconds_bpm: s.hr_end_bpm ?? null, middle_50_percent_bpm: s.hr_iqr, region_weights: s.region_weights ?? null,
      windows_accepted_fraction: s.accepted_fraction, windows: s.n_windows,
      duration_s: s.duration_s, snr_db_last30s: s.snr_db_last30s,
      pos_vs_chrom_median_difference_bpm: s.pos_chrom_median_diff, green_baseline_bpm: s.hr_green_last30s ?? null,
    },
    evidence: {
      passed: ev.passed, total: ev.total, score_meaning: ev.score_meaning, withheld_by: s.withheld_by || [],
      checks: ev.checks.map(({ id, label, group, value, unit, rule, pass, critical, detail }) => ({ id, label, group, value, unit, rule, pass, critical, detail })),
    },
    next_attempt: ev.advice || null,
    reference_bpm: r.reference_bpm ?? null,
    ai_explanation: S.lastExplain,
    stress_tests: S.challenges,
    disclaimer: r.disclaimer,
  };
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
  let keyBtn = null;
  if (res.locked) {
    keyBtn = el('button', { class: 'link', type: 'button' }, 'Enter the access key');
    keyBtn.addEventListener('click', openKeyDialog);
  }
  return el('div', {},
    res.note ? el('p', { class: 'note' }, res.note, keyBtn ? ' ' : null, keyBtn) : null,
    el('p', { class: 'meta' }, `${src}${lat}. ${res.disclaimer || ''}`));
}

function openKeyDialog() {
  const d = $('#key-dialog');
  $('#key-input').value = S.aiKey;
  if (typeof d.showModal === 'function') d.showModal();
}

function updateAiChip() {
  const chip = $('#ai-chip');
  const c = S.config;
  if (!c) return;
  const offline = c.llm_provider === 'none';
  const needKey = !offline && c.ai_key_required;
  chip.className = `chip ai ${offline || (needKey && !S.aiKey) ? 'fair' : 'good'}${needKey ? ' clickable' : ''}`;
  chip.textContent = offline ? 'Gemma 4 offline' : needKey ? (S.aiKey ? 'Gemma 4 · key set' : 'Gemma 4 · key needed') : 'Gemma 4 connected';
  chip.title = offline ? 'No API key set: explanations are rule-based'
    : needKey ? 'This server needs an access key for Gemma 4 - click to enter it' : `Model: ${c.model}`;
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
    $('.by-ai').textContent = res.source === 'template' ? 'Rule-based' : 'Gemma 4';
    S.lastExplain = { source: res.source, model: res.model, headline: x.headline, summary: x.summary,
      uncertainty: x.uncertainty, quality_explanation: x.quality_explanation, tips: x.tips };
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

/** The estimate that covers the same time as the reference reading. */
const comparedEstimate = (s) => ($('#ref-when').value === 'end' ? s.hr_end_bpm ?? s.hr_bpm : s.hr_bpm);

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
      el('td', {}, r.estimate_bpm ?? (r.rough_bpm != null ? `~${r.rough_bpm} (rough)` : r.weak_bpm != null ? `~${r.weak_bpm} (guess)` : '--')), el('td', {}, r.reference_bpm), el('td', {}, err), el('td', {}, q), el('td', {}, del));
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
    for (const k of ['estimate_bpm', 'rough_bpm', 'weak_bpm', 'reference_bpm', 'accepted_fraction', 'snr_db']) o[k] = o[k] === '' || o[k] == null ? null : Number(o[k]);
    return o;
  });
}

// ------------------------------------------------------------------ wiring

function setMode(mode) {
  if (S.recording) return;
  stopCamera();
  S.mode = mode;
  $$('.seg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
  const sample = mode === 'sample', video = mode === 'video';
  $('#sample-controls').hidden = !sample;
  $('#video-controls').hidden = !video;
  $('#alt-input').hidden = mode !== 'face';
  $('#stage-msg').hidden = false;
  $('#btn-camera').hidden = sample || video;
  $('#stage').classList.toggle('mirror', mode === 'face');
  $('#btn-measure').textContent = sample ? 'Play trace' : video ? 'Analyse video' : 'Measure';
  $('#btn-measure').disabled = !sample;
  $('#btn-coach').disabled = true;
  $('#stage-hint').textContent = sample
    ? 'Sample mode replays a saved colour trace through the same pipeline. No camera is used.'
    : video
    ? 'Optional: choose a recorded video of a face below. It is analysed in this browser and never uploaded.'
    : mode === 'finger'
    ? 'Uses the rear camera with the flash on. Cover the lens and flash completely with a fingertip and press lightly.'
    : 'Sit 40–60 cm from the camera, facing a window or lamp. Keep still and don\'t talk while measuring.';
  $$('[data-chip]').forEach((c) => { c.className = 'chip'; });
  setLive(null, 'none', sample ? 'Choose a trace and press Play trace.' : video ? 'Choose a video file to begin.' : 'Start the camera, then press Measure.');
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
  $('#btn-video-mode').addEventListener('click', () => setMode('video'));
  $('#btn-live').addEventListener('click', () => setMode('face'));
  $('#video-file').addEventListener('change', (e) => { openVideoFile(e.target.files[0]); e.target.value = ''; });
  $('#btn-again').addEventListener('click', () => {
    setTab('measure');
    $('#stage').scrollIntoView({ behavior: 'smooth', block: 'center' });
    if (S.mode === 'face' || S.mode === 'finger') startCamera(); // it was switched off after the last measurement
  });
  $('#btn-receipt').addEventListener('click', () => {
    if (!S.result) return;
    const h = S.result.receipt?.signal_sha256?.slice(0, 12) || Date.now();
    download(`hiperpulse-receipt-${h}.json`, JSON.stringify(buildReceipt(), null, 2), 'application/json');
  });
  $('#ai-chip').addEventListener('click', () => { if (S.config?.ai_key_required && S.config.llm_provider !== 'none') openKeyDialog(); });
  $('#key-dialog').addEventListener('close', () => {
    if ($('#key-dialog').returnValue !== 'save') return;
    S.aiKey = $('#key-input').value.trim();
    if (S.aiKey) sessionStorage.setItem('hp.aikey', S.aiKey); else sessionStorage.removeItem('hp.aikey');
    updateAiChip();
    toast(S.aiKey ? 'Access key saved for this tab.' : 'Access key removed.');
    if (S.result) explain();
  });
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
    if (r.synthetic) {
      toast('This is a synthetic test signal, not a person, so it is kept out of the accuracy table.', 6000);
      return;
    }
    const ref = Number($('#ref-bpm').value);
    vlog.add({
      timestamp: new Date().toISOString(), participant: $('#ref-who').value.trim(), mode: r.mode,
      condition: $('#ref-cond').value, estimate_bpm: comparedEstimate(r.summary), reference_bpm: ref,
      rough_bpm: r.summary.hr_bpm == null ? r.summary.rough_bpm ?? null : null, weak_bpm: r.summary.weak_bpm ?? null, compared: $('#ref-when').value,
      quality: r.summary.hr_bpm == null ? 'withheld' : r.summary.level, accepted_fraction: r.summary.accepted_fraction,
      snr_db: r.summary.snr_db_last30s, device: /Mobi/.test(navigator.userAgent) ? 'phone' : 'laptop',
    });
    r.reference_bpm = ref;
    if (S.lastTrace) Object.assign(S.lastTrace, { reference_bpm: ref, reference_read: $('#ref-when').value, condition: $('#ref-cond').value });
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
      if (S.result && !$('#tab-results').hidden) { renderResultCharts(); renderStressCharts(); }
      if (!$('#tab-validation').hidden) renderValidation();
    }, 120);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden && S.recording && S.mode !== 'sample') finishRecording(true); });

  try {
    const r = await fetch('/api/config');
    S.config = await r.json();
    updateAiChip();
  } catch { $('#ai-chip').textContent = 'Server unreachable'; }
}

// ?debug exposes state for automated browser tests.
if (new URLSearchParams(location.search).has('debug')) window.__hp = S;

init();
