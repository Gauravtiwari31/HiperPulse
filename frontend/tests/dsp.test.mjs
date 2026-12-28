// Cross-checks the browser DSP against the Python reference (backend/app/dsp.py) and tests
// the parts that only run in the browser (live tracking, face pixel selection).
// Run: node --test frontend/tests/*.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LIVE_LEAD_S, LIVE_WINDOW_S, mainsHz } from '../js/config.js';
import { analyzeFaceWindow, analyzeFingerWindow, detrend, bandpass, fuse, grade, welch, peakFrequency, RateTracker } from '../js/dsp.js';
import { ROIS, sampleBackground, sampleFace } from '../js/roi.js';

const here = new URL('.', import.meta.url);
const ref = JSON.parse(readFileSync(new URL('python_reference.json', here)));
const load = (n) => JSON.parse(readFileSync(new URL(`../samples/${n}`, here)));
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];

/** Replays a trace the way app.js does: one update per second on the newest seconds. */
function live(tr, change = (w) => w) {
  const out = [], tracker = new RateTracker();
  const col = (px, c) => px.map((v) => v[c]);
  for (let end = tr.t[0] + LIVE_WINDOW_S * 1000; end <= tr.t[tr.t.length - 1] + 1e-6; end += 1000) {
    const idx = tr.t.map((t, i) => [t, i]).filter(([t]) => t > end - (LIVE_WINDOW_S + LIVE_LEAD_S) * 1000 && t <= end).map(([, i]) => i);
    const pick = (a) => (a ? idx.map((i) => a[i]) : null);
    const rgb = pick(tr.rgb);
    const win = { t: pick(tr.t), r: col(rgb, 0), g: col(rgb, 1), b: col(rgb, 2),
      face: pick(tr.face_present), motion: pick(tr.motion), luma: pick(tr.luma), clip: pick(tr.clip), sat: pick(tr.sat) };
    if (tr.background) { const p = pick(tr.background); win.wall = { r: col(p, 0), g: col(p, 1), b: col(p, 2) }; }
    if (tr.regions) win.regions = Object.fromEntries(Object.entries(tr.regions).map(([k, v]) => { const p = pick(v); return [k, { r: col(p, 0), g: col(p, 1), b: col(p, 2) }]; }));
    out.push((tr.mode === 'face' ? analyzeFaceWindow : analyzeFingerWindow)(change(win), tracker, 1));
  }
  return out;
}

for (const name of Object.keys(ref)) {
  test(`JS matches Python per-window HR: ${name}`, () => {
    const tr = load(name), js = live(tr), py = ref[name].windows;
    const n = Math.min(js.length, py.length);
    assert.ok(n >= 15);
    const diffs = [];
    for (let i = 0; i < n; i++) if (js[i].hr && py[i].hr) diffs.push(Math.abs(js[i].hr - py[i].hr));
    assert.ok(diffs.length >= 15 && median(diffs) < 1.0, `median |JS-Py| = ${median(diffs)}`);
    const errors = js.filter((w) => w.hr).map((w) => Math.abs(w.hr - tr.true_hr_bpm));
    assert.ok(median(errors) < 3, 'JS recovers the injected HR');
    assert.ok(js.filter((w) => w.level !== 'poor').length >= 0.8 * js.length, 'the live number is shown');
  });
}

test('one corrupted cheek is outvoted and never shown', () => {
  const tr = load('synthetic_face_72bpm.json');
  const shown = live(tr, (w) => {
    const c = w.regions.right_cheek, f = w.t.map((t) => 0.03 * Math.sin(2 * Math.PI * 1.85 * t / 1000));
    w.regions.right_cheek = { r: c.r.map((v, i) => v * (1 + 0.43 * f[i])), g: c.g.map((v, i) => v * (1 + f[i])), b: c.b.map((v, i) => v * (1 + 0.69 * f[i])) };
    return w;
  }).filter((w) => w.level !== 'poor');
  assert.ok(shown.length >= 10, `shown ${shown.length}`);
  for (const w of shown) assert.ok(Math.abs(w.hr - 72) < 4, `showed ${w.hr}`);
});

test('without region colours the overall trace is used', () => {
  const tr = load('synthetic_face_72bpm.json');
  delete tr.regions;
  assert.ok(Math.abs(median(live(tr).map((w) => w.hr)) - 72) < 3);
});

test('a number needs one clear rate and then stays on screen', () => {
  const tone = (hz, noise, seed = 1) => {
    let s = seed;
    const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647 - 0.5; };
    return Float64Array.from({ length: 300 }, (_, i) => Math.sin(2 * Math.PI * hz * i / 30) + noise * rnd());
  };
  const certainty = (make) => {
    const tk = new RateTracker();
    let last;
    for (let i = 0; i < 12; i++) { const x = make(i), e = tk.estimate(x); last = tk.certainty(x, e.hz); tk.keep({ ...e, ...last }); }
    return last.certain;
  };
  assert.ok(certainty(() => tone(1.2, 0)) > 0.99, 'steady tone');
  assert.ok(certainty((i) => tone(0.8 + 0.17 * i, 0)) < 0.7, 'a rate that jumps all the time');
  const levels = live(load('synthetic_face_72bpm.json')).map((w) => w.level !== 'poor');
  const start = levels.indexOf(true);
  assert.ok(start >= 0 && start < 10 && levels.slice(start).every(Boolean), `on screen: ${levels}`);
});

test('an unclear rate is not called a problem of the recording', () => {
  const unclear = grade(-3, { certain: 0.4, facePresent: 1, motion: 0.01, luma: 120 });
  assert.ok(unclear.level === 'poor' && unclear.waiting);
  const dark = grade(-3, { certain: 0.4, facePresent: 1, motion: 0.01, luma: 30 });
  assert.ok(dark.level === 'poor' && !dark.waiting && dark.reasons[0].startsWith('Too dark'));
});

test('no signal gives no number', () => {
  const n = 400, flat = Array(n).fill(120), t = flat.map((_, i) => i * 33.3);
  const w = analyzeFaceWindow({ t, r: flat, g: flat, b: flat });
  assert.equal(w.level, 'poor');
});

test('tracker ignores one bad window but follows a slow change', () => {
  const tone = (hz, noise = 0) => Float64Array.from({ length: 300 }, (_, i) => Math.sin(2 * Math.PI * hz * i / 30) + noise * Math.sin(2 * Math.PI * 2.4 * i / 30));
  const tk = new RateTracker();
  const step = (x) => { const e = tk.estimate(x); tk.keep(e); return e.hz * 60; };
  for (let i = 0; i < 8; i++) step(tone(1.2));
  assert.ok(Math.abs(step(tone(1.2, 1.5)) - 72) < 2, 'one window with a stronger wrong peak');
  let bpm = 72, hr = 72;
  for (let i = 0; i < 15; i++) { hr -= 1; bpm = step(tone(hr / 60)); }
  assert.ok(Math.abs(bpm - hr) < 2, `followed to ${bpm}, true ${hr}`);
});

test('fusion favours the better region and survives an empty one', () => {
  const s = Float64Array.from({ length: 300 }, (_, i) => Math.sin(i / 4));
  const { w } = fuse([s, s, new Float64Array(300)], [1, 0.25, 0]);
  assert.ok(Math.abs(w[0] - 0.8) < 1e-9 && w[2] === 0);
});

test('bandpass removes DC and keeps in-band sine', () => {
  const fs = 30, x = Array.from({ length: 600 }, (_, i) => 50 + Math.sin(2 * Math.PI * 1.2 * i / fs));
  const f = peakFrequency(welch(bandpass(detrend(x), fs, 0.7, 3.0), fs), [0.7, 3.0]);
  assert.ok(Math.abs(f - 1.2) < 0.02, `peak ${f}`);
});

// ---------------------------------------------------------------- face pixels

/** A flat face of one colour with dark hair strands over 20% of every region. */
function face([r, g, b], scale = 1) {
  const width = 320, height = 240, data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const hair = i % width % 10 < 2, tex = 1 + 0.05 * Math.sin(i / 7);
    [r, g, b].forEach((v, c) => { data[4 * i + c] = hair ? 28 : v * tex * scale; });
  }
  const lm = Array.from({ length: 478 }, () => ({ x: 0, y: 0 }));
  const ring = (ids, cx, cy) => ids.forEach((id, i) => { const a = 6.283 * i / ids.length; for (const k of [id].flat()) lm[k] = { x: cx + 0.07 * Math.cos(a), y: cy + 0.08 * Math.sin(a) }; });
  ring(ROIS.forehead, 0.5, 0.25); ring(ROIS.left_cheek, 0.65, 0.55); ring(ROIS.right_cheek, 0.35, 0.55);
  return sampleFace({ data, width, height }, lm);
}

for (const [name, rgb] of Object.entries({
  'light skin': [196, 152, 128], 'light skin, cool light': [157, 147, 148], 'dark skin': [98, 66, 52], 'dark skin, cool light': [53, 44, 44],
})) {
  test(`pixels: hair is left out and the full pulse is kept (${name})`, () => {
    const a = face(rgb, 1), b = face(rgb, 1.02); // everything 2% brighter
    assert.ok(a.used > 0.75 && a.used < 0.85, `used ${a.used}`);
    assert.ok(Math.abs(a.rgb[1] - rgb[1]) < 0.03 * rgb[1], `green ${a.rgb[1]}`);
    const change = b.rgb[1] / a.rgb[1] - 1;
    assert.ok(change > 0.014 && change < 0.026, `2% change measured as ${(100 * change).toFixed(2)}%`);
    assert.deepEqual(Object.keys(a.regions), Object.keys(ROIS));
  });
}

test('the wall is measured without the head, and not at all when the face fills the picture', () => {
  const width = 320, height = 240, data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const o = 4 * (y * width + x), head = Math.abs(x - 160) < 45 && Math.abs(y - 110) < 70;
    data.set(head ? [190, 140, 110, 255] : x < 160 ? [90, 100, 110, 255] : [130, 120, 110, 255], o);
  }
  const face = (w, h, dx = 0) => [[-1, -1], [1, 1], [-1, 1], [1, -1]].map(([a, b]) => ({ x: 0.5 + dx + a * w / 2, y: 110 / 240 + b * h / 2 }));
  const wall = sampleBackground({ data, width, height }, face(0.24, 0.42));
  assert.ok(Math.abs(wall[0] - 110) < 1 && Math.abs(wall[2] - 110) < 1, `wall ${wall}`);
  // A tiny movement of the head must not change what counts as wall.
  assert.deepEqual(sampleBackground({ data, width, height }, face(0.24, 0.42, 0.003)), wall);
  assert.equal(sampleBackground({ data, width, height }, face(0.95, 0.95)), null);
});

test('mains frequency from the time zone', () => {
  assert.equal(mainsHz('Asia/Kolkata'), 50); assert.equal(mainsHz('Asia/Calcutta'), 50); assert.equal(mainsHz('Europe/Berlin'), 50);
  assert.equal(mainsHz('America/New_York'), 60); assert.equal(mainsHz('Asia/Seoul'), 60);
  for (const z of ['Asia/Tokyo', 'America/Santiago', 'UTC', '']) assert.equal(mainsHz(z), null, z);
});
