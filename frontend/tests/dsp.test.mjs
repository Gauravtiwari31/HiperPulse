// Cross-checks the browser DSP against the Python reference (backend/app/dsp.py).
// Run: node --test frontend/tests
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { analyzeFaceWindow, analyzeFingerWindow, detrend, bandpass, welch, peakFrequency } from '../js/dsp.js';

const here = new URL('.', import.meta.url);
const ref = JSON.parse(readFileSync(new URL('python_reference.json', here)));
const load = (n) => JSON.parse(readFileSync(new URL(`../samples/${n}`, here)));

function windowsOf(tr, winS = 10, stepS = 1) {
  const out = [];
  const t0 = tr.t[0], tEnd = tr.t[tr.t.length - 1];
  for (let end = t0 + winS * 1000; end <= tEnd + 1e-6; end += stepS * 1000) {
    const idx = tr.t.map((t, i) => [t, i]).filter(([t]) => t > end - winS * 1000 && t <= end).map(([, i]) => i);
    const pick = (a) => (a ? idx.map((i) => a[i]) : null);
    out.push({ t: pick(tr.t), r: idx.map((i) => tr.rgb[i][0]), g: idx.map((i) => tr.rgb[i][1]), b: idx.map((i) => tr.rgb[i][2]),
      face: pick(tr.face_present), motion: pick(tr.motion), luma: pick(tr.luma), clip: pick(tr.clip), sat: pick(tr.sat) });
  }
  return out;
}

for (const name of Object.keys(ref)) {
  test(`JS matches Python per-window HR: ${name}`, () => {
    const tr = load(name);
    const fn = tr.mode === 'face' ? analyzeFaceWindow : analyzeFingerWindow;
    const js = windowsOf(tr).map((w) => fn(w));
    const py = ref[name].windows;
    const n = Math.min(js.length, py.length);
    assert.ok(n >= 15);
    let diffs = [];
    for (let i = 0; i < n; i++) if (js[i].hr && py[i].hr) diffs.push(Math.abs(js[i].hr - py[i].hr));
    diffs.sort((a, b) => a - b);
    const med = diffs[diffs.length >> 1];
    assert.ok(med < 1.0, `median |JS-Py| = ${med}`);
    const jsTrue = js.filter((w) => w.hr).map((w) => Math.abs(w.hr - tr.true_hr_bpm)).sort((a, b) => a - b);
    assert.ok(jsTrue[jsTrue.length >> 1] < 3, 'JS recovers the injected HR');
  });
}

test('bandpass removes DC and keeps in-band sine', () => {
  const fs = 30, x = Array.from({ length: 600 }, (_, i) => 50 + Math.sin(2 * Math.PI * 1.2 * i / fs));
  const y = bandpass(detrend(x), fs, 0.7, 3.0);
  const f = peakFrequency(welch(y, fs), [0.7, 3.0]);
  assert.ok(Math.abs(f - 1.2) < 0.02, `peak ${f}`);
});
