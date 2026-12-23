// Live signal processing in the browser. Mirrors backend/app/dsp.py (the authoritative
// implementation used for final session numbers). Written by the HiperPulse team from:
//   POS   - Wang et al., IEEE TBME 64(7), 2017
//   CHROM - de Haan & Jeanne, IEEE TBME 60(10), 2013
//   Detrending - Tarvainen et al., IEEE TBME 49(2), 2002
//   Quality-weighted face regions - idea from Kumar et al. (DistancePPG), 2015
//   Rate tracking - idea from Zhu, Chen, Wong & Wu (adaptive multi-trace carving), 2021
import { FS, HR_BAND, SNR_BAND, FINGER_BAND, FILTER_LO, LIVE, LIVE_WINDOW_S, TRACK, THRESHOLDS as TH } from './config.js';

const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const std = (a) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / (a.length || 1));
};
export const median = (a) => {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};

// ---------------------------------------------------------------- resampling

/** Linear interpolation of (t_ms, values[]) onto a uniform FS grid. values: array of arrays. */
export function resample(tMs, channels, fs = FS) {
  const n = tMs.length;
  const t = [], ch = channels.map(() => []);
  let last = -Infinity;
  for (let i = 0; i < n; i++) {
    const ti = tMs[i] / 1000;
    if (ti - last > 1e-6) {
      t.push(ti);
      channels.forEach((c, k) => ch[k].push(c[i]));
      last = ti;
    }
  }
  if (t.length < 2) throw new Error('need at least two distinct timestamps');
  const tu = [];
  for (let x = t[0]; x < t[t.length - 1]; x += 1 / fs) tu.push(x);
  const out = ch.map(() => new Float64Array(tu.length));
  let j = 0;
  for (let i = 0; i < tu.length; i++) {
    while (j < t.length - 2 && t[j + 1] < tu[i]) j++;
    const w = (tu[i] - t[j]) / (t[j + 1] - t[j]);
    for (let k = 0; k < ch.length; k++) out[k][i] = ch[k][j] + w * (ch[k][j + 1] - ch[k][j]);
  }
  return { t: tu, ch: out };
}

// ---------------------------------------------------------------- detrend

/** Smoothness-priors detrending: x - (I + lam^2 D2'D2)^-1 x, via banded LDL^T. */
export function detrend(x, lam = 100) {
  const n = x.length;
  if (n < 5) { const m = mean(x); return Float64Array.from(x, (v) => v - m); }
  const l2 = lam * lam;
  const d0 = new Float64Array(n).fill(1), d1 = new Float64Array(n - 1), d2 = new Float64Array(n - 2);
  const c = [1, -2, 1];
  for (let r = 0; r < n - 2; r++) {
    for (let a = 0; a < 3; a++) {
      d0[r + a] += l2 * c[a] * c[a];
      if (a < 2) d1[r + a] += l2 * c[a] * c[a + 1];
      if (a < 1) d2[r + a] += l2 * c[a] * c[a + 2];
    }
  }
  const D = new Float64Array(n), L1 = new Float64Array(n), L2 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    L2[i] = i >= 2 ? d2[i - 2] / D[i - 2] : 0;
    L1[i] = i >= 1 ? (d1[i - 1] - (i >= 2 ? L2[i] * L1[i - 1] * D[i - 2] : 0)) / D[i - 1] : 0;
    D[i] = d0[i] - (i >= 1 ? L1[i] * L1[i] * D[i - 1] : 0) - (i >= 2 ? L2[i] * L2[i] * D[i - 2] : 0);
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) y[i] = x[i] - (i >= 1 ? L1[i] * y[i - 1] : 0) - (i >= 2 ? L2[i] * y[i - 2] : 0);
  const z = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    z[i] = y[i] / D[i] - (i + 1 < n ? L1[i + 1] * z[i + 1] : 0) - (i + 2 < n ? L2[i + 2] * z[i + 2] : 0);
  }
  return Float64Array.from(x, (v, i) => v - z[i]);
}

// ---------------------------------------------------------------- filters

// Butterworth 2nd-order sections (bilinear transform, RBJ cookbook form).
function biquad(type, fc, fs) {
  const w0 = 2 * Math.PI * fc / fs, cw = Math.cos(w0), alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
  const a0 = 1 + alpha;
  const b = type === 'low'
    ? [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
    : [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2];
  return { b: b.map((v) => v / a0), a: [1, -2 * cw / a0, (1 - alpha) / a0] };
}

function runSection(x, { b, a }) {
  const y = new Float64Array(x.length);
  // Start from steady state for the first sample to reduce the edge transient.
  let x1 = x[0], x2 = x[0];
  const dc = (b[0] + b[1] + b[2]) / (1 + a[1] + a[2]);
  let y1 = x[0] * dc, y2 = x[0] * dc;
  for (let i = 0; i < x.length; i++) {
    const v = b[0] * x[i] + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
    x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}

/** Zero-phase band-pass (HP + LP Butterworth sections, forward-backward, odd-reflection pad). */
export function bandpass(x, fs, lo, hi) {
  const n = x.length;
  const pad = Math.min(n - 1, Math.round(fs));
  const ext = new Float64Array(n + 2 * pad);
  for (let i = 0; i < pad; i++) {
    ext[i] = 2 * x[0] - x[pad - i];
    ext[n + pad + i] = 2 * x[n - 1] - x[n - 2 - i];
  }
  ext.set(x, pad);
  const secs = [biquad('high', lo, fs), biquad('low', hi, fs)];
  let y = ext;
  for (const s of secs) y = runSection(y, s);
  y.reverse();
  for (const s of secs) y = runSection(y, s);
  y.reverse();
  return y.slice(pad, pad + n);
}

// ---------------------------------------------------------------- rPPG methods

export function pos(r, g, b, fs = FS, winS = 1.6) {
  const n = r.length, l = Math.ceil(winS * fs);
  const h = new Float64Array(n);
  const s1 = new Float64Array(l), s2 = new Float64Array(l);
  for (let end = l; end <= n; end++) {
    const st = end - l;
    let mr = 0, mg = 0, mb = 0;
    for (let i = st; i < end; i++) { mr += r[i]; mg += g[i]; mb += b[i]; }
    mr /= l; mg /= l; mb /= l;
    if (mr <= 0 || mg <= 0 || mb <= 0) continue;
    for (let i = 0; i < l; i++) {
      const rn = r[st + i] / mr, gn = g[st + i] / mg, bn = b[st + i] / mb;
      s1[i] = gn - bn;
      s2[i] = -2 * rn + gn + bn;
    }
    const sd2 = std(s2), alpha = sd2 > 1e-12 ? std(s1) / sd2 : 0;
    let pm = 0;
    for (let i = 0; i < l; i++) pm += s1[i] + alpha * s2[i];
    pm /= l;
    for (let i = 0; i < l; i++) h[st + i] += s1[i] + alpha * s2[i] - pm;
  }
  return h;
}

function movingMeanNearest(x, size) {
  // Matches scipy.ndimage.uniform_filter1d(mode='nearest').
  const n = x.length, out = new Float64Array(n);
  const left = Math.floor(size / 2), right = size - left - 1;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = i - left; k <= i + right; k++) s += x[Math.min(n - 1, Math.max(0, k))];
    out[i] = s / size;
  }
  return out;
}

export function chrom(r, g, b, fs = FS, winS = 1.6, band = [FILTER_LO, HR_BAND[1]]) {
  const n = r.length;
  let l = Math.ceil(winS * fs); l += l % 2;
  const half = l / 2;
  const mr = movingMeanNearest(r, l), mg = movingMeanNearest(g, l), mb = movingMeanNearest(b, l);
  const xs = new Float64Array(n), ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const rn = r[i] / (mr[i] || 1e-9), gn = g[i] / (mg[i] || 1e-9), bn = b[i] / (mb[i] || 1e-9);
    xs[i] = 3 * rn - 2 * gn;
    ys[i] = 1.5 * rn + gn - 1.5 * bn;
  }
  const xf = bandpass(xs, fs, band[0], band[1]), yf = bandpass(ys, fs, band[0], band[1]);
  const out = new Float64Array(n);
  const win = Array.from({ length: l }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / l));
  for (let st = 0; st + l <= n; st += half) {
    const xw = xf.subarray(st, st + l), yw = yf.subarray(st, st + l);
    const sy = std(yw), alpha = sy > 1e-12 ? std(xw) / sy : 0;
    let m = 0;
    for (let i = 0; i < l; i++) m += xw[i] - alpha * yw[i];
    m /= l;
    for (let i = 0; i < l; i++) out[st + i] += (xw[i] - alpha * yw[i] - m) * win[i];
  }
  return out;
}

export function green(g) {
  const m = mean(g);
  return Float64Array.from(g, (v) => v - m);
}

// ---------------------------------------------------------------- spectrum

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ar = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const ai = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k + len / 2] = re[i + k] - ar; im[i + k + len / 2] = im[i + k] - ai;
        re[i + k] += ar; im[i + k] += ai;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

/** Welch PSD: Hann segments of segS seconds, 50% overlap, zero-padded to nfft. */
export function welch(x, fs = FS, segS = 8, nfft = 4096) {
  const nper = Math.min(x.length, Math.round(segS * fs));
  const step = Math.max(1, Math.floor(nper / 2));
  while (nfft < nper) nfft *= 2;
  const win = Array.from({ length: nper }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nper));
  const psd = new Float64Array(nfft / 2 + 1);
  let segs = 0;
  for (let st = 0; st + nper <= x.length; st += step) {
    const seg = x.subarray ? x.subarray(st, st + nper) : x.slice(st, st + nper);
    const m = mean(seg);
    const re = new Float64Array(nfft), im = new Float64Array(nfft);
    for (let i = 0; i < nper; i++) re[i] = (seg[i] - m) * win[i];
    fft(re, im);
    for (let k = 0; k < psd.length; k++) psd[k] += re[k] * re[k] + im[k] * im[k];
    segs++;
  }
  const freqs = Float64Array.from(psd, (_, k) => k * fs / nfft);
  return { freqs, psd: psd.map((v) => v / Math.max(1, segs)) };
}

function parabolic(freqs, psd, i) {
  if (i > 0 && i < psd.length - 1) {
    const a = psd[i - 1], b = psd[i], c = psd[i + 1], den = a - 2 * b + c;
    if (Math.abs(den) > 1e-20) {
      const d = 0.5 * (a - c) / den;
      if (d > -1 && d < 1) return freqs[i] + d * (freqs[1] - freqs[0]);
    }
  }
  return freqs[i];
}

export function peakFrequency(spec, band = HR_BAND, prevHz = null) {
  const { freqs, psd } = spec;
  let best = -1, bp = 0;
  for (let k = 0; k < freqs.length; k++) {
    if (freqs[k] >= band[0] && freqs[k] <= band[1] && psd[k] > bp) { bp = psd[k]; best = k; }
  }
  if (best < 0) return null;
  let f0 = parabolic(freqs, psd, best);
  const half = f0 / 2;
  if (half >= band[0]) {
    let hk = -1, hp = 0;
    for (let k = 0; k < freqs.length; k++) {
      if (freqs[k] >= half - 0.05 && freqs[k] <= half + 0.05 && psd[k] > hp) { hp = psd[k]; hk = k; }
    }
    if (hk >= 0 && hp >= 0.5 * bp && (prevHz == null || Math.abs(half - prevHz) < Math.abs(f0 - prevHz))) {
      f0 = parabolic(freqs, psd, hk);
    }
  }
  return f0;
}

export function snrDb(spec, f0, band = SNR_BAND) {
  let ps = 0, pn = 0;
  const { freqs, psd } = spec;
  for (let k = 0; k < freqs.length; k++) {
    const f = freqs[k];
    if (f < band[0] || f > band[1]) continue;
    const sig = (f >= f0 - 0.1 && f <= f0 + 0.1) || (f >= 2 * f0 - 0.2 && f <= 2 * f0 + 0.2);
    if (sig) ps += psd[k]; else pn += psd[k];
  }
  if (ps <= 0 || pn <= 0) return -20;
  return 10 * Math.log10(ps / pn);
}

/** Time-domain peaks: returns { hr, peaks }. */
export function peakCount(x, fs = FS) {
  const n = x.length;
  if (n < fs * 3) return { hr: null, peaks: [] };
  const sd = std(x), prom = 0.3 * sd, dist = Math.max(1, Math.round(0.33 * fs));
  const cand = [];
  for (let i = 1; i < n - 1; i++) if (x[i] > x[i - 1] && x[i] >= x[i + 1]) cand.push(i);
  // Prominence: height above the higher of the two surrounding minima within one beat.
  const peaks = [];
  for (const i of cand) {
    let lmin = x[i], rmin = x[i];
    for (let k = i; k >= Math.max(0, i - Math.round(1.5 * fs)); k--) { if (x[k] > x[i]) break; lmin = Math.min(lmin, x[k]); }
    for (let k = i; k <= Math.min(n - 1, i + Math.round(1.5 * fs)); k++) { if (x[k] > x[i]) break; rmin = Math.min(rmin, x[k]); }
    if (x[i] - Math.max(lmin, rmin) < prom) continue;
    if (peaks.length && i - peaks[peaks.length - 1] < dist) {
      if (x[i] > x[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
      continue;
    }
    peaks.push(i);
  }
  const ibi = [];
  for (let k = 1; k < peaks.length; k++) {
    const v = (peaks[k] - peaks[k - 1]) / fs;
    if (v > 60 / 200 && v < 60 / 40) ibi.push(v);
  }
  return { hr: ibi.length >= 2 ? 60 / median(ibi) : null, peaks };
}

export function templateCorrelation(x, peaks) {
  if (peaks.length < 4) return null;
  const gaps = []; for (let k = 1; k < peaks.length; k++) gaps.push(peaks[k] - peaks[k - 1]);
  const half = Math.floor(0.5 * median(gaps));
  if (half < 3) return null;
  const beats = peaks.filter((p) => p - half >= 0 && p + half <= x.length)
    .map((p) => Array.from(x.slice(p - half, p + half)));
  if (beats.length < 3) return null;
  const tmpl = beats[0].map((_, i) => mean(beats.map((bt) => bt[i])));
  const corr = (a, b) => {
    const ma = mean(a), mb = mean(b);
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < a.length; i++) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
    return da > 0 && db > 0 ? num / Math.sqrt(da * db) : null;
  };
  const cs = beats.map((bt) => corr(bt, tmpl)).filter((v) => v != null);
  return cs.length ? mean(cs) : null;
}

// ---------------------------------------------------------------- fusion and tracking

/** Detrend and band-pass one raw pulse signal (corner slightly below the search band). */
export const pulseFilter = (x, band = SNR_BAND) => bandpass(detrend(x), FS, FILTER_LO, band[1]);

/**
 * Combine one window of several regions' pulse signals -> { x, w }.
 * Every region is scaled to the same spread first, so one with motion, glare or shadow cannot
 * drown the others; `quality` then favours the regions that carry the pulse.
 */
export function fuse(segments, quality = null) {
  let w = segments.map((x) => { const sd = std(x); return sd > 1e-12 ? 1 / sd : 0; });
  if (quality && w.some((v, i) => v * quality[i] > 0)) w = w.map((v, i) => v * quality[i]);
  const total = w.reduce((a, b) => a + b, 0), x = new Float64Array(segments[0].length);
  if (total <= 0) return { x, w: w.fill(0) };
  w = w.map((v) => v / total);
  segments.forEach((seg, i) => { const m = mean(seg); for (let k = 0; k < x.length; k++) x[k] += w[i] * (seg[k] - m); });
  return { x, w };
}

function hannSpectrum(x, nfft = 4096) {
  const n = x.length, m = mean(x), sd = std(x) || 1;
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  for (let i = 0; i < n; i++) re[i] = (x[i] - m) / sd * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));
  fft(re, im);
  return { re, im };
}

/** Pulse strength (in phase with the fused signal, at the tracked rate) over noise power, best region = 1. */
export function regionQuality(segments, fused, f0) {
  const nfft = 4096, ref = hannSpectrum(fused, nfft);
  const near = [], away = [];
  for (let k = 0; k <= nfft / 2; k++) {
    const f = k * FS / nfft;
    if (Math.abs(f - f0) <= 0.1) near.push(k);
    else if (f >= SNR_BAND[0] && f <= SNR_BAND[1] && Math.abs(f - f0) > 0.15 && Math.abs(f - 2 * f0) > 0.2) away.push(k);
  }
  const norm = Math.sqrt(near.reduce((a, k) => a + ref.re[k] ** 2 + ref.im[k] ** 2, 0)) || 1;
  const q = segments.map((seg) => {
    if (std(seg) <= 1e-12) return 0;
    const { re, im } = hannSpectrum(seg, nfft);
    const strength = near.reduce((a, k) => a + ref.re[k] * re[k] + ref.im[k] * im[k], 0) / norm;
    const noise = away.reduce((a, k) => a + re[k] ** 2 + im[k] ** 2, 0) / (away.length || 1);
    return noise > 0 ? Math.max(0, strength) / noise : 0;
  });
  const best = Math.max(...q);
  return best > 0 ? q.map((v) => v / best) : q.map(() => 1);
}

/**
 * Follows one steady rate from second to second. It keeps a running score for every possible
 * rate: spectral evidence adds to it, a small drift is cheap and a sudden jump is expensive,
 * so one noisy window can no longer pull the number to a wrong peak.
 */
export class RateTracker {
  constructor() { this.score = null; }
  reset() { this.score = null; }
  /** Most likely rate given the past plus this spectrum. Nothing is stored until keep(). */
  estimate(spec, band = HR_BAND, dtS = 1, harmonic = 0) {
    const { freqs, psd } = spec, idx = [];
    let total = 0;
    for (let k = 0; k < freqs.length; k++) {
      if (freqs[k] >= band[0] && freqs[k] <= band[1]) idx.push(k);
      if (freqs[k] >= SNR_BAND[0] && freqs[k] <= SNR_BAND[1]) total += psd[k];
    }
    if (!(total > 0)) return { hz: null, score: this.score };
    const e = idx.map((k) => TRACK.gain * (psd[k] + (harmonic ? harmonic * (psd[Math.min(2 * k, psd.length - 1)] || 0) : 0)) / total);
    let score = e;
    if (this.score && this.score.length === e.length) {
      const c = 0.5 * ((freqs[1] - freqs[0]) * 60 / TRACK.bpm_per_s) ** 2 / Math.max(0.2, dtS), prev = this.score;
      score = e.map((v, j) => {
        let best = -Infinity;
        for (let i = 0; i < prev.length; i++) { const s = prev[i] - c * (i - j) * (i - j); if (s > best) best = s; }
        return best + v;
      });
    }
    let b = 0;
    for (let j = 1; j < score.length; j++) if (score[j] > score[b]) b = j;
    return { hz: nearestPeak(spec, freqs[idx[b]], band), score };
  }
  keep(est) { if (est.score) { const m = Math.max(...est.score); this.score = est.score.map((v) => v - m); } }
}

/** Exact position of the spectral peak next to a tracked frequency. */
function nearestPeak({ freqs, psd }, hz, band, reach = 0.1) {
  let best = -1, lo = -1, hi = -1;
  for (let k = 0; k < freqs.length; k++) {
    if (Math.abs(freqs[k] - hz) > reach || freqs[k] < band[0] || freqs[k] > band[1]) continue;
    if (lo < 0) lo = k;
    hi = k;
    if (best < 0 || psd[k] > psd[best]) best = k;
  }
  return best < 0 || best === lo || best === hi ? hz : parabolic(freqs, psd, best);
}

// ---------------------------------------------------------------- quality

export function grade(snr, o = {}) {
  const poor = [], fair = [];
  if (o.fingerOk === false) poor.push('Cover the rear camera and flash completely with your fingertip');
  if (o.facePresent != null) {
    if (o.facePresent < TH.face_present_fair) poor.push('Face not found often enough - face the camera');
    else if (o.facePresent < TH.face_present_good) fair.push('Face tracking dropped briefly');
  }
  if (o.motion != null) {
    if (o.motion > TH.motion_fair) poor.push('Too much movement - hold still');
    else if (o.motion > TH.motion_good) fair.push('Slight movement detected');
  }
  if (o.luma != null) {
    if (o.luma < TH.luma_min) poor.push('Too dark - add a front light');
    else if (o.luma > TH.luma_max) poor.push('Too bright - avoid direct glare');
  }
  if (o.clip != null && o.clip > TH.clip_fair) {
    (o.clip > TH.clip_poor ? poor : fair).push('Parts of the skin are over-exposed - reduce glare');
  }
  if (snr < (o.snrMin ?? TH.snr_fair_db)) poor.push('Pulse signal is weak (low SNR)');
  else if (snr < TH.snr_good_db) fair.push('Pulse signal is moderate');
  if (o.agree != null) {
    if (o.agree > TH.agree_fair_bpm) poor.push('POS and CHROM methods disagree');
    else if (o.agree > TH.agree_good_bpm) fair.push('POS and CHROM methods differ slightly');
  }
  if (o.regionsAgree === false) poor.push('Parts of the face disagree - even out the light and hold still');
  if (o.peakDiff != null && o.peakDiff > TH.peak_vs_fft_bpm) fair.push('Beat-count and spectrum estimates differ');
  if (o.template != null) {
    if (o.template < TH.template_fair) poor.push('Beat shape is inconsistent');
    else if (o.template < TH.template_good) fair.push('Beat shape is somewhat irregular');
  }
  if (poor.length) return { level: 'poor', reasons: [...poor, ...fair] };
  if (fair.length) return { level: 'fair', reasons: fair };
  return { level: 'good', reasons: [] };
}

// ---------------------------------------------------------------- window analysis

function windowMean(arr) { return arr && arr.length ? mean(arr) : null; }

/**
 * Analyse the newest LIVE_WINDOW_S seconds of face samples. `win` may start a little earlier;
 * the extra seconds only let the filters settle. Without `win.regions` the overall trace is used.
 *
 * The live number cannot wait for the whole-recording checks the server runs afterwards, so it
 * has a stricter rule of its own: enough signal, and at least two face regions in agreement.
 */
export function analyzeFaceWindow(win, tracker = new RateTracker(), dtS = 1) {
  const names = Object.keys(win.regions || {});
  const colours = names.length ? names.map((k) => win.regions[k]) : [win];
  const { t, ch } = resample(win.t, [win.g, ...colours.flatMap((c) => [c.r, c.g, c.b])]);
  const L = Math.min(t.length, Math.round(LIVE_WINDOW_S * FS)), from = t.length - L;
  const each = (method) => colours.map((_, i) => pulseFilter(method(ch[3 * i + 1], ch[3 * i + 2], ch[3 * i + 3])).slice(from));
  const spectrum = (x) => welch(x, FS, LIVE_WINDOW_S);
  const segs = each(pos);

  // First pass with equal weights finds the rate; the second favours the regions that carry it.
  const even = fuse(segs).x;
  const first = tracker.estimate(spectrum(even), HR_BAND, dtS);
  const recent = (a) => (a ? a.filter((_, i) => win.t[i] / 1000 >= t[from]) : null);
  const signalOf = (x) => bandpass(x, FS, FILTER_LO, HR_BAND[1]);
  if (first.hz == null) return { hr: null, level: 'poor', reasons: ['No pulse peak found'], snr: -20, signal: signalOf(even), spec: spectrum(even) };
  const quality = segs.length > 1 ? regionQuality(segs, even, first.hz) : null;
  const x = quality ? fuse(segs, quality).x : even;
  const spec = spectrum(x);
  const f0 = tracker.estimate(spec, HR_BAND, dtS).hz;
  tracker.keep(first);

  const snr = snrDb(spec, f0), hr = f0 * 60;
  const fc = peakFrequency(spectrum(fuse(each(chrom)).x), HR_BAND, f0);
  const fg = peakFrequency(spectrum(pulseFilter(green(ch[0])).slice(from)), HR_BAND, f0);
  const agreeing = segs.filter((s) => {
    const f = peakFrequency(spectrum(s), HR_BAND, f0);
    return f != null && Math.abs(f - f0) * 60 <= LIVE.region_tol_bpm;
  }).length;
  const narrow = signalOf(x);
  const pk = peakCount(narrow);
  const motion = recent(win.motion);
  const q = grade(snr, {
    snrMin: LIVE.snr_min_db, regionsAgree: segs.length > 1 ? agreeing >= LIVE.regions_min : null,
    facePresent: windowMean(recent(win.face)), motion: motion && motion.length ? median(motion) : null,
    luma: windowMean(recent(win.luma)), clip: windowMean(recent(win.clip)),
    agree: fc ? Math.abs(hr - fc * 60) : null, peakDiff: pk.hr ? Math.abs(hr - pk.hr) : null,
  });
  return { hr, hrChrom: fc ? fc * 60 : null, hrGreen: fg ? fg * 60 : null, hrPeaks: pk.hr,
    snr, regionsAgreeing: agreeing, ...q, signal: narrow, spec };
}

/** Analyse the newest window of fingertip samples (inverted red channel). */
export function analyzeFingerWindow(win, tracker = new RateTracker(), dtS = 1) {
  const { t, ch } = resample(win.t, [win.r, win.g, win.b]);
  const L = Math.min(t.length, Math.round(LIVE_WINDOW_S * FS)), from = t.length - L;
  const x = pulseFilter(Float64Array.from(ch[0], (v) => -v), FINGER_BAND).slice(from);
  const spec = welch(x, FS, LIVE_WINDOW_S);
  const [rm, gm, bm] = ch.map((c) => mean(c.slice(from)));
  const fingerOk = rm >= TH.finger_red_min && rm > 1.5 * Math.max(gm, bm);
  // A fingertip pulse has a strong second harmonic, so a rate also gets credit for it.
  const est = tracker.estimate(spec, FINGER_BAND, dtS, 0.5);
  if (est.hz == null) return { hr: null, level: 'poor', reasons: ['No pulse peak found'], snr: -20, signal: x, spec, fingerOk };
  tracker.keep(est);
  const f0 = est.hz, snr = snrDb(spec, f0, [FINGER_BAND[0], 4.0]);
  const pk = peakCount(x);
  const tmpl = templateCorrelation(x, pk.peaks);
  const hr = f0 * 60;
  const sat = win.sat ? win.sat.filter((_, i) => win.t[i] / 1000 >= t[from]) : null;
  const q = grade(snr, { fingerOk, template: tmpl, peakDiff: pk.hr ? Math.abs(hr - pk.hr) : null, clip: windowMean(sat) });
  return { hr, hrPeaks: pk.hr, snr, template: tmpl, fingerOk, ...q, signal: x, spec };
}

/** Median-of-5 smoothing with a slew limit; only Good/Fair windows enter. */
export class HrSmoother {
  constructor(maxSlew = 12) { this.buf = []; this.last = null; this.maxSlew = maxSlew; }
  push(hr) {
    this.buf.push(hr);
    if (this.buf.length > 5) this.buf.shift();
    let v = median(this.buf);
    if (this.last != null) v = Math.max(this.last - this.maxSlew, Math.min(this.last + this.maxSlew, v));
    this.last = v;
    return v;
  }
  reset() { this.buf = []; this.last = null; }
}
