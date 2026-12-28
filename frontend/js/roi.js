// Face regions of interest from MediaPipe Face Landmarker (468/478-point mesh) and
// per-frame skin colour averaging. Eyes, brows, lips and nostrils are excluded.

// Polygons are rings of landmark indices. Cheeks are named from the person's own point of
// view (MediaPipe's 117/118/... ring sits on the subject's right cheek), which matches what
// they see in the mirrored preview. The keys are also the trace's `regions` keys. A pair stands
// for the point halfway between two landmarks. The regions are as large as possible: the more
// skin pixels are averaged, the less camera noise is left.
export const ROIS = {
  forehead: [10, 338, 297, 332, 333, [299, 296], [337, 336], 9, [108, 107], [69, 66], 104, 103, 67, 109],
  left_cheek: [345, 346, 347, 348, 330, 266, 426, 427, 376, 352],
  right_cheek: [116, 117, 118, 119, 101, 36, 206, 207, 147, 123],
};
const NOSE_TIP = 1;
const EYE_L = 33;
const EYE_R = 263;
const SHRINK = 0.9; // pull each polygon towards its centroid to stay off hair/brows/edges

export function polygonPx(landmarks, idx, w, h) {
  const pts = idx.map((i) => {
    const [a, b] = Array.isArray(i) ? i.map((k) => landmarks[k]) : [landmarks[i], landmarks[i]];
    return [(a.x + b.x) / 2 * w, (a.y + b.y) / 2 * h];
  });
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  return pts.map(([x, y]) => [cx + (x - cx) * SHRINK, cy + (y - cy) * SHRINK]);
}

// Which pixels of a region count. A fixed "skin colour" box is not safe here: when a skin
// tone or a lamp puts the skin near the edge of the box, pixels drop in and out with every
// heartbeat and cancel (or even invert) the pulse. Each pixel is therefore compared with the
// typical (median) colour of its own region in the same frame. That keeps hair, glasses and
// glints out, works the same for every skin tone, and moves together with the pulse.
const LUMA_LO = 0.7, LUMA_HI = 1.4; // relative to the region's median brightness
const CHROMA_TOL = 14; // Cr / Cb distance from the region's median, 8-bit levels
const px = { n: 0, r: new Uint8Array(4096), g: new Uint8Array(4096), b: new Uint8Array(4096), y: new Uint8Array(4096), cr: new Uint8Array(4096), cb: new Uint8Array(4096) };
const hist = new Uint32Array(256);

function reserve(n) {
  if (n <= px.r.length) return;
  const size = Math.max(n, px.r.length * 2);
  for (const k of ['r', 'g', 'b', 'y', 'cr', 'cb']) { const a = new Uint8Array(size); a.set(px[k]); px[k] = a; }
}

function medianLevel(values, n) {
  hist.fill(0);
  for (let i = 0; i < n; i++) hist[values[i]]++;
  let left = n >> 1, v = 0;
  while (v < 255 && left >= hist[v]) left -= hist[v++];
  return v;
}

/** Scanline-fill a polygon and accumulate the colour statistics of its typical pixels. */
function accumulate(img, poly, acc) {
  const { data, width, height } = img;
  let minY = Infinity, maxY = -Infinity;
  for (const [, y] of poly) { minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  minY = Math.max(0, Math.ceil(minY)); maxY = Math.min(height - 1, Math.floor(maxY));
  px.n = 0;
  for (let y = minY; y <= maxY; y++) {
    const xs = [];
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y)) xs.push(xi + ((y - yi) * (xj - xi)) / (yj - yi));
    }
    xs.sort((a, b) => a - b);
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const x0 = Math.max(0, Math.ceil(xs[k])), x1 = Math.min(width - 1, Math.floor(xs[k + 1]));
      if (x1 >= x0) reserve(px.n + x1 - x0 + 1);
      for (let x = x0; x <= x1; x++) {
        const o = (y * width + x) * 4;
        const r = data[o], g = data[o + 1], b = data[o + 2];
        const luma = 0.299 * r + 0.587 * g + 0.114 * b;
        acc.total++;
        acc.lumaSum += luma;
        if (r >= 250 || g >= 250 || b >= 250) { acc.clipped++; continue; }
        if (r <= 5 && g <= 5 && b <= 5) continue;
        const i = px.n++;
        px.r[i] = r; px.g[i] = g; px.b[i] = b; px.y[i] = luma + 0.5;
        px.cr[i] = (r - luma) * 0.713 + 128.5; px.cb[i] = (b - luma) * 0.564 + 128.5;
      }
    }
  }
  const n = px.n;
  acc.usable += n;
  if (!n) return;
  const y0 = medianLevel(px.y, n), cr0 = medianLevel(px.cr, n), cb0 = medianLevel(px.cb, n);
  const lo = LUMA_LO * y0, hi = LUMA_HI * y0;
  for (let i = 0; i < n; i++) {
    if (px.y[i] < lo || px.y[i] > hi || Math.abs(px.cr[i] - cr0) > CHROMA_TOL || Math.abs(px.cb[i] - cb0) > CHROMA_TOL) continue;
    acc.sum[0] += px.r[i]; acc.sum[1] += px.g[i]; acc.sum[2] += px.b[i]; acc.n++;
  }
}

const newAcc = () => ({ total: 0, clipped: 0, lumaSum: 0, usable: 0, sum: [0, 0, 0], n: 0 });
const meanColour = (acc) => (acc.n < 10 ? null : acc.sum.map((v) => v / acc.n));

/**
 * Average the forehead + cheek skin colour for one frame, overall and per region.
 * Returns { rgb:[r,g,b], regions:{forehead,left_cheek,right_cheek}, luma, clip, used, polys }
 * or null when there are no usable pixels.
 */
export function sampleFace(img, landmarks) {
  const names = Object.keys(ROIS);
  const polys = names.map((k) => polygonPx(landmarks, ROIS[k], img.width, img.height));
  const acc = newAcc();
  const regions = {};
  polys.forEach((p, i) => {
    const r = newAcc();
    accumulate(img, p, r);
    for (const k of ['total', 'clipped', 'lumaSum', 'usable', 'n']) acc[k] += r[k];
    for (let c = 0; c < 3; c++) acc.sum[c] += r.sum[c];
    regions[names[i]] = meanColour(r);
  });
  if (acc.n < 30) return null;
  return {
    rgb: meanColour(acc),
    regions,
    luma: acc.lumaSum / acc.total,
    clip: acc.clipped / acc.total,
    used: acc.n / Math.max(1, acc.usable), // share of non-clipped pixels that were typical skin
    polys,
  };
}

let headBox = null; // the part of the picture sampleBackground leaves out

/**
 * Mean colour of the picture beside and above the head, or null when the face fills the frame.
 * The wall has no heartbeat, so a rhythm that shows up there too comes from the light.
 */
export function sampleBackground(img, landmarks) {
  const { data, width, height } = img;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of landmarks) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
  const now = { x: (x0 + x1) / 2 * width, y: (y0 + y1) / 2 * height, w: (x1 - x0) * width, h: (y1 - y0) * height };
  // The box only follows clear movements. If its edge moved with every tiny one, the mean colour
  // of the wall would change in step with the head.
  const b = headBox, far = b && Math.max(Math.abs(now.x - b.x) / b.w, Math.abs(now.y - b.y) / b.h, Math.abs(now.w / b.w - 1));
  if (!b || far > 0.15) headBox = now;
  const { x, y, w, h } = headBox;
  const left = x - 0.85 * w, right = x + 0.85 * w, above = y - 1.0 * h, below = Math.min(height, y + 0.25 * h); // shoulders move with every breath
  let r = 0, g = 0, bl = 0, n = 0;
  for (let j = 0; j < below; j += 2) {
    for (let i = 0; i < width; i += 2) {
      if (i > left && i < right && j > above) continue;
      const o = (j * width + i) * 4, R = data[o], G = data[o + 1], B = data[o + 2];
      if (R >= 250 || G >= 250 || B >= 250 || (R <= 5 && G <= 5 && B <= 5)) continue;
      r += R; g += G; bl += B; n++;
    }
  }
  return n < 150 ? null : [r / n, g / n, bl / n];
}

export const lumaOf = (rgb) => (rgb ? 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] : null);

/** Head position in pixels and inter-ocular distance, for motion tracking. */
export function headPose(landmarks, w, h) {
  const n = landmarks[NOSE_TIP], l = landmarks[EYE_L], r = landmarks[EYE_R];
  return { x: n.x * w, y: n.y * h, iod: Math.hypot((l.x - r.x) * w, (l.y - r.y) * h) };
}

/** Fingertip mode: centre 50% of the frame, mean RGB and red saturation fraction. */
export function sampleFinger(img) {
  const { data, width, height } = img;
  const x0 = Math.floor(width * 0.25), x1 = Math.floor(width * 0.75);
  const y0 = Math.floor(height * 0.25), y1 = Math.floor(height * 0.75);
  let r = 0, g = 0, b = 0, n = 0, sat = 0;
  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      const o = (y * width + x) * 4;
      r += data[o]; g += data[o + 1]; b += data[o + 2]; n++;
      if (data[o] >= 255) sat++;
    }
  }
  return { rgb: [r / n, g / n, b / n], sat: sat / n, luma: (0.299 * r + 0.587 * g + 0.114 * b) / n };
}
