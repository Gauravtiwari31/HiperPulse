// Shared constants. Keep THRESHOLDS in sync with backend/app/dsp.py.
export const FS = 30;
export const HR_BAND = [0.7, 3.0];
export const SNR_BAND = [0.7, 4.0];
export const FINGER_BAND = [0.7, 3.5];
export const FILTER_LO = 0.6; // high-pass corner, below the search band so slow pulses keep their strength
export const LIVE_WINDOW_S = 10;
export const LIVE_LEAD_S = 4; // extra seconds before the window so the filters have settled
export const FIRST_ESTIMATE_S = 8;
// See track_rate and rate_certainty in backend/app/dsp.py.
export const TRACK = { gain: 100, bpm_per_s: 1, certain_gain: 10, certain_edge: 4.5, certain_bpm: 5, certain_drift: 0.6, certain_keep: 0.8, certain_jitter: 0.7 };

// Colour change of the skin with every heartbeat, green = 1. See PBV_DIR in backend/app/dsp.py.
export const PBV_DIR = [0.33 / 0.77, 1, 0.53 / 0.77];

// Automatic length: ask the server at these times whether the rate is already clear, stop as soon as it is.
export const AUTO = { looks_s: [30, 40, 50, 60, 75], max_s: 90 };

// Rule for the number on screen while recording. It appears at the first certainty and stays until
// it falls below the second one, so it does not flicker. The server decides about the final result.
// Until patience_s an unclear rate is normal and not called a poor signal.
export const LIVE = { certain_min: 0.9, certain_keep: 0.6, region_tol_bpm: 6, regions_min: 2, patience_s: 20 };

// A best guess from a weak signal that was less clear than this gets an extra warning.
export const WEAK_UNSURE = 0.65;

// A slower camera or a busy computer gives too few pictures for a pulse. See fps_hide in backend/app/evidence.py.
export const FPS_MIN = 9;

// Outer eye corners closer together than this (at 320 px picture width) mean a weaker signal because
// the face is small. With a usual laptop camera that is at about 70 to 80 cm.
export const EYE_DISTANCE_MIN_PX = 30;

export const THRESHOLDS = {
  snr_good_db: 3.0,
  snr_fair_db: -1.0,
  certain_min: 0.5,
  face_present_good: 0.95,
  face_present_fair: 0.80,
  motion_good: 0.03,
  motion_fair: 0.08,
  luma_min: 60,
  luma_max: 210,
  clip_fair: 0.05,
  clip_poor: 0.35,
  agree_good_bpm: 3.0,
  agree_fair_bpm: 8.0,
  peak_vs_fft_bpm: 8.0,
  finger_red_min: 120,
  finger_sat_max: 0.05,
  template_good: 0.8,
  template_fair: 0.6,
};

// Lamps flicker at twice the mains frequency, and a slow camera can mistake that for a pulse. The time
// zone tells which mains frequency to expect. null where both exist or where it is not certain.
export function mainsHz(zone = Intl.DateTimeFormat().resolvedOptions().timeZone || '') {
  if (/^(Europe|Australia|Antarctica|Arctic)\//.test(zone)) return 50;
  if (/^Asia\//.test(zone)) return /(Seoul|Pyongyang|Manila|Taipei)$/.test(zone) ? 60 : /(Tokyo|Riyadh)$/.test(zone) ? null : 50;
  if (/^(US|Canada)\/|^America\/(New_York|Detroit|Chicago|Denver|Phoenix|Los_Angeles|Anchorage|Toronto|Vancouver|Edmonton|Winnipeg|Halifax|St_Johns|Mexico_City|Tijuana|Monterrey|Bogota|Lima|Caracas|Sao_Paulo)$|^Pacific\/Honolulu$/.test(zone)) return 60;
  return null;
}
