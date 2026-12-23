// Shared constants. Keep THRESHOLDS in sync with backend/app/dsp.py.
export const FS = 30;
export const HR_BAND = [0.7, 3.0];
export const SNR_BAND = [0.7, 4.0];
export const FINGER_BAND = [0.7, 3.5];
export const FILTER_LO = 0.6; // high-pass corner, below the search band so slow pulses keep their strength
export const LIVE_WINDOW_S = 10;
export const LIVE_LEAD_S = 4; // extra seconds before the window so the filters have settled
export const FIRST_ESTIMATE_S = 8;
export const TRACK = { gain: 100, bpm_per_s: 1 }; // see track_rate in backend/app/dsp.py

// Rule for showing a number while recording (stricter than the per-window grade the server uses,
// because the whole-recording checks can only run at the end).
export const LIVE = { snr_min_db: 0, region_tol_bpm: 6, regions_min: 2 };

export const THRESHOLDS = {
  snr_good_db: 3.0,
  snr_fair_db: -1.0,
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
