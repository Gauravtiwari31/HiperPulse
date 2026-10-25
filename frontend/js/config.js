// Shared constants. Keep THRESHOLDS in sync with backend/app/dsp.py.
export const FS = 30;
export const HR_BAND = [0.7, 3.0];
export const SNR_BAND = [0.7, 4.0];
export const FINGER_BAND = [0.7, 3.5];
export const LIVE_WINDOW_S = 10;
export const FIRST_ESTIMATE_S = 8;

export const THRESHOLDS = {
  snr_good_db: 3.0,
  snr_fair_db: 0.0,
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
