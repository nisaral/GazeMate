// GazeMate biped gait engine + reflexes: a line-by-line port of sim/biped/gait.py.
// Plain C++ (no Arduino types) so it is unit-tested on a PC against the Python reference
// (firmware/gazemate_walker/test/gait_parity.py). Joint order: hip_L, hip_R, ankle_L, ankle_R (radians).
#pragma once
#include <math.h>
static const float GM_PI = 3.14159265358979f;

struct GaitParams {
  float period = 0.8f, hip_amp = 0.52f, ankle_amp = 0.25f;     // tuned in sim (sim/biped/gait_params.json)
  float ankle_phase = -1.5707963f;
  float hip_sign[2] = {1, 1}, ankle_sign[2] = {1, 1};
  float hip_off[2] = {0, 0}, ankle_off[2] = {0, 0};             // per-servo trim from calibration
  float ramp = 0.6f, fall_rad = 0.6108652f;                     // 35 deg
  float tof_jump = 0.020f, edge_clear_s = 1.0f, freeze = 0.15f;
  float edge_tilt = 0.18f;                                      // tilted: latch on one reading (balance save)
  int edge_confirm = 4;                                         // consecutive drop ticks to latch (debounce)
  // Biped+ (v3.2): knee servos on PCA9685 channels 4-5. Values from sim/biped/gait_plus.json (tune_plus.py).
  bool knees = false;
  float knee_crouch = 0.094f, knee_lift = 0.066f, knee_side = -1.0f, knee_lean = 0.614f;
};

class GaitEngine {
 public:
  GaitParams p;
  static constexpr float STOP_V = 0.05f;   // commands this small count as "stopped": a network never outputs exactly 0, and the edge latch would never clear
  float tof_desk = 0.0933f;
  float phase = 0, act = 0, v = 0, w = 0, upright_t = 0, clear_t = 0, pitch_f = 0;
  bool limp = false, edge = false;
  int edge_events = 0, drop_n = 0;

  void reset() { phase = act = v = w = upright_t = clear_t = pitch_f = 0; limp = edge = false; edge_events = drop_n = 0; }

  // Median of n desk readings taken standing still at power-up.
  void calibrate(float* s, int n) {
    for (int i = 1; i < n; i++) { float x = s[i]; int j = i - 1; while (j >= 0 && s[j] > x) { s[j + 1] = s[j]; j--; } s[j + 1] = x; }
    tof_desk = s[n / 2];
  }

  // One 50 Hz tick. Returns false when limp (servos should be released); q[4] = joint targets otherwise
  // (q[6] with knees: hip_L, hip_R, ankle_L, ankle_R, knee_L, knee_R).
  // tof < 0 means "edge reflex disabled".
  bool step(float dt, float vc, float wc, float roll, float pitch, float tof, float q[4]) {
    vc = fmaxf(-1.f, fminf(1.f, vc)); wc = fmaxf(-1.f, fminf(1.f, wc));
    float tilt = fmaxf(fabsf(roll), fabsf(pitch));
    if (tilt > p.fall_rad) { limp = true; upright_t = 0; }
    else if (limp) { upright_t += dt; if (tilt < 0.15f && upright_t > 1.0f - 1e-4f) { limp = false; act = 0; } }
    if (limp) return false;
    bool drop = tof >= 0 && tof > tof_desk + p.tof_jump;
    drop_n = drop ? drop_n + 1 : 0;
    int need = tilt > p.edge_tilt ? 1 : p.edge_confirm;
    if (drop_n >= need && !edge) { edge_events++; edge = true; clear_t = 0; }
    else if (edge) {
      clear_t = (!drop && vc <= STOP_V && (fabsf(wc) > STOP_V || vc < 0)) ? clear_t + dt : 0;
      if (clear_t > p.edge_clear_s - 1e-4f) edge = false;   // tolerance: float32 vs float64 timer sums
    }
    if (edge && vc > 0) { vc = 0; v = fminf(v, 0.f); }
    float target = fminf(1.f, fabsf(vc) + fabsf(wc));
    float k = fminf(1.f, dt / ((edge && target < 0.01f) ? p.freeze : p.ramp));
    act += (target - act) * k;
    if (target > 0.01f) {
      float n = fmaxf(1.f, fabsf(vc) + fabsf(wc));
      v += (vc / n - v) * k; w += (wc / n - w) * k;
    }
    if (act > 0.005f) phase = fmodf(phase + 2.f * GM_PI * dt / p.period, 2.f * GM_PI);
    float sh = sinf(phase), sa = sinf(phase + p.ankle_phase);
    q[0] = p.hip_sign[0] * p.hip_amp * (v + w) * act * sh + p.hip_off[0];
    q[1] = p.hip_sign[1] * p.hip_amp * (v - w) * act * sh + p.hip_off[1];
    q[2] = p.ankle_sign[0] * p.ankle_amp * act * sa + p.ankle_off[0];
    q[3] = p.ankle_sign[1] * p.ankle_amp * act * sa + p.ankle_off[1];
    if (p.knees) {
      pitch_f += (pitch - pitch_f) * fminf(1.f, dt / 0.3f);              // lean to the slope, not the wobble
      float base = p.knee_crouch + fmaxf(-0.35f, fminf(0.35f, p.knee_lean * pitch_f));
      q[4] = base + p.knee_lift * act * fmaxf(0.f, -p.knee_side * sa);
      q[5] = base + p.knee_lift * act * fmaxf(0.f, p.knee_side * sa);
    }
    return true;
  }
};
