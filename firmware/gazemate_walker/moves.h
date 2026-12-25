// Scripted moves and turn-by-angle: a line-by-line port of sim/biped/moves.py (checked by tests/test_moves.py).
// Plain C++ (no Arduino types). Joint order: hip_L, hip_R, ankle_L, ankle_R (radians); Biped+ knees hold the crouch.
#pragma once
#include <math.h>
#include <string.h>
#include "gait.h"

struct MoveKey { float dur; float k[4]; };
// Generated from MOVES in sim/biped/moves.py: keep the two in step.
static const MoveKey MOVE_KEYS[] = {
  {0.4f, {0.0f, 0.0f, 0.22f, 0.22f}},
  {0.6f, {0.0f, 0.0f, -0.22f, -0.22f}},
  {0.6f, {0.0f, 0.0f, 0.22f, 0.22f}},
  {0.6f, {0.0f, 0.0f, -0.22f, -0.22f}},
  {0.4f, {0.0f, 0.0f, 0.0f, 0.0f}},
  {0.3f, {0.3f, -0.3f, 0.0f, 0.0f}},
  {0.4f, {-0.3f, 0.3f, 0.0f, 0.0f}},
  {0.4f, {0.3f, -0.3f, 0.0f, 0.0f}},
  {0.4f, {-0.3f, 0.3f, 0.0f, 0.0f}},
  {0.3f, {0.0f, 0.0f, 0.0f, 0.0f}},
  {0.5f, {0.0f, 0.0f, 0.22f, 0.22f}},
  {0.25f, {0.3f, 0.3f, 0.22f, 0.22f}},
  {0.25f, {-0.3f, -0.3f, 0.22f, 0.22f}},
  {0.25f, {0.3f, 0.3f, 0.22f, 0.22f}},
  {0.25f, {-0.3f, -0.3f, 0.22f, 0.22f}},
  {0.3f, {0.0f, 0.0f, 0.22f, 0.22f}},
  {0.5f, {0.0f, 0.0f, 0.0f, 0.0f}},
  {0.4f, {0.3f, -0.3f, 0.22f, 0.22f}},
  {0.4f, {-0.3f, 0.3f, -0.22f, -0.22f}},
  {0.4f, {0.3f, -0.3f, 0.22f, 0.22f}},
  {0.4f, {-0.3f, 0.3f, -0.22f, -0.22f}},
  {0.4f, {0.3f, -0.3f, 0.22f, 0.22f}},
  {0.4f, {-0.3f, 0.3f, -0.22f, -0.22f}},
  {0.4f, {0.0f, 0.0f, 0.0f, 0.0f}}};
static const char* MOVE_NAMES[] = {"sway", "twist", "wave", "dance"};
static const int MOVE_FIRST[] = {0, 5, 10, 17, 24};
static const int N_MOVES = 4;

class MovePlayer {
 public:
  bool on = false, aborted = false;
  int nj = 4;
  int find(const char* name) const { for (int m = 0; m < N_MOVES; m++) if (!strcmp(name, MOVE_NAMES[m])) return m; return -1; }
  void servo(const GaitParams& p, const float* k, float* q) const {
    q[0] = p.hip_sign[0] * k[0] + p.hip_off[0]; q[1] = p.hip_sign[1] * k[1] + p.hip_off[1];
    q[2] = p.ankle_sign[0] * k[2] + p.ankle_off[0]; q[3] = p.ankle_sign[1] * k[3] + p.ankle_off[1];
    if (p.knees) { q[4] = p.knee_crouch; q[5] = p.knee_crouch; }
  }
  bool start(const GaitParams& p, const char* name, const float* qNow) {
    int m = find(name);
    if (m < 0) return false;
    first = MOVE_FIRST[m]; last = MOVE_FIRST[m + 1]; i = first; t = 0;
    nj = p.knees ? 6 : 4;
    for (int j = 0; j < nj; j++) q0[j] = qNow[j];
    on = true; aborted = false;
    return true;
  }
  // One tick. Returns false when the move has finished or was aborted by a fall; q = joint targets otherwise.
  bool step(const GaitParams& p, float dt, float roll, float pitch, float* q) {
    if (!on) return false;
    if (fmaxf(fabsf(roll), fabsf(pitch)) > p.fall_rad) { on = false; aborted = true; return false; }
    t += dt;
    while (i < last && t >= MOVE_KEYS[i].dur - 1e-6f) { t -= MOVE_KEYS[i].dur; servo(p, MOVE_KEYS[i].k, q0); i++; }
    if (i >= last) { on = false; return false; }
    float tgt[6]; servo(p, MOVE_KEYS[i].k, tgt);
    float u = t / MOVE_KEYS[i].dur; if (u > 1) u = 1;
    float s = 0.5f - 0.5f * cosf(GM_PI * u);
    for (int j = 0; j < nj; j++) q[j] = q0[j] + (tgt[j] - q0[j]) * s;
    return true;
  }
 private:
  int first = 0, last = 0, i = 0; float t = 0, q0[6] = {0};
};

// World-frame heading rate from the body gyro (ZYX Euler kinematics); integrating gyro z alone under-reads turns while rocking.
static inline float worldYawRate(const float g[3], float roll, float pitch) {
  return (g[1] * sinf(roll) + g[2] * cosf(roll)) / fmaxf(0.5f, cosf(pitch));
}

class Turner {
 public:
  float lead = 0.03f, coast = 0.5f, tol = 0.07f, settle = 1.2f, w_min = 0.35f, w_max = 0.8f, gain = 1.5f, timeout = 15.f;
  int tries = 2;
  bool on = false;
  void start(float angle, float heading) {
    target = heading + angle; t = 0; wait = 0; rate = 0; hLast = heading; left = tries; turning = true; on = true;
  }
  // Returns the gait turn command w; on = false when done (w is then 0).
  float step(float dt, float heading) {
    if (!on) return 0;
    t += dt;
    rate += 0.2f * ((heading - hLast) / dt - rate);
    hLast = heading;
    float err = target - heading;
    if (t > timeout) { on = false; return 0; }
    if (turning) {
      float sgn = err > 0 ? 1.f : -1.f;
      if (fabsf(err) - coast * rate * sgn < lead) { turning = false; wait = 0; return 0; }
      return sgn * fmaxf(w_min, fminf(w_max, gain * fabsf(err)));
    }
    wait += dt;
    if (wait >= settle - 1e-4f) {
      if (fabsf(err) > tol && left > 0) { left--; turning = true; }
      else on = false;
    }
    return 0;
  }
 private:
  float target = 0, t = 0, wait = 0, rate = 0, hLast = 0; int left = 0; bool turning = false;
};
