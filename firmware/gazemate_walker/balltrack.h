// Where the ball is on the desk and how fast it rolls, from the camera blob, the gyro heading and the robot's own steps.
// Must match BallTrack in sim/biped/balltrack.py (tests/test_balltrack.py compiles this file and compares them).
// Four brain inputs: ball position ahead / left (in units of 0.5 m), ball velocity ahead / left (in units of 0.1 m/s).
#pragma once
#include <math.h>
#include "lens.h"

struct BallTrack {
  static const int N = 11;                     // camera frames kept: 1 s at 10 Hz
  static const int HOLD = 25;                  // keep predicting this many ticks after the ball was last seen
  int tick = 0, n = 0, head = 0, fitTick = -1000;
  int ts[N]; float px[N], py[N];               // sightings in a frame fixed to the desk
  float ex = 0, ey = 0;                        // the robot's own position, from its step command
  float fx = 0, fy = 0, vx = 0, vy = 0;
  void reset() { tick = 0; n = head = 0; fitTick = -1000; ex = ey = fx = fy = vx = vy = 0; }

  // call at 10 Hz. speed = gait.v * gait.act (0..1), heading in rad (+ = left)
  void step(float u, bool vis, float size, float heading, float speed, bool wide, float out[4]) {
    float c = cosf(heading), s = sinf(heading);
    tick++;
    float adv = 0.0035f * fmaxf(0.f, speed);   // 3.5 cm/s at full stride
    ex += adv * c; ey += adv * s;
    while (n > 0 && tick - ts[head] >= N) { head = (head + 1) % N; n--; }
    if (vis) {
      float r = 0.025f / fmaxf(size, 1e-3f) / (wide ? WIDE_V : NORMAL_TV);   // 5 cm ball: apparent size -> distance
      r = sqrtf(fmaxf(r * r - 0.01f, 1e-4f));                                // the lens is 10 cm above the ball's centre
      float b = heading - lensBearing(u, wide);
      int i = (head + n) % N; n++;
      ts[i] = tick; px[i] = ex + 0.047f * c + r * cosf(b); py[i] = ey + 0.047f * s + r * sinf(b);
      if (n >= 4) fit();
    }
    int age = tick - fitTick;
    if (age > HOLD) { for (int k = 0; k < 4; k++) out[k] = 0; return; }
    float dx = fx + vx * age * 0.1f - ex, dy = fy + vy * age * 0.1f - ey;
    out[0] = lensClamp((c * dx + s * dy) / 0.5f, -2, 2); out[1] = lensClamp((-s * dx + c * dy) / 0.5f, -2, 2);
    out[2] = lensClamp((c * vx + s * vy) / 0.1f, -2, 2); out[3] = lensClamp((-s * vx + c * vy) / 0.1f, -2, 2);
  }

 private:
  void fit() {                                 // straight line through the last second of sightings
    float mt = 0, mx = 0, my = 0, stt = 0, sx = 0, sy = 0;
    for (int k = 0; k < n; k++) { int i = (head + k) % N; mt += (ts[i] - tick) * 0.1f; mx += px[i]; my += py[i]; }
    mt /= n; mx /= n; my /= n;
    for (int k = 0; k < n; k++) { int i = (head + k) % N; float t = (ts[i] - tick) * 0.1f - mt; stt += t * t; sx += t * (px[i] - mx); sy += t * (py[i] - my); }
    vx = sx / stt; vy = sy / stt; fx = mx - vx * mt; fy = my - vy * mt; fitTick = tick;
  }
};
