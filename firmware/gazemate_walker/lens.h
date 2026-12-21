// Where a camera pixel points, for the two OV2640 lenses the robot supports. Must match biped_env.py (mem_u, _blob).
//   normal: the ~66 deg kit lens. u, v are plain image positions; tan() turns u into a bearing.
//   wide:   the 160 deg (diagonal) lens, ~128 x 96 deg on the 4:3 image, treated as an equidistant fisheye.
//           u is the true floor bearing / WIDE_H (the 25 deg camera tilt is removed), v is the image height.
// No Arduino calls in here, so tests/test_lens.py can compile it on a computer and compare it with the simulator.
#pragma once
#include <math.h>
const float LENS_D2R = 0.017453292519943295f;
const float WIDE_H = 64.f * LENS_D2R, WIDE_V = 48.f * LENS_D2R, LENS_TILT = 25.f * LENS_D2R;
const float NORMAL_TV = tanf(20.5f * LENS_D2R), NORMAL_TH = NORMAL_TV * 4.f / 3.f;   // tan(half view), vertical and horizontal
const float WIDE_U_MAX = 1.4f;

inline float lensClamp(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

// image position (xn right, yn up, both -1..1) -> blob u
inline float lensU(float xn, float yn, bool wide) {
  if (!wide) return xn;
  float x = xn * WIDE_H, y = yn * WIDE_V, t = sqrtf(x * x + y * y) + 1e-9f, k = sinf(t) / t;
  return lensClamp(atan2f(k * x, cosf(t) * cosf(LENS_TILT) + k * y * sinf(LENS_TILT)) / WIDE_H, -WIDE_U_MAX, WIDE_U_MAX);
}
// where a blob last seen at uSeen should be after turning `turned` rad
inline float lensMemU(float uSeen, float turned, bool wide) {
  float b = (wide ? uSeen * WIDE_H : atanf(uSeen * NORMAL_TH)) + turned;
  b = atan2f(sinf(b), cosf(b));
  if (wide) return b / WIDE_H;
  return lensClamp(tanf(lensClamp(b, -1.4f, 1.4f)) / NORMAL_TH, -4.f, 4.f);
}
// blob u -> bearing in rad, + = right of straight ahead
inline float lensBearing(float u, bool wide) { return wide ? u * WIDE_H : atanf(u * NORMAL_TH); }
// angle below the camera axis of an image row (down = 0 centre .. 1 bottom edge)
inline float lensRowAngle(float down, bool wide) { return wide ? down * WIDE_V : atanf(down * NORMAL_TV); }
