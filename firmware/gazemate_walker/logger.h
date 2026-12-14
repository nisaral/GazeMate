// Run recorder and twin test.
//   Record: logs what the robot sensed and did at 50 Hz (up to ~60 s in PSRAM). Download it as JSON from the page and
//   open it in the Dream Lab "Real runs" view, or replay it in the simulator with sim/biped/replay_real.py.
//   Twin test: a fixed 22 s script (stand, ankle and hip steps, a short walk) recorded the same way. Feed the file to
//   sim/biped/twin_fit.py; it tunes the simulator (servo speed, lag, strength, mass) until it behaves like your robot.
#pragma once
#include <Arduino.h>

struct LogRow {
  uint32_t ms; float roll, pitch, gx, gy, gz, tof;
  float q[6];                // commanded joint targets (rad), knees zero on v3.1
  float v, w;                // walk / turn command after reflexes
  float a[4];                // brain output (residual actions), zero without a brain
  float blob[4][4];          // u, v, visible, size for pad, box, ball, tape
  uint8_t edge, limp, phase; // reflex flags; twin-test phase (0 outside the test)
};

struct Logger {
  LogRow* rows = nullptr; int cap = 0, n = 0; bool on = false; uint32_t t0 = 0;
  String label = "run"; float mass_g = 0;
  void begin() {
    cap = psramFound() ? 3200 : 500;                 // 64 s with PSRAM, 10 s without
    rows = (LogRow*)(psramFound() ? ps_malloc(sizeof(LogRow) * cap) : malloc(sizeof(LogRow) * cap));
    if (!rows) cap = 0;
  }
  void start(const String& lab) { n = 0; on = cap > 0; t0 = millis(); label = lab; }
  void stop() { on = false; }
  void add(const LogRow& r) {
    if (!on) return;
    if (n >= cap) { on = false; return; }
    rows[n] = r; rows[n].ms = millis() - t0; n++;
  }
};

// The twin-test script: joint targets and walk commands as a function of time. The simulator runs the identical
// script (sim/biped/twin_fit.py TWIN_SCRIPT); keep the two in step.
struct TwinScript {
  static const int NPH = 9;
  // phase: start s, end s, joint index stepped (-1 none), step size rad, walk v
  struct Ph { float t0, t1; int joint; float amp; float v; };
  Ph ph[NPH] = {{0, 2, -1, 0, 0},          // 1 stand still: IMU noise, bias, posture
                {2, 5, 2, 0.25f, 0},       // 2 left ankle step +0.25 rad, hold, back
                {5, 8, 3, 0.25f, 0},       // 3 right ankle step
                {8, 11, 0, 0.30f, 0},      // 4 left hip twist
                {11, 14, 1, 0.30f, 0},     // 5 right hip twist
                {14, 20, -1, 0, 1.0f},     // 6 walk forward 6 s
                {20, 22, -1, 0, 0},        // 7 stop and settle
                {22, 25, 4, 0.25f, 0},     // 8 Biped+ left knee step (skipped on 4-servo v3.1)
                {25, 28, 5, 0.25f, 0}};    // 9 Biped+ right knee step
  float T(int nq = 4) const { return ph[(nq > 4 ? NPH : 7) - 1].t1; }
  // fills q (zeros + one stepped joint) and v; returns phase number 1..NPH, 0 when finished
  int at(float t, float* q, int nq, float& v) const {
    for (int i = 0; i < nq; i++) q[i] = 0;
    v = 0;
    int lim = nq > 4 ? NPH : 7;
    for (int k = 0; k < lim; k++) if (t >= ph[k].t0 && t < ph[k].t1) {
      const Ph& p = ph[k];
      if (p.joint >= 0 && p.joint < nq && t - p.t0 < 1.5f) q[p.joint] = p.amp;   // step for 1.5 s, then back to 0
      v = p.v;
      return k + 1;
    }
    return 0;
  }
};
