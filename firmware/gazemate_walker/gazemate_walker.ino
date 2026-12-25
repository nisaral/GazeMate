// GazeMate walker firmware (v3.1, 4 servos; Biped+ with GM_BIPED_PLUS): the robot walks, stops at cliffs, and runs
// task brains (dock, push box, follow, dodge) by itself, no laptop needed.
//
//   50 Hz  gait engine (gait.h, identical to sim/biped/gait.py) + edge reflex + fall reflex
//   10 Hz  brain: a .gmb file uploaded over Wi-Fi (brain.h), or a compiled policy.h (GM_POLICY), correcting the gait
//   camera colour blobs on the second core (camblob.h) for the task brains
//   Wi-Fi  phone page: drive, voice commands, setup checklist, calibration wizard, brain upload, camera, recorder
//
// Setup from scratch needs no code edits: flash it from the browser (docs/flash), join the "GazeMate-XXXX" hotspot,
// enter your Wi-Fi, open http://gazemate.local. See docs/hardware_guide.md.
// Hardware: ESP32-CAM, I2C on SDA=15 SCL=14: PCA9685 0x40 (ch0 hip_L, ch1 hip_R, ch2 ankle_L, ch3 ankle_R, ch4-5 knees),
//   MPU6050 0x68, VL53L0X 0x29 (or VL53L5CX with GM_TOF_GRID).
// Libraries: "VL53L0X" by Pololu (or "SparkFun VL53L5CX"). Board: AI Thinker ESP32-CAM, Partition scheme "Minimal SPIFFS
//   (1.9MB APP with OTA)" so brains and Wi-Fi updates fit.

// #define GM_POLICY            // also compile policy.h in (used when no brain file is uploaded)
// #define GM_TOF_GRID          // VL53L5CX 8x8 instead of the VL53L0X beam
// #define GM_BIPED_PLUS        // Biped+: knee servos on channels 4-5
// #define GM_DIRECT_SERVO      // no PCA9685 (saves about Rs 250): the 4 servo signal wires go to IO12, IO13, IO2, IO4
#if defined(GM_DIRECT_SERVO) && defined(GM_BIPED_PLUS)
#error "GM_DIRECT_SERVO has only 4 free pins: Biped+ (6 servos) needs the PCA9685"
#endif
#define GM_VERSION "3.7"

#include <Wire.h>
#include <WebServer.h>
#include <Preferences.h>         // servo trims, Wi-Fi, colours survive power-off
#include <LittleFS.h>
#include "gait.h"
#include "moves.h"
#include "net.h"
#include "brain.h"
#include "camblob.h"
#include "balltrack.h"
#include "selftest.h"
#include "logger.h"
#include "page.h"
#ifdef GM_POLICY
#include "policy.h"
#endif
#ifdef GM_TOF_GRID
#include <SparkFun_VL53L5CX_Library.h>
SparkFun_VL53L5CX grid;
VL53L5CX_ResultsData gridData;
#else
#include <VL53L0X.h>
VL53L0X tofSensor;
#endif

// ---------------------------------------------------------------- servo output (PCA9685, raw registers)
const uint8_t PCA = 0x40, IMU = 0x68;
// Biped+ (v3.2): build with -DGM_BIPED_PLUS for the two knee servos on PCA9685 channels 4-5.
#ifdef GM_BIPED_PLUS
#define NSERVO 6
const int SERVO_CH[NSERVO] = {0, 1, 2, 3, 4, 5};
float SERVO_CENTER_US[NSERVO] = {1500, 1500, 1500, 1500, 1500, 1500};
float SERVO_US_PER_RAD[NSERVO] = {573, -573, 573, -573, 573, -573};
const char* SERVO_NAME[NSERVO] = {"hip_L", "hip_R", "ankle_L", "ankle_R", "knee_L", "knee_R"};
#else
#define NSERVO 4
const int SERVO_CH[NSERVO] = {0, 1, 2, 3};
// pulse (us) at 0 rad and us per rad; SG90: ~1500 us centre, ~600 us per 60 deg. Trim per servo after assembly.
float SERVO_CENTER_US[NSERVO] = {1500, 1500, 1500, 1500};
float SERVO_US_PER_RAD[NSERVO] = {573, -573, 573, -573};   // signs follow the mounting (mirror on the right side)
const char* SERVO_NAME[NSERVO] = {"hip_L", "hip_R", "ankle_L", "ankle_R"};
#endif
Preferences prefs;
bool calibMode = false;                // servo calibration: gait off, servos hold the commanded test pose
float calibQ[NSERVO] = {0};
void trimsLoad() {
  prefs.begin("gm", true);
  for (int i = 0; i < NSERVO; i++) {
    char k[8]; snprintf(k, sizeof k, "c%d", i); SERVO_CENTER_US[i] = prefs.getFloat(k, SERVO_CENTER_US[i]);
    snprintf(k, sizeof k, "s%d", i); SERVO_US_PER_RAD[i] = prefs.getFloat(k, SERVO_US_PER_RAD[i]);
  }
  prefs.end();
}
void trimsSave() {
  prefs.begin("gm", false);
  for (int i = 0; i < NSERVO; i++) {
    char k[8]; snprintf(k, sizeof k, "c%d", i); prefs.putFloat(k, SERVO_CENTER_US[i]);
    snprintf(k, sizeof k, "s%d", i); prefs.putFloat(k, SERVO_US_PER_RAD[i]);
  }
  prefs.end();
}

#ifdef GM_DIRECT_SERVO
// Servo pulses from the ESP32's own LEDC timers. The camera clock uses low-speed LEDC channel 0 / timer 0; these are
// high-speed channels 2-5 (timers 1-2), so they never touch it. IO12 is a boot-strapping pin: the servo input does not
// pull it high, so boot is unaffected. IO4 also drives the white flash LED, which glows faintly while the servo runs.
const int SERVO_PIN[4] = {12, 13, 2, 4};               // hip_L, hip_R, ankle_L, ankle_R
const int SERVO_BITS = 14;                             // 16384 counts per 20 ms = 1.2 us steps
void pcaInit() { for (int i = 0; i < 4; i++) ledcAttachChannel(SERVO_PIN[i], 50, SERVO_BITS, 2 + i); }
void servoUs(int ch, float us) { ledcWrite(SERVO_PIN[ch], (uint32_t)(us * (1 << SERVO_BITS) / 20000.0f)); }
void servosLimp() { for (int i = 0; i < NSERVO; i++) ledcWrite(SERVO_PIN[SERVO_CH[i]], 0); }
#else
void pcaWrite(uint8_t reg, uint8_t v) { Wire.beginTransmission(PCA); Wire.write(reg); Wire.write(v); Wire.endTransmission(); }
void pcaInit() {
  pcaWrite(0x00, 0x10);                  // sleep
  pcaWrite(0xFE, 121);                   // prescale for 50 Hz (25 MHz / (4096*50) - 1)
  pcaWrite(0x00, 0x20); delay(1);        // wake, auto-increment
}
void servoUs(int ch, float us) {
  uint16_t off = (uint16_t)(us * 4096.0f / 20000.0f);
  Wire.beginTransmission(PCA); Wire.write(0x06 + 4 * ch); Wire.write(0); Wire.write(0); Wire.write(off & 0xFF); Wire.write(off >> 8);
  Wire.endTransmission();
}
void servosLimp() { for (int i = 0; i < NSERVO; i++) { Wire.beginTransmission(PCA); Wire.write(0x06 + 4 * SERVO_CH[i]); Wire.write(0); Wire.write(0); Wire.write(0); Wire.write(0); Wire.endTransmission(); } }
#endif
void servosSet(const float q[NSERVO]) {
  for (int i = 0; i < NSERVO; i++) servoUs(SERVO_CH[i], constrain(SERVO_CENTER_US[i] + SERVO_US_PER_RAD[i] * q[i], 600.f, 2400.f));
}

// ---------------------------------------------------------------- IMU (MPU6050) with a complementary filter
float roll = 0, pitch = 0, accRoll = 0, accPitch = 0, gyro[3] = {0, 0, 0}, gyroBias[3] = {0, 0, 0}, heading = 0;
void imuInit() { Wire.beginTransmission(IMU); Wire.write(0x6B); Wire.write(0); Wire.endTransmission();
                 Wire.beginTransmission(IMU); Wire.write(0x1A); Wire.write(3); Wire.endTransmission(); }   // 44 Hz DLPF
void imuRead(float dt) {
  Wire.beginTransmission(IMU); Wire.write(0x3B); Wire.endTransmission(false);
  if (Wire.requestFrom(IMU, (uint8_t)14) != 14) return;
  int16_t r[7]; for (int i = 0; i < 7; i++) r[i] = (Wire.read() << 8) | Wire.read();
  float ax = r[0] / 16384.f, ay = r[1] / 16384.f, az = r[2] / 16384.f;
  for (int i = 0; i < 3; i++) gyro[i] = r[4 + i] / 131.f * DEG_TO_RAD - gyroBias[i];
  float rAcc = atan2f(ay, az), pAcc = atan2f(-ax, sqrtf(ay * ay + az * az));
  accRoll = rAcc; accPitch = pAcc;
  roll = 0.98f * (roll + gyro[0] * dt) + 0.02f * rAcc;
  pitch = 0.98f * (pitch + gyro[1] * dt) + 0.02f * pAcc;
  heading += worldYawRate(gyro, roll, pitch) * dt;   // world-frame, see moves.h
}

// ---------------------------------------------------------------- distance sensing
float tof = 0.093f;                   // centre reading (m)
#ifdef GM_TOF_GRID
float gridM[64], grid0[64];
void tofRead() {
  if (grid.isDataReady() && grid.getRangingData(&gridData)) {
    for (int i = 0; i < 64; i++) { float d = gridData.distance_mm[i] / 1000.f; gridM[i] = (d <= 0 || d > 1.2f) ? 2.f : d; }
    tof = 0.25f * (gridM[27] + gridM[28] + gridM[35] + gridM[36]);
  }
}
#else
void tofRead() {
  // Non-blocking continuous read: avoids Pololu's readRangeContinuousMillimeters() stalling the 50 Hz gait loop.
  if ((tofSensor.readReg(VL53L0X::RESULT_INTERRUPT_STATUS) & 0x07) == 0) return;
  uint16_t mm = tofSensor.readReg16Bit(VL53L0X::RESULT_RANGE_STATUS + 10);
  tofSensor.writeReg(VL53L0X::SYSTEM_INTERRUPT_CLEAR, 0x01);
  tof = (mm == 0 || mm > 1200) ? 2.f : mm / 1000.f;
}
#endif

// ---------------------------------------------------------------- state, commands
GaitEngine gait;
float q[NSERVO] = {0}, prevAct[4] = {0, 0, 0, 0}, a[4] = {0, 0, 0, 0};
float vCmd = 0, wCmd = 0;             // user command (from voice/buttons)
// 0-4: walking modes (one-hot input of walking brains); 5-12: task-arena tasks (camera brains; 9-12 need an 8-task brain)
const char* MODES[13] = {"walk", "edge", "step", "patrol", "goto", "dock", "push", "follow", "dodge",
                         "patrol_dock", "seek_box", "seek_ball", "line"};
bool goHome = false;                  // patrol_dock: "go home" pressed -> the task input switches to dock (as in the sim)
int mode = 1;                         // default: walk and stop before edges
bool running = false;
GaitParams base;
WebServer server(80);
Net net;
Brain brain;
BlobCam cam;
SelfTest selftest;
Logger logger;
TwinScript twin;
bool twinOn = false; float twinT = 0; int twinPhase = 0;
MovePlayer moves; Turner turner;     // scripted moves (sway, twist, wave, dance) and turn-by-angle (moves.h)
SemaphoreHandle_t camLock;
volatile bool camWanted = false;      // camera loop runs while a task brain, the recorder or the preview needs it
Blob blobs[4];                         // latest copy, written by the camera task (pad, box, ball, tape)
float camEdge[4] = {1.f, 1.f, 1.f, 1.f};
float blobMem[2][5] = {{0, 0, 15, 0, 0}, {0, 0, 15, 0, 0}};   // per slot: u (gyro dead-reckoned while unseen), v, seconds since seen (cap 15 s), u when seen, heading when seen
// Must match mem_u() in sim/biped/biped_env.py: where a blob last seen at u_seen should be after turning `turned` rad.
float memU(float uSeen, float turned) { return lensMemU(uSeen, turned, cam.wide); }
// camera objects in each task's two input slots: 0 pad, 1 box, 2 ball, 3 tape (sim: BLOBS in biped_env.py)
const int SLOT[8][2] = {{0, -1}, {1, 0}, {2, -1}, {0, 2}, {0, -1}, {1, 2}, {2, 1}, {3, -1}};
BallTrack ballTrack;                   // the ball's position and speed on the desk
const float BLOB_MEM_S = 15.f;        // must match BLOB_MEM_S in sim/biped/biped_env.py

bool arenaTask() { return mode >= 5; }

// Same order as BipedEnv._obs with obs_mode="mcu" (sim/biped/biped_env.py). Changing it breaks every brain.
int buildObs(float* o, bool withGrid, bool withArena, bool withCamEdge = false, bool withBall = false) {
  int n = 0;
  o[n++] = roll; o[n++] = pitch;
  for (int i = 0; i < 3; i++) o[n++] = gyro[i] / 5.f;
  o[n++] = fminf(tof, 0.5f) / 0.5f;
  o[n++] = gait.edge ? 1.f : 0.f;
  o[n++] = sinf(gait.phase); o[n++] = cosf(gait.phase); o[n++] = gait.act;
  for (int i = 0; i < NSERVO; i++) o[n++] = q[i] / 0.7f;
  o[n++] = constrain(roll * 5.f, -1.f, 1.f);
  for (int i = 0; i < 5; i++) o[n++] = (i == mode) ? 1.f : 0.f;      // all zero during a task (as in the sim)
  float h = atan2f(sinf(heading), cosf(heading)); o[n++] = h / PI;
  for (int i = 0; i < 4; i++) o[n++] = prevAct[i];
#ifdef GM_TOF_GRID
  if (withGrid) for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) {     // 4x4 min-pool of (d - d0)/0.1
    float m = 1e9f;
    for (int dr = 0; dr < 2; dr++) for (int dc = 0; dc < 2; dc++) { int i = (2 * r + dr) * 8 + 2 * c + dc; m = fminf(m, constrain((gridM[i] - grid0[i]) / 0.1f, -1.f, 3.f)); }
    o[n++] = m;
  }
#endif
  if (withCamEdge) for (int c = 0; c < 4; c++) o[n++] = camEdge[c];
  if (withArena) {
    int t = constrain(mode - 5, 0, 7);
    if (withBall) {
      Blob b; if (SLOT[t][0] == 2 || SLOT[t][1] == 2) b = blobs[2];
      ballTrack.step(b.u, b.vis > 0, b.size, h, gait.v * gait.act, cam.wide, o + n); n += 4;
    }
    int shown = (t == 4 && goHome) ? 0 : t;                          // patrol_dock after "go home" reads as dock
    int slots = (brain.ok && (brain.flags & 4)) ? 8 : 4;
    for (int i = 0; i < slots; i++) o[n++] = (i == shown) ? 1.f : 0.f;
    for (int k = 0; k < 2; k++) {
      int id = SLOT[t][k];
      if (id < 0) { for (int i = 0; i < 7; i++) o[n++] = 0; continue; }
      Blob b = blobs[id];
      if (b.vis > 0) { blobMem[k][0] = b.u; blobMem[k][1] = b.v; blobMem[k][2] = 0; blobMem[k][3] = b.u; blobMem[k][4] = h; }
      else {
        blobMem[k][2] = fminf(blobMem[k][2] + 0.1f, BLOB_MEM_S);     // called at 10 Hz
        if (blobMem[k][2] < BLOB_MEM_S) blobMem[k][0] = memU(blobMem[k][3], h - blobMem[k][4]);   // gyro dead-reckoning
      }
      o[n++] = b.u; o[n++] = b.v; o[n++] = b.vis; o[n++] = b.size;
      o[n++] = blobMem[k][0]; o[n++] = blobMem[k][1]; o[n++] = blobMem[k][2] / BLOB_MEM_S;
    }
  }
  return n;
}

// a camera task brain only works with the lens it was trained on
bool lensOk(const Brain& b) { return !(b.flags & 2) || (bool)(b.flags & 16) == cam.wide; }
String lensMsg(const Brain& b) {
  return (b.flags & 16) ? "this brain needs the 160 degree lens. If it is fitted, press Camera -> Wide lens first"
                        : "this brain needs the normal lens. If it is fitted, press Camera -> Wide lens to switch the setting off";
}
bool brainReady() {
  if (brain.ok) {
    if (!lensOk(brain)) return false;
    if ((brain.flags & 2) && !arenaTask()) return false;             // task-only brain does not hijack manual Walk
#ifndef GM_TOF_GRID
    if (brain.flags & 1) return false;
#endif
    return true;
  }
#ifdef GM_POLICY
  return !arenaTask();
#endif
  return false;
}
String brainInfo() {
  if (brain.ok) return String(brain.name) + " (" + brain.nin + " inputs" + ((brain.flags & 4) ? ", 8-task camera brain" : (brain.flags & 2) ? ", camera task brain" : (brain.flags & 8) ? ", camera-edge brain" : "") + ")";
#ifdef GM_POLICY
  return "compiled policy.h";
#endif
  return "";
}
// one 10 Hz brain step; returns false if the brain doesn't fit this robot's inputs
bool brainStep() {
  static float o[170];
  if (brain.ok) {
    bool g = brain.flags & 1, ar = brain.flags & 2, ce = brain.flags & 8, bt = brain.flags & 32;
    if (ar && !arenaTask()) return false;
#ifndef GM_TOF_GRID
    if (g) return false;                              // needs the 8x8 sensor build
#endif
    int n = buildObs(o, g, ar, ce, bt);
    if (n != brain.nin) return false;
    brain.step(o, a);
    return true;
  }
#ifdef GM_POLICY
  if (arenaTask()) return false;
  int n = buildObs(o, true, false, false);
  if (n != POLICY_NIN) return false;
  policy_step(o, a);
  return true;
#endif
  return false;
}

void calibrate() {                     // standing still on the desk: gyro bias, desk distance(s)
  float s[9]; float gb[3] = {0, 0, 0};
  for (int k = 0; k < 9; k++) { tofRead(); s[k] = tof; imuRead(0.02f); for (int i = 0; i < 3; i++) gb[i] += gyro[i] + gyroBias[i]; delay(40); }
  for (int i = 0; i < 3; i++) gyroBias[i] = gb[i] / 9.f;
  gait.calibrate(s, 9);
  roll = accRoll; pitch = accPitch;      // standing still: trust the accelerometer, so a slope reads at once
  gait.pitch_f = pitch;
#ifdef GM_BIPED_PLUS
  for (int i = 4; i < 6; i++)            // lean the knees into the slope before the first step (as in the sim)
    q[i] = gait.p.knee_crouch + constrain(gait.p.knee_lean * pitch, -0.35f, 0.35f);
#endif
#ifdef GM_TOF_GRID
  for (int i = 0; i < 64; i++) grid0[i] = gridM[i];
#endif
  if (cam.ok && camLock && xSemaphoreTake(camLock, pdMS_TO_TICKS(50))) { cam.learnSurface(); xSemaphoreGive(camLock); }
  heading = 0;
}

// ---------------------------------------------------------------- camera task (core 0)
void camTask(void*) {
  for (;;) {
    if (camWanted && cam.ok && xSemaphoreTake(camLock, pdMS_TO_TICKS(40))) {
      cam.update();
      for (int i = 0; i < 4; i++) { blobs[i] = cam.blob[i]; camEdge[i] = cam.edgeCol[i]; }
      xSemaphoreGive(camLock);
    }
    vTaskDelay(pdMS_TO_TICKS(camWanted ? 45 : 200));
  }
}

// ---------------------------------------------------------------- web handlers
uint32_t previewUntil = 0;   // (calibMode / calibQ are declared with the servo code above)

void startTask(int m) { mode = m; goHome = false; running = true; vCmd = 1; wCmd = 0; ballTrack.reset(); for (int k = 0; k < 2; k++) { blobMem[k][0] = blobMem[k][1] = blobMem[k][3] = blobMem[k][4] = 0; blobMem[k][2] = BLOB_MEM_S; } }
void handleCmd() {
  String c = server.arg("c");
  if (calibMode) { server.send(200, "text/plain", "finish calibration first"); return; }
  if (twinOn && c != "stop") { server.send(200, "text/plain", "twin test running"); return; }
  if (c == "walk") { if (arenaTask()) mode = 1; running = true; vCmd = 1; wCmd = 0; }
  else if (c == "stop") { running = false; vCmd = 0; wCmd = 0; twinOn = false; moves.on = false; turner.on = false; }
  else if (c == "left") { running = true; vCmd = 0; wCmd = 0.8f; }
  else if (c == "right") { running = true; vCmd = 0; wCmd = -0.8f; }
  else if (c == "calibrate") { running = false; calibrate(); }
  else if (c == "move") {                               // ?c=move&n=sway|twist|wave|dance
    if (gait.limp) { server.send(200, "text/plain", "stand the robot up first"); return; }
    running = false; vCmd = wCmd = 0; turner.on = false; if (arenaTask()) mode = 1;
    if (!moves.start(gait.p, server.arg("n").c_str(), q)) { server.send(400, "text/plain", "unknown move"); return; }
  }
  else if (c == "turn") {                               // ?c=turn&d=90 (degrees, + = left)
    moves.on = false; if (arenaTask()) mode = 1;
    turner.start(constrain(server.arg("d").toFloat(), -360.f, 360.f) * DEG_TO_RAD, heading);
    running = true; vCmd = 0; wCmd = 0;
  }
  else if (c == "home") { goHome = true; }
  else if (c == "task") {
    int t = server.arg("t").toInt();
    if (t < 5 || t > 12) { server.send(400, "text/plain", "task must be 5-12"); return; }
    if (!brain.ok || !(brain.flags & 2)) { server.send(200, "text/plain", "upload a task brain first (Brain section)"); return; }
    if (!lensOk(brain)) { server.send(200, "text/plain", lensMsg(brain)); return; }
    if (t > 8 && !(brain.flags & 4)) { server.send(200, "text/plain", "this task needs an 8-task brain (taskbc8...)"); return; }
    startTask(t);
  }
  server.send(200, "text/plain", "ok");
}
void handleCalib() {
  String act = server.arg("a"); int i = constrain(server.arg("i").toInt(), 0, NSERVO - 1); float v = server.arg("v").toFloat();
  if (act == "start") { running = false; calibMode = true; for (int j = 0; j < NSERVO; j++) calibQ[j] = 0; }
  else if (act == "trim") { SERVO_CENTER_US[i] = constrain(SERVO_CENTER_US[i] + v, 1000.f, 2000.f); calibQ[i] = 0; }
  else if (act == "test") { for (int j = 0; j < NSERVO; j++) calibQ[j] = 0; calibQ[i] = constrain(v, -0.5f, 0.5f); }
  else if (act == "zero") { for (int j = 0; j < NSERVO; j++) calibQ[j] = 0; }
  else if (act == "flip") { SERVO_US_PER_RAD[i] = -SERVO_US_PER_RAD[i]; calibQ[i] = 0; }
  else if (act == "save") trimsSave();
  else if (act == "end") { calibMode = false; for (int j = 0; j < NSERVO; j++) calibQ[j] = 0; }
  if (calibMode) servosSet(calibQ);
  server.send(200, "text/plain", "ok");
}
String jnum(float v, int d = 3) { return isfinite(v) ? String(v, d) : String("0"); }
void handleState() {
  String s = "{\"mode\":\"" + String(MODES[mode]) + "\",\"running\":" + (running ? "true" : "false") +
    ",\"roll\":" + jnum(roll * RAD_TO_DEG, 1) + ",\"pitch\":" + jnum(pitch * RAD_TO_DEG, 1) + ",\"heading\":" + jnum(heading * RAD_TO_DEG, 0) +
    ",\"tof_cm\":" + jnum(tof * 100, 1) + ",\"desk_cm\":" + jnum(gait.tof_desk * 100, 1) + ",\"edge\":" + (gait.edge ? "true" : "false") +
    ",\"limp\":" + (gait.limp ? "true" : "false") + ",\"act\":" + jnum(gait.act, 2) + ",\"v\":" + jnum(vCmd, 1) + ",\"w\":" + jnum(wCmd, 1) +
    ",\"brain\":\"" + brainInfo() + "\",\"calib\":" + (calibMode ? "true" : "false") + ",\"twin\":" + (twinOn ? twinPhase : 0) +
    ",\"rec\":" + (logger.on ? "true" : "false") + ",\"rows\":" + logger.n + ",\"cap\":" + logger.cap + ",\"servos\":[";
  for (int i = 0; i < NSERVO; i++) s += String(i ? "," : "") + "{\"name\":\"" + SERVO_NAME[i] + "\",\"us\":" + jnum(SERVO_CENTER_US[i], 0) + ",\"dir\":" + (SERVO_US_PER_RAD[i] > 0 ? 1 : -1) + "}";
  s += "],\"blobs\":[";
  for (int i = 0; i < 4; i++) s += String(i ? "," : "") + "[" + jnum(blobs[i].u, 2) + "," + jnum(blobs[i].v, 2) + "," + jnum(blobs[i].vis, 0) + "," + jnum(blobs[i].size, 2) + "]";
  s += "]}";
  server.send(200, "application/json", s);
}
void handleInfo() {
  String s = "{\"version\":\"" GM_VERSION "\",\"robot\":\"" + String(NSERVO == 6 ? "biped_plus" : "v3.1") + "\",\"nservo\":" + NSERVO +
    ",\"grid\":" +
#ifdef GM_TOF_GRID
    "true"
#else
    "false"
#endif
    + ",\"ip\":\"" + net.ip + "\",\"ap\":" + (net.apMode ? "true" : "false") + ",\"ssid\":\"" + net.ssid + "\",\"psram\":" + (psramFound() ? "true" : "false") +
    ",\"selftest\":" + selftest.json() + "}";
  server.send(200, "application/json", s);
}
// brain upload: written to /brain.tmp, checked by loading it, then kept as /brain.gmb
File upFile;
void handleBrainUpload() {
  HTTPUpload& u = server.upload();
  if (u.status == UPLOAD_FILE_START) upFile = LittleFS.open("/brain.tmp", "w");
  else if (u.status == UPLOAD_FILE_WRITE && upFile) upFile.write(u.buf, u.currentSize);
  else if (u.status == UPLOAD_FILE_END && upFile) upFile.close();
}
void handleBrainDone() {
  Brain test;
  if (!test.load("/brain.tmp")) { LittleFS.remove("/brain.tmp"); server.send(400, "text/plain", "Rejected: " + test.err); return; }
#ifndef GM_TOF_GRID
  if (test.flags & 1) { test.clear(); LittleFS.remove("/brain.tmp"); server.send(400, "text/plain", "Rejected: this brain needs the 8x8 VL53L5CX sensor build"); return; }
#endif
  if (!lensOk(test)) { String m = lensMsg(test); test.clear(); LittleFS.remove("/brain.tmp"); server.send(400, "text/plain", "Rejected: " + m); return; }
  test.clear();
  running = false;
  LittleFS.remove("/brain.gmb"); LittleFS.rename("/brain.tmp", "/brain.gmb");
  bool ok = brain.load();
  server.send(ok ? 200 : 500, "text/plain", ok ? "Brain installed: " + brainInfo() : "Install failed: " + brain.err);
}
void handleCamJpg() {
  previewUntil = millis() + 5000; camWanted = true;
  uint8_t* jpg = nullptr; size_t len = 0;
  bool ok = false;
  if (xSemaphoreTake(camLock, pdMS_TO_TICKS(40))) { ok = cam.jpeg(&jpg, &len); xSemaphoreGive(camLock); }
  if (!ok) { server.send(503, "text/plain", "camera busy"); return; }
  server.sendHeader("Cache-Control", "no-store");
  server.send_P(200, "image/jpeg", (const char*)jpg, len);
  free(jpg);
}
void handleCamCmd() {
  String act = server.arg("a");
  if (act == "learn") {
    bool ok = false;
    if (xSemaphoreTake(camLock, pdMS_TO_TICKS(300))) { ok = cam.learn(server.arg("t").toInt()); xSemaphoreGive(camLock); }
    server.send(200, "text/plain", ok ? "learned" : "camera not ready"); return;
  }
  if (act == "hflip") { cam.hflip = !cam.hflip; cam.applyFlip(); cam.save(); }
  if (act == "vflip") { cam.vflip = !cam.vflip; cam.applyFlip(); cam.save(); }
  if (act == "wide") {
    running = false;                                     // the installed brain may no longer fit this lens
    cam.wide = !cam.wide; cam.save();
    server.send(200, "text/plain", String("Lens setting: ") + (cam.wide ? "160 degree wide" : "normal") + (brain.ok && !lensOk(brain) ? ". Note: " + lensMsg(brain) : String("")));
    return;
  }
  server.send(200, "text/plain", "ok");
}
void handleLog() {
  String act = server.arg("a");
  if (act == "start") { logger.mass_g = server.arg("mass").toFloat(); logger.start(server.arg("label").length() ? server.arg("label") : String("run")); }
  else if (act == "stop") logger.stop();
  else if (act == "twin") {
    if (calibMode) { server.send(200, "text/plain", "finish calibration first"); return; }
    logger.mass_g = server.arg("mass").toFloat();
    calibrate(); running = false; mode = 1; twinOn = true; twinT = 0; logger.start("twin");
  }
  server.send(200, "text/plain", "ok");
}
void handleLogJson() {                 // streamed: up to 3200 rows
  server.setContentLength(CONTENT_LENGTH_UNKNOWN);
  server.sendHeader("Content-Disposition", "attachment; filename=gazemate_" + logger.label + ".json");
  server.send(200, "application/json", "");
  String h = "{\"format\":\"gazemate-log-1\",\"label\":\"" + logger.label + "\",\"robot\":\"" + String(NSERVO == 6 ? "biped_plus" : "v3.1") +
    "\",\"version\":\"" GM_VERSION "\",\"mass_g\":" + jnum(logger.mass_g, 1) + ",\"hz\":50,\"brain\":\"" + brainInfo() + "\",\"servos\":[";
  for (int i = 0; i < NSERVO; i++) h += String(i ? "," : "") + "{\"us\":" + jnum(SERVO_CENTER_US[i], 0) + ",\"us_per_rad\":" + jnum(SERVO_US_PER_RAD[i], 1) + "}";
  h += "],\"cols\":[\"ms\",\"roll\",\"pitch\",\"gx\",\"gy\",\"gz\",\"tof\",\"q0\",\"q1\",\"q2\",\"q3\",\"q4\",\"q5\",\"v\",\"w\",\"a0\",\"a1\",\"a2\",\"a3\","
       "\"pad_u\",\"pad_v\",\"pad_vis\",\"pad_size\",\"box_u\",\"box_v\",\"box_vis\",\"box_size\",\"ball_u\",\"ball_v\",\"ball_vis\",\"ball_size\","
       "\"tape_u\",\"tape_v\",\"tape_vis\",\"tape_size\",\"edge\",\"limp\",\"phase\"],\"rows\":[";
  server.sendContent(h);
  String chunk;
  for (int i = 0; i < logger.n; i++) {
    const LogRow& r = logger.rows[i];
    chunk += String(i ? "," : "") + "[" + r.ms + "," + jnum(r.roll, 4) + "," + jnum(r.pitch, 4) + "," + jnum(r.gx, 3) + "," + jnum(r.gy, 3) + "," + jnum(r.gz, 3) + "," + jnum(r.tof, 3);
    for (int k = 0; k < 6; k++) chunk += "," + jnum(r.q[k], 3);
    chunk += "," + jnum(r.v, 2) + "," + jnum(r.w, 2);
    for (int k = 0; k < 4; k++) chunk += "," + jnum(r.a[k], 3);
    for (int b = 0; b < 4; b++) for (int k = 0; k < 4; k++) chunk += "," + jnum(r.blob[b][k], 2);
    chunk += "," + String(r.edge) + "," + String(r.limp) + "," + String(r.phase) + "]";
    if (chunk.length() > 2000) { server.sendContent(chunk); chunk = ""; }
  }
  server.sendContent(chunk + "]}");
  server.sendContent("");
}

// ---------------------------------------------------------------- main loop
void setup() {
  Serial.begin(115200);
  Wire.begin(15, 14, 400000);
  trimsLoad();
  pcaInit(); imuInit();
#ifdef GM_TOF_GRID
  grid.begin(); grid.setResolution(64); grid.setRangingFrequency(15); grid.startRanging();
#else
  tofSensor.init(); tofSensor.setTimeout(30); tofSensor.setMeasurementTimingBudget(20000); tofSensor.startContinuous();
#endif
#ifdef GM_BIPED_PLUS
  gait.p.knees = true;
#endif
  base = gait.p;
  LittleFS.begin(true);                // formats the brain area on first boot
  brain.load();
  camLock = xSemaphoreCreateMutex();
  cam.begin();
  xTaskCreatePinnedToCore(camTask, "cam", 6144, nullptr, 1, nullptr, 0);
  logger.begin();
  delay(500); calibrate();
  servosSet(q);
  selftest.run(tof, cam.ok, brain.ok, brainInfo());
  net.begin();
  net.routes(server);
  server.on("/", [] { server.send_P(200, "text/html", PAGE); });
  server.on("/cmd", handleCmd);
  server.on("/mode", [] { mode = constrain(server.arg("m").toInt(), 0, 4); server.send(200, "text/plain", "ok"); });
  server.on("/state", handleState);
  server.on("/info", handleInfo);
  server.on("/calib", handleCalib);
  server.on("/selftest", [] { selftest.run(tof, cam.ok, brain.ok, brainInfo()); server.send(200, "application/json", selftest.json()); });
  server.on("/brain", HTTP_POST, handleBrainDone, handleBrainUpload);
  server.on("/brain/delete", [] { running = false; brain.clear(); LittleFS.remove("/brain.gmb"); server.send(200, "text/plain", "brain removed"); });
  server.on("/cam.jpg", handleCamJpg);
  server.on("/cam", handleCamCmd);
  server.on("/log", handleLog);
  server.on("/log.json", handleLogJson);
  server.onNotFound([] {                                // captive portal: send hotspot users to the setup page
    if (net.apMode) { server.sendHeader("Location", "http://192.168.4.1/"); server.send(302, "text/plain", ""); }
    else server.send(404, "text/plain", "not found");
  });
  server.begin();
  String where = net.apMode ? "(hotspot " + net.apName + ", password gazemate)" : String("(also http://gazemate.local/)");
  Serial.printf("GazeMate %s ready: http://%s/  %s\n", GM_VERSION, net.ip.c_str(), where.c_str());
  for (int i = 0; i < selftest.n; i++) Serial.printf("  [%s] %s: %s\n", selftest.c[i].ok ? " OK " : "FAIL", selftest.c[i].name, selftest.c[i].detail.c_str());
}

uint32_t lastTick = 0; int tick = 0; bool brainActive = false;
void loop() {
  server.handleClient();
  net.loop();
  uint32_t now = micros();
  if (now - lastTick < 20000) return;                  // 50 Hz
  float dt = (now - lastTick) * 1e-6f; lastTick = now;
  imuRead(dt); tofRead();
  camWanted = (running && (arenaTask() || (brain.ok && (brain.flags & 10)))) || (logger.on && brain.ok && (brain.flags & 10)) || millis() < previewUntil;
  if (calibMode) { servosSet(calibQ); return; }        // calibration holds the test pose; gait and brain are paused
  float v = running ? vCmd : 0, w = running ? wCmd : 0;
  bool usedScript = false;
  if (turner.on) { wCmd = turner.step(dt, heading); if (!turner.on) running = false; }
  bool wantBrain = !twinOn && !moves.on && running && (vCmd > 0 || arenaTask()) && brainReady();
  if (twinOn) {                                         // twin test: scripted joints / walk, identical in the simulator
    brainActive = false;
    twinT += dt;
    float tv; twinPhase = twin.at(twinT, q, NSERVO, tv);
    if (twinPhase == 0) { twinOn = false; logger.stop(); }
    else if (tv > 0) { v = tv; w = 0; }
    else { servosSet(q); usedScript = true; }
  } else if (moves.on) {                               // scripted move: joints straight from moves.h, reflexes still on
    brainActive = false;
    if (moves.step(gait.p, dt, roll, pitch, q)) { servosSet(q); usedScript = true; }
  } else if (wantBrain) {
    if ((tick % 5) == 0) {                              // 10 Hz, like training
      brainActive = brainStep();
      if (brainActive) for (int i = 0; i < 4; i++) { a[i] = constrain(a[i], -1.f, 1.f); prevAct[i] = a[i]; }
    }
  } else {
    brainActive = false;
  }
  if (brainActive && wantBrain) {                       // residual mapping, same as BipedEnv._apply_action
    v = vCmd * constrain(1.f + a[0], 0.f, 1.f);
    w = 0.6f * a[1];
    gait.p.ankle_amp = base.ankle_amp * (1 + 0.3f * a[2]);
    gait.p.period = base.period * (1 + 0.3f * a[3]);
  } else {
    gait.p.ankle_amp = base.ankle_amp;
    gait.p.period = base.period;
    if (!wantBrain) for (int i = 0; i < 4; i++) a[i] = prevAct[i] = 0;
  }
  if (!usedScript) { if (gait.step(dt, v, w, roll, pitch, tof, q)) servosSet(q); else servosLimp(); }
  if (logger.on) {
    LogRow r = {};
    r.roll = roll; r.pitch = pitch; r.gx = gyro[0]; r.gy = gyro[1]; r.gz = gyro[2]; r.tof = tof;
    for (int i = 0; i < NSERVO && i < 6; i++) r.q[i] = q[i];
    r.v = v; r.w = w;
    for (int i = 0; i < 4; i++) r.a[i] = a[i];
    for (int b = 0; b < 4; b++) { r.blob[b][0] = blobs[b].u; r.blob[b][1] = blobs[b].v; r.blob[b][2] = blobs[b].vis; r.blob[b][3] = blobs[b].size; }
    r.edge = gait.edge; r.limp = gait.limp; r.phase = twinOn ? twinPhase : 0;
    logger.add(r);
  }
  tick++;
}
