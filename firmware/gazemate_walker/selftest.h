// Power-on self-test: is every board answering, and was the last reset a power problem? The robot's page shows the
// result as a checklist with a fix for each failure, so wiring mistakes show up before the first step.
#pragma once
#include <Wire.h>
#include "esp_system.h"

struct Check { const char* name; bool ok; String detail; const char* fix; };

struct SelfTest {
  Check c[7]; int n = 0;
  static bool ping(uint8_t a) { Wire.beginTransmission(a); return Wire.endTransmission() == 0; }
  static int readReg(uint8_t a, uint8_t r) {
    Wire.beginTransmission(a); Wire.write(r);
    if (Wire.endTransmission(false) != 0) return -1;
    if (Wire.requestFrom(a, (uint8_t)1) != 1) return -1;
    return Wire.read();
  }
  void add(const char* name, bool ok, String detail, const char* fix) { if (n < 7) c[n++] = {name, ok, detail, fix}; }

  // tof_m: a fresh distance reading; cam_ok: camera init result
  void run(float tof_m, bool cam_ok, bool brain_ok, const String& brain_info) {
    n = 0;
#ifdef GM_DIRECT_SERVO
    add("Servos (direct, no PCA9685)", true, "signals on IO12, IO13, IO2, IO4",
        "If a servo does not move, check its orange wire is on the right pin and its red/brown wires on the 5V/GND rails.");
#else
    add("Servo board (PCA9685, 0x40)", ping(0x40), ping(0x40) ? "answering" : "not found",
        "Check PCA9685 VCC to 3V3, GND, SDA to IO15, SCL to IO14.");
#endif
    int who = readReg(0x68, 0x75);
    add("IMU (MPU6050, 0x68)", who == 0x68 || who == 0x70 || who == 0x72 || who == 0x98,
        who < 0 ? "not found" : String("WHO_AM_I 0x") + String(who, HEX),
        "Check MPU6050 VCC to 3V3, GND, SDA/SCL rows. AD0 must be unconnected or to GND.");
    bool tofOk = ping(0x29);
    add("Distance sensor (VL53L0X, 0x29)", tofOk && tof_m > 0.02f && tof_m < 1.5f,
        tofOk ? String(tof_m * 100, 1) + " cm" : "not found",
        "Check VIN to 3V3, GND, SDA/SCL. If it reads 200 cm, it's aimed at the sky: tilt it 45 deg down at the desk.");
    add("Camera (OV2640)", cam_ok, cam_ok ? "ready" : "init failed",
        "Reseat the camera ribbon (lift the black latch, push the ribbon in fully, press the latch down). Needed only for task brains.");
    esp_reset_reason_t r = esp_reset_reason();
    add("Power", r != ESP_RST_BROWNOUT, r == ESP_RST_BROWNOUT ? "last restart was a brown-out" : "ok",
        "Use a 5 V 2 A adapter and both 1000 uF capacitors across 5V and GND; servo power must come from the 5V rail, not the ESP32.");
    add("Brain", true, brain_ok ? brain_info : "none uploaded: tuned gait + reflexes",
        "Optional. Upload a .gmb brain in the Brain section.");
  }
  bool allOk() const { for (int i = 0; i < n; i++) if (!c[i].ok) return false; return true; }
  String json() const {
    String s = "[";
    for (int i = 0; i < n; i++) {
      if (i) s += ",";
      s += String("{\"name\":\"") + c[i].name + "\",\"ok\":" + (c[i].ok ? "true" : "false") + ",\"detail\":\"" + c[i].detail +
           "\",\"fix\":\"" + c[i].fix + "\"}";
    }
    return s + "]";
  }
};
