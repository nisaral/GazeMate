// Colour-blob camera for the task arena (dock, push box, follow, dodge): the on-chip version of BipedEnv._blob in the
// simulator. Each frame (QQVGA 160x120, RGB565) is scanned at every 2nd pixel; pixels whose hue/saturation/brightness
// fall in a target's range count towards that target's blob. Per target it reports what the sim reports:
//   u (+ = right, -1..1), v (+ = up, -1..1), visible (0/1), size = blob radius / half the image height.
// Targets: 0 = dock pad (green), 1 = box (red), 2 = ball (orange), 3 = tape line (blue). "Learn" on the robot's page samples the centre of
// the image and stores that colour, so your own pad, box and ball work under your own lights.
#pragma once
#include "esp_camera.h"
#include "img_converters.h"
#include <Preferences.h>

// AI-Thinker ESP32-CAM pins (the camera has its own bus; the robot's I2C stays on 14/15)
#define CAM_PWDN 32
#define CAM_XCLK 0
#define CAM_SIOD 26
#define CAM_SIOC 27
#define CAM_Y9 35
#define CAM_Y8 34
#define CAM_Y7 39
#define CAM_Y6 36
#define CAM_Y5 21
#define CAM_Y4 19
#define CAM_Y3 18
#define CAM_Y2 5
#define CAM_VSYNC 25
#define CAM_HREF 23
#define CAM_PCLK 22

struct ColourRange { float hue, tol, smin, vmin; };
struct Blob { float u = 0, v = 0, vis = 0, size = 0; };

struct BlobCam {
  bool ok = false;
  static const int NT = 4;
  ColourRange rng[NT] = {{130, 30, 0.35f, 0.20f},   // green pad
                         {358, 16, 0.45f, 0.25f},   // red box
                         {28, 12, 0.50f, 0.35f},    // orange ball
                         {220, 25, 0.40f, 0.20f}};  // blue tape
  bool hflip = false, vflip = false;
  Blob blob[NT];
  uint32_t frames = 0;
  const char* NAMES[NT] = {"pad", "box", "ball", "tape"};

  bool begin() {
    camera_config_t c = {};
    c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
    c.pin_d0 = CAM_Y2; c.pin_d1 = CAM_Y3; c.pin_d2 = CAM_Y4; c.pin_d3 = CAM_Y5;
    c.pin_d4 = CAM_Y6; c.pin_d5 = CAM_Y7; c.pin_d6 = CAM_Y8; c.pin_d7 = CAM_Y9;
    c.pin_xclk = CAM_XCLK; c.pin_pclk = CAM_PCLK; c.pin_vsync = CAM_VSYNC; c.pin_href = CAM_HREF;
    c.pin_sccb_sda = CAM_SIOD; c.pin_sccb_scl = CAM_SIOC; c.pin_pwdn = CAM_PWDN; c.pin_reset = -1;
    c.xclk_freq_hz = 20000000; c.pixel_format = PIXFORMAT_RGB565; c.frame_size = FRAMESIZE_QQVGA;
    c.fb_count = 1; c.grab_mode = CAMERA_GRAB_LATEST; c.fb_location = CAMERA_FB_IN_DRAM;
    ok = esp_camera_init(&c) == ESP_OK;
    load();
    applyFlip();
    return ok;
  }
  void applyFlip() {
    sensor_t* s = ok ? esp_camera_sensor_get() : nullptr;
    if (s) { s->set_hmirror(s, hflip); s->set_vflip(s, vflip); }
  }
  void load() {
    Preferences p; p.begin("blob", true);
    for (int i = 0; i < NT; i++) {
      char k[6];
      snprintf(k, sizeof k, "h%d", i); rng[i].hue = p.getFloat(k, rng[i].hue);
      snprintf(k, sizeof k, "s%d", i); rng[i].smin = p.getFloat(k, rng[i].smin);
      snprintf(k, sizeof k, "v%d", i); rng[i].vmin = p.getFloat(k, rng[i].vmin);
    }
    hflip = p.getBool("hf", false); vflip = p.getBool("vf", false);
    p.end();
  }
  void save() {
    Preferences p; p.begin("blob", false);
    for (int i = 0; i < NT; i++) {
      char k[6];
      snprintf(k, sizeof k, "h%d", i); p.putFloat(k, rng[i].hue);
      snprintf(k, sizeof k, "s%d", i); p.putFloat(k, rng[i].smin);
      snprintf(k, sizeof k, "v%d", i); p.putFloat(k, rng[i].vmin);
    }
    p.putBool("hf", hflip); p.putBool("vf", vflip);
    p.end();
  }
  static void hsv(uint16_t px, float& h, float& s, float& v) {
    px = (px >> 8) | (px << 8);                      // the camera sends RGB565 big-endian
    float r = ((px >> 11) & 31) / 31.f, g = ((px >> 5) & 63) / 63.f, b = (px & 31) / 31.f;
    float mx = fmaxf(r, fmaxf(g, b)), mn = fminf(r, fminf(g, b)), d = mx - mn;
    v = mx; s = mx > 0 ? d / mx : 0;
    if (d < 1e-4f) { h = 0; return; }
    if (mx == r) h = 60.f * fmodf((g - b) / d + 6.f, 6.f);
    else if (mx == g) h = 60.f * ((b - r) / d + 2.f);
    else h = 60.f * ((r - g) / d + 4.f);
  }
  static float hueDist(float a, float b) { float d = fabsf(a - b); return d > 180 ? 360 - d : d; }

  // grab one frame and update blob[0..3]; ~8 ms at QQVGA with stride 2
  void update() {
    if (!ok) return;
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) return;
    const int W = fb->width, H = fb->height;
    const uint16_t* p = (const uint16_t*)fb->buf;
    uint32_t n[NT] = {0}; float sx[NT] = {0}, sy[NT] = {0};
    static uint16_t rowN[256]; static float rowX[256];          // tape pixels per (stride-2) row
    memset(rowN, 0, sizeof rowN); memset(rowX, 0, sizeof rowX);
    for (int y = 0; y < H; y += 2) for (int x = 0; x < W; x += 2) {
      float h, s, v; hsv(p[y * W + x], h, s, v);
      for (int t = 0; t < NT; t++)
        if (s >= rng[t].smin && v >= rng[t].vmin && hueDist(h, rng[t].hue) <= rng[t].tol) {
          n[t]++; sx[t] += x; sy[t] += y;
          if (t == 3 && (y >> 1) < 256) { rowN[y >> 1]++; rowX[y >> 1] += x; }
        }
    }
    for (int t = 0; t < NT; t++) {
      if (t == 3) {                                  // tape: the nearest visible bit (lowest rows), like _line_seen() in the sim
        int yb = -1;
        for (int r = (H >> 1) - 1; r >= 0; r--) if (rowN[r] >= 2) { yb = r; break; }
        uint32_t bn = 0; float bx = 0;
        for (int r = yb; r >= 0 && r > yb - 4; r--) { bn += rowN[r]; bx += rowX[r]; }   // an 8-pixel band
        float size = sqrtf(bn * 4.f / PI) / (H / 2.f);
        if (yb >= 0 && bn >= 4) {
          blob[t].u = (bx / bn - W / 2.f) / (W / 2.f);
          blob[t].v = (H / 2.f - (2 * yb - 3)) / (H / 2.f);
          blob[t].vis = 1; blob[t].size = fminf(size, 1.f);
        } else blob[t] = Blob();
        continue;
      }
      float area = n[t] * 4.f;                       // stride 2 in x and y
      float size = sqrtf(area / PI) / (H / 2.f);
      if (n[t] >= 6 && size >= 0.03f) {
        float cx = sx[t] / n[t], cy = sy[t] / n[t];
        blob[t].u = (cx - W / 2.f) / (W / 2.f);
        blob[t].v = (H / 2.f - cy) / (H / 2.f);
        blob[t].vis = 1; blob[t].size = fminf(size, 1.f);
      } else blob[t] = Blob();
    }
    esp_camera_fb_return(fb);
    frames++;
  }
  // sample the centre 12x12 pixels and store that colour for target t
  bool learn(int t) {
    if (!ok || t < 0 || t >= NT) return false;
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) return false;
    const int W = fb->width, H = fb->height; const uint16_t* p = (const uint16_t*)fb->buf;
    float cx = 0, cy = 0, ss = 0, vv = 0; int k = 0;
    for (int y = H / 2 - 6; y < H / 2 + 6; y++) for (int x = W / 2 - 6; x < W / 2 + 6; x++) {
      float h, s, v; hsv(p[y * W + x], h, s, v);
      cx += cosf(h * DEG_TO_RAD); cy += sinf(h * DEG_TO_RAD); ss += s; vv += v; k++;
    }
    esp_camera_fb_return(fb);
    float hue = atan2f(cy, cx) * RAD_TO_DEG; if (hue < 0) hue += 360;
    rng[t].hue = hue; rng[t].smin = 0.55f * ss / k; rng[t].vmin = 0.45f * vv / k;
    save();
    return true;
  }
  // JPEG of the current view for the page's camera preview
  bool jpeg(uint8_t** out, size_t* len) {
    if (!ok) return false;
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) return false;
    bool r = frame2jpg(fb, 70, out, len);
    esp_camera_fb_return(fb);
    return r;
  }
};
