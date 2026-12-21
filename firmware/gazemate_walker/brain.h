// Brains uploaded over Wi-Fi: a small binary file (.gmb, written by sim/biped/mcu/export.py write_brain) stored in the
// ESP32's flash (LittleFS) and run by the same int8 maths as the compiled policy.h headers. Upload one from the robot's
// page; no reflashing. If no brain file is stored, the compiled policy (GM_POLICY) or the plain gait runs.
//
// File format "GMB1", little-endian:
//   char magic[4] = "GMB1"; uint16 nin, nout, nlayers, flags; char name[32]
//   float mean[nin], std[nin]
//   per layer: uint16 in, out; uint8 kind (0 none, 1 relu, 2 tanh, 3 elu); uint8 pad; float act_scale;
//              int8 W[out*in] (row-major, row = output); float w_scale[out]; float bias[out]
//   flags: bit0 = trained with the 8x8 grid sensor (GM_TOF_GRID inputs), bit1 = task-arena inputs (camera blobs),
//          bit2 = 8-task arena input (dock, push, follow, dodge, patrol_dock, seek_box, seek_ball, line),
//          bit3 = 4-column camera visual edge strip from OV2640 (BlobCam::edgeCol), bit4 = trained with the 160 deg camera lens,
//          bit5 = 4 inputs with the ball's position and velocity (balltrack.h)
#pragma once
#include <LittleFS.h>
#include <math.h>

struct BrainLayer { uint16_t in, out; uint8_t kind; float as; int8_t* W; float* ws; float* b; };

struct Brain {
  bool ok = false;
  uint16_t nin = 0, nout = 0, nl = 0, flags = 0;
  char name[33] = {0};
  float* mean = nullptr; float* sd = nullptr;
  BrainLayer L[6];
  float* bufA = nullptr; float* bufB = nullptr; int8_t* xq = nullptr; int width = 0;
  String err;

  static void* alloc(size_t n) {                 // internal DRAM for small weights when heap has headroom; PSRAM fallback
    if (n <= 24576 && ESP.getFreeHeap() > 90000) {
      void* p = malloc(n);
      if (p) return p;
    }
    void* p = ps_malloc(n);
    return p ? p : malloc(n);
  }
  void clear() {
    if (mean) free(mean); if (sd) free(sd);
    for (int i = 0; i < nl; i++) { free(L[i].W); free(L[i].ws); free(L[i].b); }
    if (bufA) free(bufA); if (bufB) free(bufB); if (xq) free(xq);
    mean = sd = bufA = bufB = nullptr; xq = nullptr; nl = 0; ok = false;
  }
  bool load(const char* path = "/brain.gmb") {
    clear();
    File f = LittleFS.open(path, "r");
    if (!f) { err = "no brain file"; return false; }
    char magic[4];
    if (f.read((uint8_t*)magic, 4) != 4 || memcmp(magic, "GMB1", 4) != 0) { err = "not a GMB1 brain"; f.close(); return false; }
    f.read((uint8_t*)&nin, 2); f.read((uint8_t*)&nout, 2); f.read((uint8_t*)&nl, 2); f.read((uint8_t*)&flags, 2);
    f.read((uint8_t*)name, 32); name[32] = 0;
    if (nl < 1 || nl > 6 || nin > 512 || nout > 16) { err = "bad header"; nl = 0; f.close(); return false; }
    mean = (float*)alloc(4 * nin); sd = (float*)alloc(4 * nin);
    f.read((uint8_t*)mean, 4 * nin); f.read((uint8_t*)sd, 4 * nin);
    width = nin;
    for (int i = 0; i < nl; i++) {
      BrainLayer& l = L[i]; uint8_t pad;
      f.read((uint8_t*)&l.in, 2); f.read((uint8_t*)&l.out, 2); f.read(&l.kind, 1); f.read(&pad, 1); f.read((uint8_t*)&l.as, 4);
      l.W = (int8_t*)alloc(l.in * l.out); l.ws = (float*)alloc(4 * l.out); l.b = (float*)alloc(4 * l.out);
      if (!l.W || !l.ws || !l.b) { err = "out of memory"; nl = i + 1; clear(); f.close(); return false; }
      f.read((uint8_t*)l.W, l.in * l.out); f.read((uint8_t*)l.ws, 4 * l.out); f.read((uint8_t*)l.b, 4 * l.out);
      if (l.in > width) width = l.in; if (l.out > width) width = l.out;
    }
    bool short_read = f.position() != f.size();
    f.close();
    if (short_read) { err = "file size does not match its header"; clear(); return false; }
    bufA = (float*)alloc(4 * width); bufB = (float*)alloc(4 * width); xq = (int8_t*)alloc(width);
    ok = true; err = "";
    return true;
  }
  static float act(float x, int k) {
    if (k == 1) return x > 0 ? x : 0;
    if (k == 2) return tanhf(x);
    if (k == 3) return x > 0 ? x : expf(x) - 1.f;
    return x;
  }
  // obs[nin] -> out[nout]; identical maths to policy_dense in the generated headers
  void step(const float* obs, float* out) {
    for (int i = 0; i < nin; i++) bufA[i] = (obs[i] - mean[i]) / sd[i];
    float* x = bufA; float* y = bufB;
    for (int li = 0; li < nl; li++) {
      BrainLayer& l = L[li];
      for (int i = 0; i < l.in; i++) { float v = roundf(x[i] / l.as); xq[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v)); }
      float* dst = (li == nl - 1) ? out : y;
      for (int o = 0; o < l.out; o++) {
        int32_t acc = 0; const int8_t* w = l.W + o * l.in;
        for (int i = 0; i < l.in; i++) acc += (int32_t)xq[i] * (int32_t)w[i];
        dst[o] = act((float)acc * (l.as * l.ws[o]) + l.b[o], l.kind);
      }
      float* t = x; x = y; y = t;
    }
  }
};
