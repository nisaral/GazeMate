"""Turn a small actor network into int8 C code for the ESP32 (no TensorFlow Lite).

An actor is a list of dense layers [(W, b, act), ...] with act in {"relu", "tanh", "elu", "none"}, plus an input
normaliser (mean, std). This module:
    quantize(actor, calib_obs)   per-layer int8 weights (symmetric, per output channel) + float scales
    Int8Actor                    numpy emulation of exactly what the C code computes (used in sim to score int8)
    write_header(...)            policy_<name>.h : int8 weight arrays, float scales/biases, policy_step()
    c_parity(...)                compiles a test harness with gcc and checks C output == numpy emulation
    cost(...)                    params, flash bytes, MACs, rough ESP32-S3 time

Why per-channel int8 with float scales: the ESP32-S3 has an FPU and 512 KB SRAM; int8 weights cut flash/RAM 4x and
the int8 x int8 -> int32 dot products are the expensive part. Activations are re-quantized per layer from calibration.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

def _simnorm8(x):
    g = x.reshape(*x.shape[:-1], -1, 8)
    e = np.exp(g - g.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).reshape(x.shape)


ACTS = {"relu": lambda x: np.maximum(x, 0), "tanh": np.tanh, "elu": lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1),
        "none": lambda x: x, "simnorm8": _simnorm8}


def actor_from_torch(seq, mean, std, out_act="tanh"):
    """nn.Sequential of Linear/activation modules -> layer list."""
    import torch.nn as nn
    layers, pending = [], None
    for m in seq:
        if isinstance(m, nn.Linear):
            if pending is not None:
                layers.append((pending[0], pending[1], "none"))
            pending = (m.weight.detach().cpu().numpy().astype(np.float32), m.bias.detach().cpu().numpy().astype(np.float32))
        else:
            name = {nn.ReLU: "relu", nn.Tanh: "tanh", nn.ELU: "elu"}.get(type(m))
            if name and pending is not None:
                layers.append((pending[0], pending[1], name))
                pending = None
    if pending is not None:
        layers.append((pending[0], pending[1], out_act))
    return dict(layers=layers, mean=np.asarray(mean, np.float32), std=np.asarray(std, np.float32))


def fp32_forward(actor, obs):
    x = (np.asarray(obs, np.float32) - actor["mean"]) / actor["std"]
    for W, b, act in actor["layers"]:
        x = ACTS[act](x @ W.T + b)
    return x


def quantize(actor, calib_obs):
    """Per-output-channel symmetric int8 weights; per-layer input activation scale from calibration (99.9th pct)."""
    q = dict(mean=actor["mean"], std=actor["std"], layers=[])
    x = (np.asarray(calib_obs, np.float32) - actor["mean"]) / actor["std"]
    for W, b, act in actor["layers"]:
        a_scale = max(np.percentile(np.abs(x), 99.9), 1e-6) / 127.0
        w_scale = np.maximum(np.abs(W).max(axis=1), 1e-8) / 127.0
        Wq = np.clip(np.round(W / w_scale[:, None]), -127, 127).astype(np.int8)
        q["layers"].append(dict(Wq=Wq, w_scale=w_scale.astype(np.float32), a_scale=np.float32(a_scale), b=b.astype(np.float32), act=act))
        x = ACTS[act](x @ W.T + b)
    return q


def refit_output(q, actor, calib_obs, ridge=1e-3):
    """Re-solve the last layer on the rounded signals that reach it, then round it again. Its weights are the largest,
    so it amplifies the rounding of every layer before it; a ridge least-squares fit to the float actor's output removes
    much of that. Same file format and same maths on the chip. Needs a tanh or linear output layer."""
    x = ((np.asarray(calib_obs, np.float32) - actor["mean"]) / actor["std"]).astype(np.float32)
    xf = x
    for L, (W, b, act) in zip(q["layers"][:-1], actor["layers"][:-1]):
        xq = np.clip(np.round(x / L["a_scale"]), -127, 127)
        x = ACTS[act](xq @ L["Wq"].T.astype(np.float32) * (L["a_scale"] * L["w_scale"]) + L["b"])
        xf = ACTS[act](xf @ W.T + b)
    L, (W, b, act) = q["layers"][-1], actor["layers"][-1]
    if act not in ("tanh", "none"):
        raise ValueError("refit_output needs a tanh or linear output layer")
    H = np.c_[np.clip(np.round(x / L["a_scale"]), -127, 127) * L["a_scale"], np.ones(len(x))].astype(np.float64)
    z = xf @ W.T + b
    W2, b2 = W.copy(), b.copy()
    reg = np.eye(H.shape[1]) * ridge * len(H)
    reg[-1, -1] = 1e-6                                     # the bias is free to move
    for o in range(W.shape[0]):
        w = (1 - np.tanh(z[:, o]) ** 2) ** 2 + 1e-4 if act == "tanh" else np.ones(len(H))   # saturated outputs hide errors
        w = w / w.mean()
        r = z[:, o] - H @ np.r_[W[o], b[o]]
        d = np.linalg.solve((H * w[:, None]).T @ H + reg, (H * w[:, None]).T @ r)
        W2[o], b2[o] = W[o] + d[:-1], b[o] + d[-1]
    ws = np.maximum(np.abs(W2).max(axis=1), 1e-8) / 127.0
    last = dict(L, Wq=np.clip(np.round(W2 / ws[:, None]), -127, 127).astype(np.int8), w_scale=ws.astype(np.float32), b=b2.astype(np.float32))
    return dict(q, layers=q["layers"][:-1] + [last])


class Int8Actor:
    """Bit-faithful numpy model of policy_step() in the generated header."""
    def __init__(self, q):
        self.q = q

    def __call__(self, obs):
        x = (np.asarray(obs, np.float32) - self.q["mean"]) / self.q["std"]
        for L in self.q["layers"]:
            z = (x / L["a_scale"]).astype(np.float32)
            xq = np.clip(np.sign(z) * np.floor(np.abs(z) + np.float32(0.5)), -127, 127).astype(np.int32)   # C roundf: half away from zero
            acc = xq @ L["Wq"].astype(np.int32).T                         # int32 accumulate
            y = acc.astype(np.float32) * (L["a_scale"] * L["w_scale"]) + L["b"]
            x = ACTS[L["act"]](y).astype(np.float32)
        return x


def cost(actor, extra_macs=0):
    params = sum(W.size + b.size for W, b, _ in actor["layers"])
    macs = sum(W.size for W, _, _ in actor["layers"]) + extra_macs
    flash = sum(W.size + 4 * b.size + 4 * W.shape[0] + 4 for W, b, _ in actor["layers"]) + 8 * actor["mean"].size
    # ESP32-S3 @240 MHz, plain C int8 dot products: ~1 MAC per 2-3 cycles without SIMD intrinsics (conservative)
    us = macs * 2.5 / 240.0
    return dict(params=int(params), flash_kb=round(flash / 1024, 1), macs=int(macs), esp32s3_us=round(us, 1))


def _cf(v):
    """C float literal that is always valid (1 -> 1.0f, 1e-05 -> 1e-05f)."""
    t = f"{float(v):.8g}"
    if not any(ch in t for ch in ".eEn"):
        t += ".0"
    return t + "f"


def _arr(name, a, ctype, fmt):
    flat = a.ravel()
    body = ",".join(fmt(v) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{{body}}};\n"


def write_header(q, path, name="policy", note=""):
    L = q["layers"]
    nin, nout = L[0]["Wq"].shape[1], L[-1]["Wq"].shape[0]
    width = max(max(l["Wq"].shape) for l in L)
    s = [f"// Auto-generated by sim/biped/mcu/export.py. {note}\n// int8 per-channel weights, float scales. obs[{nin}] -> act[{nout}]\n",
         f"#pragma once\n#include <stdint.h>\n#include <math.h>\n#define {name.upper()}_NIN {nin}\n#define {name.upper()}_NOUT {nout}\n",
         _arr(f"{name}_mean", q["mean"], "float", _cf), _arr(f"{name}_std", q["std"], "float", _cf)]
    for i, l in enumerate(L):
        s.append(_arr(f"{name}_W{i}", l["Wq"], "int8_t", lambda v: str(int(v))))
        s.append(_arr(f"{name}_ws{i}", l["w_scale"], "float", _cf))
        s.append(_arr(f"{name}_b{i}", l["b"], "float", _cf))
    s.append(f"""
static inline float {name}_act(float x, int kind){{
  if (kind == 1) return x > 0 ? x : 0;              // relu
  if (kind == 2) return tanhf(x);                   // tanh
  if (kind == 3) return x > 0 ? x : expf(x) - 1.f;  // elu
  return x;
}}
static void {name}_dense(const float* x, int nin, const int8_t* W, const float* ws, const float* b, float as,
                         int nout, int kind, float* y){{
  static int8_t xq[{width}];
  for (int i = 0; i < nin; i++){{ float v = roundf(x[i] / as); xq[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v)); }}
  for (int o = 0; o < nout; o++){{
    int32_t acc = 0; const int8_t* w = W + o * nin;
    for (int i = 0; i < nin; i++) acc += (int32_t)xq[i] * (int32_t)w[i];
    y[o] = {name}_act((float)acc * (as * ws[o]) + b[o], kind == 4 ? 0 : kind);
  }}
  if (kind == 4) for (int g = 0; g < nout; g += 8){{          // SimNorm: softmax over groups of 8 (TD-MPC2 latent)
    float m = y[g]; for (int i = 1; i < 8; i++) if (y[g + i] > m) m = y[g + i];
    float s = 0; for (int i = 0; i < 8; i++){{ y[g + i] = expf(y[g + i] - m); s += y[g + i]; }}
    for (int i = 0; i < 8; i++) y[g + i] /= s;
  }}
}}
// One control step: obs (raw sensor vector, see sim/biped/biped_env.py obs_mode="mcu") -> actions in [-1, 1]
static void {name}_step(const float* obs, float* act){{
  static float a[{width}], c[{width}];
  for (int i = 0; i < {nin}; i++) a[i] = (obs[i] - {name}_mean[i]) / {name}_std[i];
""")
    kinds = {"relu": 1, "tanh": 2, "elu": 3, "none": 0, "simnorm8": 4}
    src, dst = "a", "c"
    for i, l in enumerate(L):
        o, n = l["Wq"].shape
        out = "act" if i == len(L) - 1 else dst
        s.append(f"  {name}_dense({src}, {n}, {name}_W{i}, {name}_ws{i}, {name}_b{i}, {_cf(l['a_scale'])}, {o}, {kinds[l['act']]}, {out});\n")
        src, dst = dst, src
    s.append("}\n")
    Path(path).write_text("".join(s))
    return path


def c_parity(q, path_h, obs_samples, name="policy", gcc="gcc"):
    """Compile a harness with gcc, run it on obs_samples, compare against Int8Actor. Returns max abs difference."""
    obs_samples = np.asarray(obs_samples, np.float32)
    nin = q["layers"][0]["Wq"].shape[1]
    nout = q["layers"][-1]["Wq"].shape[0]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "obs.bin").write_bytes(obs_samples.tobytes())
        (td / "main.c").write_text(f"""#include <stdio.h>
#include "{Path(path_h).resolve().as_posix()}"
int main(void){{ FILE* f = fopen("obs.bin", "rb"); FILE* g = fopen("act.bin", "wb"); float o[{nin}], a[{nout}];
  while (fread(o, sizeof(float), {nin}, f) == {nin}){{ {name}_step(o, a); fwrite(a, sizeof(float), {nout}, g); }}
  fclose(f); fclose(g); return 0; }}
""")
        exe = td / "t.exe"
        subprocess.run([gcc, "-O2", "-std=c99", str(td / "main.c"), "-o", str(exe), "-lm"], check=True, capture_output=True)
        subprocess.run([str(exe)], cwd=td, check=True)
        c_out = np.frombuffer((td / "act.bin").read_bytes(), np.float32).reshape(-1, nout)
    py_out = np.stack([Int8Actor(q)(o) for o in obs_samples])
    return float(np.abs(c_out - py_out).max())


def write_brain(q, path, name="", grid=False, arena=False, arena8=False, cam_edge=False, wide=False, ball=False):
    """Write the quantized actor as a .gmb brain file that firmware/gazemate_walker/brain.h loads at runtime (upload it
    from the robot's page, no reflashing). Same numbers as write_header, binary instead of C source."""
    import struct
    kinds = {"relu": 1, "tanh": 2, "elu": 3, "none": 0}
    L = q["layers"]
    if any(l["act"] not in kinds for l in L):
        raise ValueError("brain files support relu/tanh/elu/none layers only")
    nin, nout = L[0]["Wq"].shape[1], L[-1]["Wq"].shape[0]
    flags = (1 if grid else 0) | (2 if arena or arena8 else 0) | (4 if arena8 else 0) | (8 if cam_edge else 0) | (16 if wide else 0) | (32 if ball else 0)
    b = bytearray(b"GMB1" + struct.pack("<4H", nin, nout, len(L), flags) + name.encode()[:32].ljust(32, b"\0"))
    b += np.asarray(q["mean"], "<f4").tobytes() + np.asarray(q["std"], "<f4").tobytes()
    for l in L:
        o, n = l["Wq"].shape
        b += struct.pack("<2HBBf", n, o, kinds[l["act"]], 0, float(l["a_scale"]))
        b += np.asarray(l["Wq"], np.int8).tobytes() + np.asarray(l["w_scale"], "<f4").tobytes() + np.asarray(l["b"], "<f4").tobytes()
    Path(path).write_bytes(bytes(b))
    return path


def read_brain(path):
    """Parse a .gmb file back into the quantized-actor dict (used by the tests and the converters)."""
    import struct
    d = Path(path).read_bytes()
    assert d[:4] == b"GMB1", "not a GMB1 brain"
    nin, nout, nl, flags = struct.unpack_from("<4H", d, 4)
    name = d[12:44].rstrip(b"\0").decode()
    p = 44
    mean = np.frombuffer(d, "<f4", nin, p); p += 4 * nin
    std = np.frombuffer(d, "<f4", nin, p); p += 4 * nin
    inv = {1: "relu", 2: "tanh", 3: "elu", 0: "none"}
    layers = []
    for _ in range(nl):
        n, o, k, _pad, a = struct.unpack_from("<2HBBf", d, p); p += 10
        W = np.frombuffer(d, np.int8, n * o, p).reshape(o, n); p += n * o
        ws = np.frombuffer(d, "<f4", o, p); p += 4 * o
        bb = np.frombuffer(d, "<f4", o, p); p += 4 * o
        layers.append(dict(Wq=W, w_scale=ws, a_scale=np.float32(a), b=bb, act=inv[k]))
    assert p == len(d), "trailing bytes"
    return dict(mean=mean, std=std, layers=layers, name=name, grid=bool(flags & 1), arena=bool(flags & 2),
                arena8=bool(flags & 4), cam_edge=bool(flags & 8), wide=bool(flags & 16), ball=bool(flags & 32))
