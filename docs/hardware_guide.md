# Hardware guide: buy, check, wire, build (no soldering)

The strict version. Follow it exactly and you need **no soldering iron, no wire stripping and no cutting of cables**.
Everything plugs together with jumper wires, screw terminals and a breadboard.

Budget: **₹1,250–1,850**. Build time: one afternoon for the electronics, one for the frame.

---

## 1. Rules (don't skip)

| # | Rule | Why |
|---|---|---|
| 1 | Buy only listings that say **"soldered"**, **"with headers soldered"** or **"pre-soldered pins"** | loose pins in the bag mean soldering |
| 2 | The power supply must be **5 V, 2 A or more** | 4–6 servos pull current spikes; 1 A adapters reset the ESP32 |
| 3 | Buy **all servos from one seller, in one order** | same batch = same behaviour = easier calibration |
| 4 | Servo power goes to the **PCA9685's V+ terminal**, never through the ESP32 | the ESP32's regulator can't supply servos |
| 5 | **Every GND is connected** to every other GND | without a shared ground, servos twitch at random |
| 6 | Never connect USB **and** the 5 V adapter at the same time with servos plugged in | two supplies fighting can damage the board |

If a part arrives **unsoldered** anyway: take it, with its header pins, to any mobile-repair or electronics shop.
Soldering header pins takes them 5 minutes; expect **₹30–100 per board**. Say: *"please solder these header pins
straight, pins facing down."*

---

## 2. Shopping list

### Required (both robots)

| # | Part | Qty | ₹ (approx.) | Search for | Reject listings that |
|---|---|---|---|---|---|
| 1 | ESP32-CAM + programmer board | 1 | 450 | `ESP32-CAM with ESP32-CAM-MB USB programmer` | don't include the MB (USB) board, or say "OV7670" |
| 2 | SG90 micro servo, 9 g | 4 (v3.1) or 6 (Biped+), **+1 spare** | 60–75 each | `SG90 9g micro servo` (packs of 5 are cheaper) | say "MG90S" (heavier, different) or "360°/continuous" |
| 3 | PCA9685 16-channel servo driver (**skip it on MK 3.1**: see "Without the PCA9685" in section 4) | 1 | 250 | `PCA9685 16 channel servo driver soldered` | say "unsoldered" or show loose pins |
| 4 | MPU6050 IMU (GY-521) | 1 | 130 | `GY-521 MPU6050 soldered pins` | say "MPU9250" or ship with loose pins |
| 5 | VL53L0X distance sensor (GY-530) | 1 | 200 | `VL53L0X ToF sensor module soldered` | say "VL53L1X" (different library) or "HC-SR04" (ultrasonic) |
| 6 | Mini breadboard, 170 points | 1 | 40 | `170 point mini breadboard` | — |
| 7 | Jumper wires, 20 cm | 40 F-F, 40 M-F, 20 M-M | 80 | `jumper wire 40 pin female female 20cm` etc. | are shorter than 10 cm |
| 8 | 1000 µF electrolytic capacitor, **16 V** | 2 | 30 | `1000uF 16V electrolytic capacitor` | are rated under 10 V |
| 9 | DC barrel jack to screw terminal adapter (female, 5.5 × 2.1 mm) | 1 | 30 | `DC female jack screw terminal adapter 5.5 x 2.1` | are "male" |
| 10 | 5 V 2 A adapter with 5.5 × 2.1 mm barrel plug | 1 | 150 (₹0 if you have one) | `5V 2A DC adapter 5.5mm` | are 1 A, 9 V or 12 V |
| 11 | Micro-USB data cable | 1 | 0–80 | (any phone cable that carries data) | are charge-only |

### Frame (pick one)

| Option | ₹ | What |
|---|---|---|
| **A. Foam board** | 60 | 5 mm foam board (A4), ice-cream sticks, hot-glue sticks, one rubber eraser |
| **B. 3D printed** | 60–90 of PLA, or 250–400 at a print shop | files in [`cad/stl/`](../cad/stl/) |

### Task props (for dock, push, follow, dodge)

| Prop | Size | Colour |
|---|---|---|
| Dock pad | 9 × 9 cm paper or card square | **green** |
| Box to push / find | about 4.5 cm cube (matchbox-sized carton), about 20 g | **red** |
| Ball to follow / dodge / find | about 5 cm | **orange** |
| Line to follow | a strip of 19 mm insulating tape, about 1 m | **blue** |

The camera learns your exact shades: robot page → **Camera** → put the object in the middle → **Learn**.

### Tools

| Tool | ₹ | Needed for |
|---|---|---|
| Small Phillips screwdriver | 0–60 | servo horns, screw terminals |
| Hot glue gun | 150–250 (if you don't own one) | foam frame |
| Cutter / blade and a steel ruler | 0–60 | foam board |
| Zip ties, double-sided foam tape | 40 | holding boards and wires |

### Totals

| Case | ₹ |
|---|---|
| Have the Electrobot kit (ESP32-CAM, 2 SG90, programmer) and a 5 V 2 A adapter | **≈1,250** |
| Buying everything, v3.1 | **≈1,700** |
| Buying everything, v3.1 without the PCA9685 (section 4) | **≈1,450** |
| Buying everything, Biped+ | **≈1,850** |

Not needed now: VL53L5CX 8×8 sensor (₹800–1,300). The robot works without it.

Optional later: an **OV2640 camera with a 160° lens** (24-pin, about ₹850), for following and dodging a ball. Search
`OV2640 160 degree 24 pin`. Reject "night vision" / "850nm" versions: they let infrared in and the colours wash out. After
fitting it, press **Camera → Wide lens** on the robot's page; it needs a brain trained for that lens:
[`taskbc8ws_beam.gmb`](brains/taskbc8ws_beam.gmb) (small and fast, best score), or [`taskbc8wb_beam.gmb`](brains/taskbc8wb_beam.gmb) if dodging a
rolling ball matters most (needs firmware 3.5). Simulation only so far.

---

## 3. When the parts arrive: check them

| Check | How | If it fails |
|---|---|---|
| Header pins are soldered | pins don't wiggle; shiny solder blobs on the back | shop solders them (see Rules) |
| ESP32-CAM works | plug it into the MB board, USB to laptop; a red LED lights and Windows sees a COM port | try another cable (data, not charge-only) |
| Adapter is 5 V 2 A | read the label | replace it |
| Every servo moves | done later in calibration; for now, turn each horn gently by hand: smooth, no grinding | use the spare |
| Capacitors are 1000 µF ≥ 10 V | read the can; note which leg is under the **stripe** (that's −) | — |

---

## 4. Wiring (all plug-in)

### Pin map

| From | Wire | To |
|---|---|---|
| Adapter → barrel-jack terminal **+** | M-M | breadboard **5V rail** (red) |
| Barrel-jack terminal **−** | M-M | breadboard **GND rail** (blue) |
| 5V rail | M-M | PCA9685 screw terminal **V+** |
| GND rail | M-M | PCA9685 screw terminal **GND** |
| 5V rail | M-F | ESP32-CAM **5V** |
| GND rail | M-F | ESP32-CAM **GND** |
| ESP32-CAM **3V3** | F-M | breadboard **3V3 row** (a free row) |
| ESP32-CAM **IO15** | F-M | breadboard **SDA row** |
| ESP32-CAM **IO14** | F-M | breadboard **SCL row** |
| 3V3 row | M-F ×3 | PCA9685 **VCC**, MPU6050 **VCC**, VL53L0X **VIN** |
| GND rail | M-F ×3 | PCA9685 **GND**, MPU6050 **GND**, VL53L0X **GND** |
| SDA row | M-F ×3 | PCA9685 **SDA**, MPU6050 **SDA**, VL53L0X **SDA** |
| SCL row | M-F ×3 | PCA9685 **SCL**, MPU6050 **SCL**, VL53L0X **SCL** |
| Capacitor 1 and 2 | legs straight into the breadboard | across 5V rail and GND rail, **stripe leg on GND** |

### Servos (plug straight onto the PCA9685, brown wire = GND side)

| PCA9685 channel | Servo |
|---|---|
| 0 | left hip |
| 1 | right hip |
| 2 | left ankle |
| 3 | right ankle |
| 4 | left knee (Biped+ only) |
| 5 | right knee (Biped+ only) |

I²C addresses (no setting needed): PCA9685 `0x40`, MPU6050 `0x68`, VL53L0X `0x29`.

### Without the PCA9685 (MK 3.1 only, saves about ₹250)

The ESP32-CAM has exactly four spare pins, enough for the four MK 3.1 servos (Biped+ needs six, so it keeps the board).
Flash **MK 3.1, no PCA9685** from the browser flasher, then wire each servo with three jumpers instead of plugging it
into the board:

| Servo | Orange (signal) | Red | Brown |
|---|---|---|---|
| left hip | ESP32-CAM **IO12** | 5V rail | GND rail |
| right hip | ESP32-CAM **IO13** | 5V rail | GND rail |
| left ankle | ESP32-CAM **IO2** | 5V rail | GND rail |
| right ankle | ESP32-CAM **IO4** | 5V rail | GND rail |

Skip the PCA9685 rows in the pin map above; the MPU6050 and VL53L0X wiring is unchanged. Keep both capacitors: the
servos now draw straight from the breadboard rails. IO4 also drives the white flash LED, which glows faintly while the
servos run (a piece of tape hides it). Built and compile-checked, not yet tried on a real robot.

**Before you plug in the adapter**, check three things: capacitor stripe on GND, no wire from the 5V rail to any
3V3 pin, and every GND connected.

---

## 5. Build order

| Step | Do | Guide |
|---|---|---|
| 1 | Flash the firmware from the browser: ESP32-CAM on its MB board, USB to a computer, Chrome or Edge, no servos plugged in | **[nisaral.github.io/GazeMate/flash](https://nisaral.github.io/GazeMate/flash/)** (no Arduino IDE needed) |
| 2 | Build the frame: hip box, feet, legs, deck, head, sensor mount | foam: [build_walker.md §4](build_walker.md#4-build-steps) · printed: [cad/README.md](../cad/README.md) |
| 3 | Fix the boards on the deck with double-sided tape; MPU6050 arrows pointing forward | — |
| 4 | Take the ESP32-CAM off the MB board and mount it on the head | — |
| 5 | Wire everything as in §4, servos last | — |
| 6 | Power on with the adapter. On your phone, join the Wi-Fi **GazeMate-XXXX** (password **gazemate**); the setup page opens. **Setup → Change Wi-Fi**: pick your Wi-Fi. Then open **http://gazemate.local** | no code edits, no passwords in files |
| 7 | **Setup → Self-test**: every line must be ✅. Each ❌ shows the fix | — |
| 8 | **Setup → Calibration wizard**: one servo at a time, then tighten the horns | — |
| 9 | First walk: in the air, then on the floor, then on a desk | [build_walker.md §7](build_walker.md#7-first-walk-safely) |
| 10 | Optional: **Record → Twin test** (22 s, weigh the robot first), download, run `python sim/biped/twin_fit.py file.json`. Training then matches your robot | — |
| 11 | **Brain → Catalogue → Install** a trained brain (walking, or a task brain for dock / push / follow / find / tape) | over Wi-Fi |
| 12 | Biped+ only: add the knee servos, then on the flash page pick **Biped+** (or Setup → Firmware update with `gazemate_plus_update.bin`) | [build_biped_plus.md](build_biped_plus.md) |

Later updates go over Wi-Fi: **Setup → Firmware update** with the `…_update.bin` from the flash page. USB is only needed once.

---

## 6. If something goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| ESP32 resets when legs move | weak adapter or missing capacitor | 5 V 2 A adapter; both capacitors in |
| Servos twitch randomly | grounds not shared | connect every GND to the GND rail |
| No COM port on the laptop | charge-only cable or missing driver | data cable; install the CH340 driver (MB board) |
| Web page says distance 200 cm always | VL53L0X not wired or aimed up | check SDA/SCL/VIN; aim 45° down |
| One servo doesn't move | wrong channel or reversed plug | brown wire to the board's edge (GND) |
| Robot drifts to one side | trims off | recalibrate (§5 step 7) |
