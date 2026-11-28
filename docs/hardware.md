# Hardware

## Purchase list

| Item | Qty | Purpose | Approx. ₹ |
|---|---|---|---|
| Electrobot **EB-KIT-085** ESP32-CAM Pan-Tilt kit | 1 | ESP32-CAM (OV2640), CP2102 programmer, 2× SG90, bracket, 5V/1A adapter, DC screw terminal, jumpers | 1,446 |
| Regulated **5V 3A** adapter | 1 | Separate servo supply | 250–400 |
| **1000 µF 10V** electrolytic capacitor | 1 | Absorb servo current spikes | 10–30 |
| Jumper wire pack (M-F + F-F, 20 each) | 1 | The kit has only 3 jumpers | 60–100 |
| **1 mW (class 2) 650 nm laser dot module**, 5 V | 1 | v1.1 pointer for the find-and-point task | 60–100 |
| 2N2222 (PN2222A) NPN transistor + 1 kΩ resistor | 1 each | Switch the laser from GPIO13 | ~10 |
| *(optional)* 2× MG90S metal-gear servos | 2 | Less jitter/backlash than SG90 | ~350 |
| *(optional)* mini breadboard (170 pt) | 1 | Neater power distribution | ~60 |
| ~~0.96" I2C OLED~~ | – | Skipped: no safe free GPIO once the laser uses GPIO13. Use the browser face (`face/`) | – |

**Core total (v1.1): ~₹1,900–2,200.** No 3D printer, Pi, battery, mic or speaker needed.
Step-by-step assembly: [build_hardware.md](build_hardware.md). Interactive 3D drawing: [blueprint/index.html](blueprint/index.html).

### Before ordering — ask the seller
> Does EB-KIT-085 come with pre-soldered header pins on the ESP32-CAM? Can every connection be made with the supplied jumpers, without soldering?

If soldering is needed, use a college lab or local repair shop.

### Tools
Small screwdriver, scissors, cardboard/foam board, glue, paint/stickers for the body.

## Power design (the #1 failure point)

The ESP32-CAM browns out (resets) when servos move while the camera streams. So:

```
 5V/1A adapter ──► ESP32-CAM 5V            (logic + camera)
 5V/3A adapter ──► servo red wires (+)     (motors only)
                    │
               1000µF cap across servo + and −  (observe polarity: stripe = −)
 ALL grounds tied together (ESP32 GND, both adapters' −, servo browns)
 Positive rails stay SEPARATE.
```

## Wiring (AI-Thinker ESP32-CAM)

| Signal | ESP32-CAM pin | Notes |
|---|---|---|
| Pan servo signal (orange) | **GPIO 14** | |
| Tilt servo signal (orange) | **GPIO 15** | |
| 5V in | 5V | from 1A adapter |
| GND | GND | common ground |
| Programmer TX → | U0R (GPIO 3) | flashing only |
| Programmer RX ← | U0T (GPIO 1) | flashing only |
| Flash mode | IO0 → GND | only while uploading |
| Laser switch | **GPIO 13** → 1 kΩ → 2N2222 base | collector → laser −, emitter → GND, laser + → servo 5 V rail |

GPIO 13/14/15 are shared with the SD-card slot, so don't use an SD card. GPIO 12 is a boot
strapping pin (the board won't boot if it is pulled high), and GPIO 0/2 affect flashing (usable only with care), so
**no comfortable free pins remain**. This is why the OLED was dropped.

## Body
Cardboard/foam board. Keep the head light, don't block the servo range, leave airflow around the ESP32 (it gets warm when streaming).

## Known limitations (accepted)
Two joints only · no depth · laptop does audio · SG90 jitter · ESP32-CAM ≈ 10–20 fps with 100–300 ms Wi-Fi latency (**model this delay in sim**) · wall-powered · fixed base.
