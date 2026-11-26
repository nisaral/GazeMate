# Hardware

## Purchase list

| Item | Qty | Purpose | Approx. ₹ |
|---|---|---|---|
| Electrobot **EB-KIT-085** ESP32-CAM Pan-Tilt kit | 1 | ESP32-CAM (OV2640), CP2102 programmer, 2× SG90, bracket, 5V/1A adapter, DC screw terminal, jumpers | 1,446 |
| Regulated **5V 3A** adapter | 1 | Separate servo supply | 250–400 |
| **1000 µF 10V** electrolytic capacitor | 1 | Absorb servo current spikes | 10–30 |
| *(optional)* 2× MG90S metal-gear servos | 2 | Less jitter/backlash than SG90 | ~350 |
| *(optional)* 0.96" I2C OLED | 1 | Face (or show face on laptop screen) | ~180 |

**Core total: ~₹1,750–2,100.** No 3D printer, Pi, battery, mic or speaker needed.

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

GPIO 14/15 are shared with the SD-card slot — don't use an SD card.

## Body
Cardboard/foam board. Keep the head light, don't block the servo range, leave airflow around the ESP32 (it gets warm when streaming).

## Known limitations (accepted)
Two joints only · no depth · laptop does audio · SG90 jitter · ESP32-CAM ≈ 10–20 fps with 100–300 ms Wi-Fi latency (**model this delay in sim**) · wall-powered · fixed base.
