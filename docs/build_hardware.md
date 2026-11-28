# Build guide: hardware

About 2–3 hours, with no soldering if your ESP32-CAM came with header pins. Follow along in the
interactive 3D drawing: open [`docs/blueprint/index.html`](blueprint/index.html) in a browser and press
**Assembly guide**. It shows the same 13 steps with the parts highlighted. Item numbers (①, ②…)
match the parts list on that page.

## What you need
- The parts in [hardware.md](hardware.md#purchase-list) (≈ ₹1,900–2,200)
- A small Phillips screwdriver, hot-glue gun or double-sided foam tape, scissors
- A 10 × 8 cm piece of MDF, or 3 layers of corrugated cardboard
- A laptop with the Arduino IDE (see [build_software.md](build_software.md#1-flash-the-firmware))

## Pin map (keep this open)

| From | To | Wire |
|---|---|---|
| ESP32 `GPIO14` | pan servo signal | orange |
| ESP32 `GPIO15` | tilt servo signal | orange |
| ESP32 `GPIO13` | 1 kΩ → 2N2222 **base** | any |
| terminal **+** (5 V 3 A) | both servo reds, laser +, capacitor + | red |
| terminal **−** | both servo browns, 2N2222 **emitter**, capacitor − (stripe), **ESP32 GND** | brown/black |
| 2N2222 **collector** | laser − | black |
| 5 V 1 A adapter | ESP32 `5V` and `GND` | red/black |
| CP2102 TX / RX / GND / 5V | ESP32 `U0R` / `U0T` / `GND` / `5V` | flashing only |

**The two rules that prevent 90% of failures:**
1. **Servos never run from the ESP32's 5V pin.** They have their own 3 A supply.
2. **All grounds are connected.** ESP32 GND must go to the servo supply's −, or the servo signal has no reference and the servos twitch at random.

## Steps

1. **Make the base.** Cut a 10 × 8 cm base and mark the centre. Heavier is better, because a light base tips when the head pans fast.
2. **Centre the servos, then fit the pan servo.** Before fitting any horn, set both servos to 90°. The easiest way is to flash the firmware first (step 12): it moves both servos to 90 at boot. Then fix the pan servo upright with its shaft on the centre mark (M2 screws through the tabs, or hot glue).
3. **Pan bracket on the horn.** Press the cross horn onto the pan shaft with the U-bracket facing straight forward, then fit the horn screw. If it's a few degrees off, lift the horn and re-seat it one spline over. Fix it mechanically, not in software.
4. **Tilt servo into the bracket.** Shaft to one side, screws through the tabs, cable routed down toward the base.
5. **Camera mount plate.** Attach it to the tilt horn so the plate is vertical at 90°. Swing it by hand from 30° to 150°: it must not touch the bracket anywhere in that range (the firmware clamps to that range).
6. **ESP32-CAM on the plate.** Use foam tape, lens forward, antenna end away from metal. Leave the camera ribbon loose, without sharp folds.
7. **Laser above the lens.** Tape the 1 mW module on top of the plate, parallel to the lens. Rough alignment is enough, because the offset is calibrated in software.
8. **Terminal, capacitor, transistor.** Fix the DC screw terminal at the back right. Put the 1000 µF capacitor across + and −, **stripe to −** (it is polarised, and reversed it can burst). For the 2N2222 (TO-92 package), with the flat face toward you the legs are **E B C** from left to right.
9. **Signal wiring.** GPIO14 → pan orange, GPIO15 → tilt orange, GPIO13 → 1 kΩ → transistor base.
10. **Power and ground wiring.** Servo reds and laser + go to terminal +. Servo browns, the emitter and **ESP32 GND** go to terminal −. Laser − goes to the collector. Tug-test every jumper, because loose Dupont jumpers cause most intermittent faults.
11. **Supplies.** The 5 V 3 A adapter goes into the screw terminal. The kit's 5 V 1 A adapter goes to the ESP32 `5V`/`GND` pins.
12. **Flash the firmware.** Wire the CP2102 (TX→U0R, RX→U0T, GND, 5V) and jumper **IO0 → GND**. Press reset, then upload (see [build_software.md](build_software.md#1-flash-the-firmware)). Remove the IO0 jumper, press reset, and read the IP in the serial monitor at 115200. Then unplug the programmer.
13. **Power-up test**, in this order:
    1. Open `http://<ip>/` on your phone. You should see live video, and both sliders should move the head smoothly.
    2. Move both sliders fast while watching the video. The stream must not freeze or reset. If it does, see troubleshooting below.
    3. Test the laser **pointed at the desk**: `http://<ip>/servo?pan=90&tilt=70&laser=1`. The dot turns on, then turns off by itself after 2 s.
    4. Find the tilt value where the head looks level, and set `LASER_TILT_LIMIT` in the firmware so the laser is refused above desk level. Check which direction is "up" on your build and flip the comparison if needed. Re-flash.
    5. Run system identification from the laptop: `python sim2real/calibrate.py --robot http://<ip>`.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Stream freezes or the board reboots when servos move | servo current on the ESP32 supply (brown-out) | separate 3 A supply, capacitor fitted, thick short power leads |
| Servos twitch or jitter at rest | no common ground, or a noisy supply | ESP32 GND → terminal −; check the capacitor |
| `Camera init failed` on serial | ribbon not seated, or not enough power | reseat the ribbon (latch up, insert, latch down); use the 1 A adapter, not USB |
| Upload fails with `Failed to connect` | not in flash mode | IO0 → GND **while** pressing reset; swap TX/RX if still failing |
| Board won't boot after adding something | a strapping pin (GPIO 0/2/12) is pulled at boot | keep GPIO12 free; nothing on GPIO 0/2 |
| Head points a few degrees off-centre at 90° | horn seated one spline off | re-seat the horn (step 3) |
| Laser won't turn on | interlock (tilt above `LASER_TILT_LIMIT`) or timeout | point lower; resend the command every < 2 s |
| Very slow stream | weak Wi-Fi | move closer to the router; the antenna end must be clear of metal |

## Next hardware upgrades (all optional, all cheap)
- **MG90S metal-gear servos** (~₹350 a pair): less backlash, so finer pointing.
- **USB power bank** (5 V 2 A+) to run without a cable. Pick one that doesn't auto-sleep at low load.
- A **wider-FOV OV2640 lens** (~₹150): fewer search moves.
