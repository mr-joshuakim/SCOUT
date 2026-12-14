# SCOUT: Edge-AI Selective Triggering for Humane TNR Cat Traps

SCOUT is a low-cost add-on for humane box traps used in Trap-Neuter-Return (TNR) programs. A small camera board (ESP32-S3 + OV3660) runs a compressed image classifier **on the device itself** to tell cats apart from non-target animals such as raccoons, opossums, and skunks, so the trap acts only when a cat is confidently detected.

*Mobile and Ubiquitous Computing (MUC) final project, Georgia Institute of Technology, Fall 2026.*
**Team SCOUT:** Gavin Chan, Joshua Kim, Ryanh Tran, Tiffany Jia

---

## How it works

```
Camera photo → 96×96 grayscale → int8 MobileNetV2 (630 KB, on the ESP32-S3) → cat score (0–1)
                                                                                    │
                                          5 frames, ≥3 must agree ◄────────────────┘
                                                    │
                     ┌──────────────────────────────┼──────────────────────────────┐
                  TRIGGER                      UNCERTAIN                         HOLD
               (cat: close)          (keep open; volunteer reviews     (non-cat: keep open,
                                       on the live dashboard)             speaker deterrent)
```

| Setting | Value |
|---|---|
| Model | MobileNetV2 (width α = 0.35), ImageNet-pretrained, fine-tuned |
| Input | 96 × 96 grayscale (works with IR night images) |
| Classes | `cat`, `non_target`, `empty` |
| Format | Full-integer int8 TensorFlow Lite, 630 KB |
| On-device runtime | TensorFlow Lite Micro (`esp-tflite-micro` with ESP-NN), ESP-IDF |
| Thresholds | `T_HIGH = 0.352` (TRIGGER vote), `T_LOW = 0.031` (HOLD vote), chosen on a held-out tune split |
| Decision | 5-frame burst; a decision needs ≥ 3 matching votes, otherwise UNCERTAIN |

## Results (final model, v5)

All results are on images the model never trained on. "Cats caught" is cat recall when only 5% of raccoons, opossums, and skunks are allowed through.

| Test set | v3 | v4 | **v5** |
|---|---|---|---|
| New camera sites (LILA test) | 15% | 7% | **77%** |
| Caltech Camera Traps test | 50% | 54% | **54%** |
| iNaturalist test | 4% | 32% | **47%** |

- **Kaggle cat photos (1,188 cats, never trained on):** 83% triggered; only 5 rejected outright.
- **Backyard Wyze clips (offline replay):** 14 of 26 cat clips triggered vs 5 of 20 raccoon/opossum clips.
- **In-trap photos (small test, n = 20):** 5 of 5 cats triggered, but 4 of 10 raccoons/opossums also triggered. Inside a real trap is still the hardest case (see Limitations).

## Repository layout

```
SCOUT/
├── notebooks/      Google Colab notebooks: data prep (v3), resplit, training/export (v2–v5)
├── model_v5/       Final model: scout_int8.tflite, scout_model_spec.json, reference_images/
├── firmware/       ESP-IDF project for the ESP32-S3 (camera, inference, 5-frame voting)
└── tools/          Desktop scripts: test the model on images/videos, parse board logs
```

## Quick start

### 1. Test the model on your computer (no board needed)
```bash
pip install ai-edge-litert pillow opencv-python numpy
cd model_v5

# Check the model file (compares against the scores saved from Colab)
python ../tools/test_model_pc.py --model scout_int8.tflite --spec scout_model_spec.json --selftest reference_images

# Score your own photos: put them in folders named cat/, raccoon/, opossum/, empty/ ...
python ../tools/test_model_pc.py --model scout_int8.tflite --spec scout_model_spec.json path/to/photos/

# Videos: --track crops around the moving animal
python ../tools/test_model_pc.py --model scout_int8.tflite --spec scout_model_spec.json --track path/to/videos/
```
Results (CSV and contact sheets of exactly what the model saw) are written to `scout_pc_results/`.

### 2. Run it on the ESP32-S3
Requires [ESP-IDF 5.x](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/).
```bash
cd firmware/scout_esp32
python tools/make_ref_header.py ../../model_v5/reference_images   # builds the boot self-test
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash monitor
```
At boot the board runs a self-test on the reference images, then prints a score for every frame and a `>>> DECISION: TRIGGER / UNCERTAIN / HOLD` line every 5 frames. Press **BOOT** to dump the current 96×96 frame over serial (`tools/frames_to_png.py` converts dumps to images). Camera pins and thresholds are set in `main/camera_pins.h` and `main/scout_config.h`.

### 3. Retrain the model
Open `notebooks/scout_02_train_export_v5.ipynb` in Google Colab with a **T4 GPU** and run all cells. It downloads and crops the extra data, trains, exports the int8 model and `model_data.h`, picks thresholds, and compares against older versions. The first run takes about 2 hours; downloads are cached to Google Drive. It expects the Caltech crops from `scout_01_data_prep_v3.ipynb` / `scout_01b_resplit_v3.ipynb`.

## Data

Datasets are **not** included in this repository. Sources:

| Source | Used for | Notes |
|---|---|---|
| [Caltech Camera Traps (CCT20)](https://lila.science/datasets/caltech-camera-traps) | Train / val / tune / test | Split by camera location |
| [LILA BC camera-trap datasets](https://lila.science/) | Train / val / tune / test | Many datasets; split by camera site; Caltech excluded |
| [iNaturalist](https://www.inaturalist.org/) | Train / val / tune / test | CC0 / CC-BY / CC-BY-NC photos only; split by photographer; credits saved by the notebook |
| Kaggle cat images | Test only | 1,188 labeled cats |
| Backyard Wyze clips (team-recorded) | Test only | 46 clips: 26 cat, 20 raccoon/opossum |

Animals were cropped with [MegaDetector](https://github.com/agentmorris/MegaDetector) (MDv5a) and resized to 96 × 96 grayscale (~36,000 training crops).

## Limitations

- Below the original target of ≥ 90% cat recall at ≤ 5% non-target false triggers.
- Training data comes from trail cameras; photos from inside a trap look different, and the threshold needs re-tuning on in-trap images.
- The LILA test uses new camera *sites*, but from datasets also used in training.
- In the backyard clips, time of day and species overlap (most cat clips are daytime, most raccoon/opossum clips are at night).
- Prototype hardware is not weatherproofed.

## Acknowledgments

Datasets from Caltech Camera Traps, LILA BC, iNaturalist contributors, and Kaggle. MegaDetector by the AI for Earth / MegaDetector team. Firmware built on Espressif's ESP-IDF, `esp32-camera`, and `esp-tflite-micro`.

<!-- If required by the course AI policy, add a short statement here describing how AI tools were used. -->
