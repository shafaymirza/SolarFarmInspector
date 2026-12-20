# Solar Farm Inspector

Drone video in, maintenance plan out. Solar Farm Inspector finds defects on solar panels in RGB and thermal drone footage, assigns every defect to the panel it sits on, scores each panel's health, and turns the result into kilowatts and dollars lost so a site manager knows what to fix first.

![demo](assets/demo.gif)

Full 1080p demo video and model weights: [v1.0 release](https://github.com/shafaymirza/SolarFarmInspector/releases/tag/v1.0)

| Live HUD | Thermal | Summary |
|---|---|---|
| ![rgb](assets/frame_0.jpg) | ![thermal](assets/frame_1.jpg) | ![summary](assets/summary_card.png) |

Demo run totals (4 short clips, default assumptions): 397 panel units (a unit is a module or a whole row, whichever the model outlines), 81 reported defects, 48.9 kW lost, about $7,060 a year. These are model outputs, not verified faults. The demo GIF and release video were made before panel counting was fixed, so they show a higher panel count.

## What it does

- **Panel segmentation** with a fine-tuned YOLO11s-seg model, so each defect is attached to a physical panel, not just a box in the frame.
- **Defect detection** with two fine-tuned YOLO11m models:
  - thermal IR: hotspot, cell fault, bypass diode fault, string fault
  - RGB: soiling, bird droppings, physical damage, snow cover, electrical damage
- **Counted once.** Camera motion is estimated with optical flow and every detection is warped into a ground frame before ByteTrack sees it, so static panels stay still for the Kalman filter. Defects need several confirmed hits, and their class and panel are decided by confidence-weighted voting. The aim is that a defect seen for 200 frames is still one defect. Panels are identified by the ground they stand on, so a row outlined whole in one frame and in parts in the next stays one panel unit. Counts are estimates: they have not been checked against a full hand count.
- **Panel health and severity.** Every panel gets a 0 to 100 health score and a status of OK, warning or critical.
- **Business output.** Energy and money lost per defect from assumptions you set in YAML, a prioritised maintenance list, and a site map of every fault.
- **Deliverables per run:** annotated video with a live HUD, a raw copy for before/after, a summary card, CSV and JSON defect logs, a maintenance CSV, site map PNGs, and a one-page HTML report.

## How it works

```mermaid
flowchart LR
    V[Drone video] --> P1
    subgraph P1[Pass 1: inference, cached]
        F[Frames] --> CM[Camera motion<br/>LK flow + affine]
        F --> SEG[YOLO11s-seg<br/>panels]
        F --> DET[YOLO11m<br/>RGB or thermal defects]
    end
    P1 --> C[(pickle cache)]
    C --> P2
    subgraph P2[Pass 2: analytics + render]
        W[Warp to ground frame] --> BT[ByteTrack<br/>panels + defects]
        BT --> VOTE[Class and panel voting<br/>min hits]
        VOTE --> H[Health score<br/>severity]
        H --> L[kW and $ lost]
    end
    P2 --> HUD[Annotated video + HUD]
    P2 --> R[CSV / JSON log<br/>maintenance list<br/>site map<br/>HTML report]
```

Pass 1 is the slow part (two models per frame). Its output is cached, so tuning tracking, thresholds, economics or the HUD only needs pass 2: `--render-only`.

## Site map and report

Each run also writes a site map (panels coloured by health, defects as dots) and a one-page HTML report with the maintenance list.

![site map](assets/site_map.png)

## Model results

All three models were fine-tuned on Kaggle (2x T4). Numbers are from `model.val()` on the held-out splits after training. Test images were never used for training or model selection, and near-duplicates across splits were removed with a perceptual hash.

| Model | Classes | Train imgs | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 | Train time |
|---|---|---:|---:|---:|---:|---:|---:|
| Thermal defects, YOLO11m @800 | 4 | 5,225 | 0.642 | 0.397 | 0.526 | 0.283 | 2.5 h |
| RGB defects, YOLO11m @640 | 5 | 5,336 | 0.478 | 0.291 | 0.421 | 0.246 | 1.9 h |
| Panel segmentation, YOLO11s-seg @768 (mask) | 1 | 646 | 0.641 | 0.508 | 0.967 | 0.752 | 0.4 h |

Per class mAP50 (val / test):

| Thermal | Val | Test | | RGB | Val | Test |
|---|---:|---:|---|---|---:|---:|
| Hotspot | 0.46 | 0.57 | | Soiling | 0.68 | 0.32 |
| Cell fault | 0.64 | 0.65 | | Bird droppings | 0.44 | 0.32 |
| Bypass diode | 0.70 | 0.56 | | Physical damage | 0.56 | 0.56 |
| String fault | 0.78 | 0.33 | | Snow | 0.28 | 0.29 |
| | | | | Electrical damage | 0.43 | 0.62 |

Honest notes:

- In plain terms, on 150 random test images each at the default confidence (0.25), the thermal model found 59% of labelled defects and 68% of its boxes were right. The RGB model found 34%, and 44% of its boxes were right. Treat the output as a shortlist for a person to check, not a final verdict. Reproduce with `tools/check_accuracy.py`.
- On the small-farm clip the RGB model reports physical damage on modules that are only a lighter colour than their neighbours. Those look like false alarms.
- String faults have only 165 training boxes, so their test score swings a lot.
- The RGB set merges several public datasets with different labelling styles (loose vs tight soiling boxes, for example). That caps the RGB numbers more than the model does.
- Panel segmentation scores much lower on val than on test (precision 0.39 on val). The val split mixes sources whose labels do not mark every panel, so correct masks are partly counted as false positives. Treat the true figure as somewhere between the two.

![training curves](assets/training_curves.png)

| Thermal confusion matrix | RGB confusion matrix |
|---|---|
| ![thermal cm](assets/thermal/confusion_matrix_normalized.png) | ![rgb cm](assets/rgb/confusion_matrix_normalized.png) |

## Loss assumptions

Everything lives in [`configs/default.yaml`](configs/default.yaml). Change it to match your site and rerun with `--render-only`.

```
kW lost     = loss_fraction x modules_affected x module_wp / 1000
kWh per day = kW lost x peak_sun_hours x performance_ratio
$ per year  = kWh per day x 365 x tariff
```

Defaults: 550 Wp modules, 26 modules per string, 4.5 peak sun hours, performance ratio 0.8, tariff 0.11 USD/kWh, 30 days until repair.

| Defect | Power loss on affected modules | Modules affected | Severity weight |
|---|---:|---:|---:|
| Hotspot | 8% | 1 | 35 |
| Cell fault | 33% | 1 | 55 |
| Bypass diode | 33% (one substring) | 1 | 60 |
| String fault | 100% | 26 (whole string) | 90 |
| Soiling | 15% | 1 | 20 |
| Bird droppings | 10% | 1 | 25 |
| Physical damage | 25% | 1 | 70 |
| Snow cover | 90% | 1 | 30 |
| Electrical damage | 50% | 1 | 80 |

These are planning numbers drawn from typical PV O&M guidance, not measurements. A site with string-level monitoring should replace them with its own data.

Panel health starts at 100 and drops by the severity weight of each confirmed defect on it, floored at 0. Below 85 is a warning, below 45 is critical.

## Run it

```bash
git clone https://github.com/shafaymirza/SolarFarmInspector
cd SolarFarmInspector
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
# download the three .pt files from the v1.0 release into weights/
```

```bash
# RGB drone video
solar-inspect run flight.mp4 --mode rgb --name block_a --title "Block A, north" --out runs/site1

# thermal drone video
solar-inspect run flight_ir.mp4 --mode thermal --name block_a_ir --out runs/site1

# change thresholds or economics, then re-render without re-running the models
solar-inspect run flight.mp4 --mode rgb --name block_a --out runs/site1 --render-only

# combined report for every segment in the run folder
solar-inspect report --out runs/site1 --title "Site 1 inspection"
```

Outputs per segment in the run folder: `{name}_annotated.mp4`, `{name}_raw.mp4`, `{name}_summary.json`, `{name}.pkl`. The report adds `defects.csv`, `defects.json`, `maintenance.csv`, `site_map_{name}.png`, `summary_card.png` and `inspection_report.html`.

Runs on CPU (about 1 to 2 s per analysed frame with `frame_stride: 2`). Set `inference.device: 0` in the config for a GPU.

Tests: `pytest`

Compare detections with human labels, with side-by-side pictures: `python tools/check_accuracy.py --data PATH_TO_YOLO_DATASET --model thermal`

## Project layout

```
src/solar_inspector/   package: config, inference, tracking, analytics, render, report, pipeline, cli
configs/               default.yaml (models, thresholds, economics), demo.yaml (demo video timeline)
tools/                 dataset download and build, Kaggle training, footage and demo video tools
kaggle/                training kernels (Ultralytics, private Kaggle T4 notebooks)
tests/                 unit tests for the loss model, health scoring, geometry and voting
assets/                plots and README media
```

## About the demo footage

- RGB segments use real drone footage from Pexels (links below).
- The thermal segment and the close-range RGB segment are **labelled mosaics of real validation and test images** panned like a flight. No free, clearly licensed thermal drone video of a solar farm was available. None of them were trained on, but most of the thermal ones come from the validation split, which was used to pick the best checkpoint. Every detection in the video is a genuine model prediction on those pixels. The HUD caption says so on screen.

## Credits

Datasets (thank you to every author):

- Roboflow Universe, CC BY 4.0: marius-lee/solar-x0bfa (v2), testsolar/solar_04_02 (v1), solar-panel-data-set/thermal-anomalies-jev7w (v5), lucky-hexcr/solar-infrared (v1), solar-error/hotspots-kmhis (v3), defects-kgig6/detection-for-defects-in-solar-panels (v3), solveview/visual-detection2-wnjpw (v2)
- AUS solar hotspot dataset (v3), Public Domain
- Roboflow 100 solar-panels-taxvb (via the LibreYOLO Hugging Face mirror), CC BY 4.0
- Kaggle zzzpai/solar-panel-od-yolov8, CC BY 4.0
- Kaggle marcosgabriel/photovoltaic-system-thermography, CC0
- Jiang et al., Multi-resolution dataset for photovoltaic panel segmentation from satellite and aerial imagery, Zenodo 5171712 (PV01), CC BY 4.0

Footage (Pexels License):

- https://www.pexels.com/video/12675044/ by Altaf Shah
- https://www.pexels.com/video/27009032/
- https://www.pexels.com/video/12858696/ by Braeson Holland

Music: "Cinematic Corporate" by alex-morgan, [Pixabay](https://pixabay.com/music/corporate-cinematic-corporate-556231/), Pixabay Content License (free for commercial use, no attribution required, not Content ID registered).

Built on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), ByteTrack, OpenCV, Pillow and FFmpeg.

## License

AGPL-3.0, matching Ultralytics. See [LICENSE](LICENSE).
