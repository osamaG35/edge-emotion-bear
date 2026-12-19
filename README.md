# Edge Emotion Bear

> **TR özet:** Tarayıcıda çalışan bir CNN ile web kamerasından yüz ifadesi (mutlu, üzgün, kızgın, nötr) tanınır; sonuç Wi-Fi üzerinden bir ESP32-S3 cihazına gönderilir. Cihaz LCD'de duyguyu gösterir, RGB LED'i duyguya göre yakar, butonla onay alır ve DFPlayer Mini ile duyguya uygun bir şarkı çalar. Hedef senaryo bu sistemi bir peluş ayının içine yerleştirmektir; **fiziksel ayı henüz yapılmadı**, çalışan prototip breadboard üzerindeki ESP32 devresidir. Model FER2013 test setinde (4 sınıf, 5.212 görüntü) **%69,5 doğruluk** almıştır.

Real-time facial emotion recognition in the browser (TensorFlow.js), connected to an ESP32-S3 device that reacts with an LCD message, RGB light and music.

**Live demo:** https://osamag35.github.io/edge-emotion-bear/ (emotion recognition only; see [Getting started](#getting-started) for using it with the device)

**Target scenario:** a plush teddy bear that "sees" how you feel and plays a matching song.
**Current status:** the plush bear has **not** been built. The working prototype is the ESP32-S3 circuit (LCD, RGB LED, buttons, buzzer, DFPlayer Mini + speaker) driven by the web app.

## How it works

```mermaid
sequenceDiagram
    participant U as User (webcam)
    participant W as Web app (TF.js)
    participant E as ESP32-S3
    U->>W: face in camera
    W->>W: face-api detects face, CNN predicts emotion
    W->>E: POST /api/duygu {emotion, confidence}
    E->>E: LCD shows emotion, RGB LED color, beep
    U->>E: presses CONFIRM button
    W->>E: GET /api/durum (polled every 1 s)
    E-->>W: {onaylandi: true}
    W->>W: picks a song for the emotion, plays it (YouTube)
    W->>E: POST /api/sarki {title, artist}
    E->>E: LCD shows song, DFPlayer plays /mp3/000N.mp3
```

1. **Face detection** - `face-api.js` (Tiny Face Detector) finds the face in the webcam frame; the box is padded by 10 %.
2. **Preprocessing** - crop -> 48x48 -> grayscale (`0.299R + 0.587G + 0.114B`) -> divide by 255.
3. **Emotion model** - a small CNN (below) runs in the browser every 600 ms. A post-processing rule demotes a weak *neutral* prediction (< 0.55 and within 0.12 of the runner-up) to the second class.
4. **Device** - the ESP32-S3 runs a small HTTP server on the local network and handles the LCD, LED, buttons, buzzer and audio.

## Model

| | |
|---|---|
| Input | 48x48x1 grayscale face |
| Classes | angry, happy, neutral, sad |
| Architecture | 3 blocks of Conv2D 3x3 -> BatchNorm -> Conv2D 3x3 -> MaxPool -> Dropout (32/64/128 filters) -> Dense 256 + BatchNorm + Dropout 0.5 -> Dense 4 softmax |
| Parameters | 1,469,284 (~5.9 MB float32) |
| Format | TensorFlow.js Layers model (`model/tfjs_4cat/`) |
| Data | [FER2013](https://www.kaggle.com/datasets/msambare/fer2013), 4 of the 7 classes |

### Results (FER2013 test split, 4 classes)

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| angry | 0.688 | 0.581 | 0.630 | 958 |
| happy | 0.846 | 0.874 | 0.859 | 1774 |
| neutral | 0.578 | 0.664 | 0.618 | 1233 |
| sad | 0.603 | 0.557 | 0.579 | 1247 |
| **Overall** | | | **Accuracy 0.695 · Macro F1 0.672** | **5212** |

![Confusion matrix](docs/results/confusion_matrix.png)

- *Happy* is recognized best (recall 0.87). The main confusion is **sad -> neutral** (26 % of sad faces), a known difficulty of FER2013.
- Numbers are the raw model output (argmax), without the browser's neutral post-processing rule.
- Reproduce with `python training/evaluate_4cat.py --data <fer2013>/test`. The script runs the exported TF.js weights with a NumPy re-implementation of the layers, so no TensorFlow is required.
- The original training script for this exact model was not preserved. If the test split was used for validation during training, these numbers may be slightly optimistic.

## Hardware

Pin assignments are taken from [`firmware/sevgi_cihazi/sevgi_cihazi.ino`](firmware/sevgi_cihazi/sevgi_cihazi.ino).

| Component | Connection (ESP32-S3) |
|---|---|
| 16x2 I2C LCD (addr 0x27) | SDA 8, SCL 3 |
| RGB LED | R 4, G 5, B 6 (PWM) |
| Confirm button | 15 (INPUT_PULLUP) |
| Reset button | 16 (INPUT_PULLUP) |
| Buzzer | 17 |
| DFPlayer Mini + speaker | ESP32 RX 18 <- DFPlayer TX, ESP32 TX 19 -> DFPlayer RX (9600 baud) |

| Emotion | LED color | DFPlayer tracks |
|---|---|---|
| happy | yellow | 0001-0002 |
| sad | blue | 0003-0004 |
| angry | red | 0005-0006 |
| neutral | soft purple | 0007-0008 |

The DFPlayer is driven with raw UART commands (no library). MP3 files are not included; put your own files on the SD card as `/mp3/0001.mp3` ... `/mp3/0008.mp3`.

## Repository structure

```
firmware/
  sevgi_cihazi/      ESP32-S3 main firmware (HTTP API, LCD, LED, buttons, DFPlayer)
  i2c_tarama/        I2C scanner used to find the LCD address
web/                 Browser app (TF.js + face-api.js)
model/tfjs_4cat/     Deployed 4-class TF.js model + class names
training/
  duygu_tanima_egitimi.ipynb   First FER2013 training notebook (Colab)
  model_v8_hassas.py           v8 experiment: class-weighted training (see below)
  evaluate_4cat.py             Evaluation of the deployed model
docs/results/        Confusion matrix, metrics.json, classification report
```

## Getting started

**Firmware** (Arduino IDE, ESP32 board package, `LiquidCrystal_I2C` library)
1. Copy `firmware/sevgi_cihazi/secrets.h.example` to `secrets.h` and enter your Wi-Fi / phone hotspot name and password. `secrets.h` is git-ignored.
2. Flash `sevgi_cihazi.ino` to the ESP32-S3. The LCD shows the device IP after connecting.

**Web app**
1. Set `ESP32_BASE_URL` in `web/index.html` to the IP shown on the LCD.
2. Serve the folder locally, e.g. `python -m http.server 8000` inside `web/`, and open `http://localhost:8000` on a device in the same network.

> A browser blocks requests from an `https://` page to a plain `http://` local address (mixed content). A hosted (GitHub Pages) version therefore shows emotion recognition only; to talk to the ESP32, open the page locally as above.

**Evaluation**
```bash
pip install -r requirements.txt
python training/evaluate_4cat.py --data path/to/fer2013/test
```

## v8 experiment

`training/model_v8_hassas.py` trains a deeper model (4 conv blocks up to 256 filters, Dense 512 -> 256) with tuned class weights (neutral x0.72, angry x1.15, sad x1.10) and label smoothing. Its Keras 3 export could not be loaded by TensorFlow.js: the `model.json` uses Keras 3 conventions (`batch_shape`, `DTypePolicy` objects, new `inbound_nodes` format) and its weight names do not match the layer names. The browser therefore uses the 4-class model above. Re-exporting v8 in Keras 2 format (`tf_keras`) is a planned next step.

## Known limitations

- FER2013 images are low-resolution and posed differently from live webcam faces, so real-world accuracy can differ from the test numbers.
- Communication is plain HTTP on the local network without authentication; intended for a private hotspot only.

## Tech stack

TensorFlow / Keras (training, Colab) · TensorFlow.js · face-api.js · ESP32-S3 (Arduino) · DFPlayer Mini · NumPy · scikit-learn · Matplotlib

## License

[MIT](LICENSE)
