# Speech-Driven Facial Animation with a Conditional GAN

Generating a talking-face video from a single face image and speech: text is converted to audio, and a conditional GAN produces one face frame per audio window.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![GAN](https://img.shields.io/badge/Generative-cGAN-purple)

---

## Overview

Speech-driven animation makes a still face "speak" in sync with audio, which is useful for virtual assistants, dubbing and accessibility tools. This project builds a basic **conditional GAN (cGAN)** that learns to map short audio windows plus a reference face to the matching video frame.

## Dataset

[**VidTIMIT**](https://www.conradsanderson.id.au/vidtimit/) (free audio-visual dataset): video frames and audio of subjects reading sentences. The trial in this repo uses speaker `fadg0`.

## How it works

1. **Audio preprocessing** – speech loaded with **librosa** at 76.8 kHz, normalised to [-1, 1] and split into windows of 3,072 samples (one window per video frame).
2. **Conditioning input** – each audio window is combined with a flattened 32×32 reference face image, plus a sinusoidal **positional encoding** (transformer style) so the model knows each frame's place in the sequence.
3. **Generator** – Dense → reshape → stacked `Conv2DTranspose` up-sampling blocks with LeakyReLU → 128×128 RGB frame.
4. **Discriminator** – two-branch network: a CNN on the real/generated frame and a branch on the conditioning vector, merged to classify real vs fake for that audio context.
5. **Inference pipeline** (`gen_model.ipynb`) – text → speech with **gTTS** → audio windows → generator frames → stitched into an MP4 with the original audio using **OpenCV** and **MoviePy**.

## Repository contents

```
Speech_driven_animation_basic/
├── Untitled1.ipynb   # Data preprocessing, cGAN architecture and training
├── gen_model.ipynb   # Inference: text → speech → generated talking-face video
└── README.md
```

## Pre-trained weights & sample data

Trained weights, trial outputs and a NumPy file of a single face for testing are on Google Drive:
<https://drive.google.com/drive/folders/1Iq3cNjReN0_pWsjDFy1V5IMPClTPiS8J?usp=sharing>

## How to run

```bash
pip install tensorflow librosa numpy pillow opencv-python moviepy gtts matplotlib
```

1. Download VidTIMIT (or the sample face from Drive) and the generator weights.
2. Open `gen_model.ipynb`, set the paths for the weights, reference image and output folder.
3. Call `gen_images(text="Hello, how are you", image_path=..., video_path=...)` to produce `vid.mp4`.

## Tech stack

Python · TensorFlow / Keras · librosa · NumPy · Pillow · OpenCV · MoviePy · gTTS · Google Colab

## Skills demonstrated

`Generative adversarial networks` · `Conditional generation` · `Audio signal processing` · `Positional encoding` · `Computer vision` · `Multimodal (audio + image) deep learning` · `End-to-end inference pipeline`

## Limitations & next steps

- This is a basic prototype: the output resolution is low and lip-sync quality is limited.
- Next: use mel-spectrogram / MFCC audio features, add temporal consistency (LSTM or 3D conv) and a lip-sync discriminator, and evaluate with SSIM and lip-sync metrics.

## Author

**Bhavesh Baviskar** · [GitHub](https://github.com/BhaveshBaviskar21)
