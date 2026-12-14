# Avionic Display Codec

EE636 Digital Video Processing (METU) term project, Hasan Cengiz.

A video codec for avionic flight display content (primary flight display, PFD),
compared with standard codecs. Flight displays are screen content: most of the
screen does not change, the tapes only translate, the attitude indicator rotates,
and there are few colours, thin lines and a lot of text. The project designs an
encoder/decoder for this content and measures rate, distortion, the legibility of
the readouts, and complexity.

![Synthetic PFD frame](data/pfd_cycle20s_f0135.png)

## Status

- [x] Synthetic PFD generator with per-frame ground truth
- [x] Baseline rate-distortion comparison of standard codecs
- [ ] Own codec: 4:4:4 / YCoCg-R, skip, palette, transform skip, near-lossless mode
- [ ] Readout legibility metric
- [ ] Final comparison and report

## Contents

```
src/pfd_gen.py        synthetic PFD video generator
src/rd_baseline.py    rate-distortion baseline of standard codecs (via FFmpeg)
data/                 example frames (the video itself is regenerated, see below)
results/              baseline results: table (csv), log and RD plots
proposal_pfd_codec.md project proposal
```

## Setup

Python 3 with NumPy, Pillow and matplotlib, and FFmpeg with libx264, libx265,
libaom and libjxl:

```
pip install -r requirements.txt
cd src
```

## Generate the test sequence

```
python pfd_gen.py -o ../data/pfd_cycle20s --seconds 20 --fps 30 --png 135 420
```

Writes a lossless 1024×768 RGB video (FFV1), the values shown on the display for
every frame (`_truth.csv`), the pixel rectangles of the display regions and
readouts (`_layout.json`) and the selected frames as PNG. The flight profile is
a right climbing turn followed by a left descending turn (20 s cycle) with light
turbulence (`--turbulence 0` for smooth flight). The symbology is a generic
design, not the display of a particular aircraft.

## Baseline comparison

```
python rd_baseline.py ../data/pfd_cycle20s.mkv --layout ../data/pfd_cycle20s_layout.json -o ../results
```

Encodes the sequence with x264 (4:2:0 and 4:4:4), x265 4:4:4 and AV1 (libaom,
with and without screen content tools) at five quality points, plus lossless
FFV1, PNG, JPEG-LS, JPEG XL and the lossless modes of x264 / x265 / AV1. Lossy
runs are low delay (no B-frames), with an I-frame every 30 frames. For every run
it reports bitrate, compression ratio, largest frame, PSNR-RGB, PSNR inside the
readout boxes and the maximum pixel error.

![RD baseline](results/rd_rgb_pfd_cycle20s.png)

First observations:

- 4:2:0 chroma does not suit this content: x264 4:2:0 stays below 36.2 dB
  PSNR-RGB even at 1 Mbit/s, x264 4:4:4 reaches 46.7 dB at the same rate.
- No lossy codec bounds the error: the maximum pixel error is 110–210 even at
  the highest quality points.
- Lossless compression ratio vs raw RGB: x264 114, x265 108, AV1 79, JPEG XL 70,
  PNG 41, FFV1 36, JPEG-LS 25.
