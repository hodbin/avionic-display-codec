EE636 Term Project Proposal
Hasan Cengiz (2030401)

Title: A Screen-Content Video Codec for Avionic Flight Displays

Motivation
Cockpit displays such as the primary flight display (PFD) are recorded or sent
over limited links, for example in flight test telemetry and in cockpit image
recorders. This content is very different from camera video: most of the screen
does not change, the tapes only translate, the attitude indicator rotates, and
there are few colours, thin lines and a lot of text. Standard codecs are tuned
for natural video and 4:2:0 chroma, which blurs thin coloured symbols. The
display also has a safety side: a wrong digit in the altitude readout is worse
than a lot of noise in the sky area, so PSNR alone is not enough to judge
quality.

Goal
Design my own encoder/decoder for PFD video, using tools that fit this content,
and compare it with standard codecs in terms of rate, distortion, readout
legibility and complexity.

Plan
1. Test data: a synthetic PFD generator (Python) driven by a flight profile
   (attitude, speed/altitude tapes, vertical speed, heading, mode annunciator).
   Since the shown values are known for every frame, the legibility of the
   decoded readouts can be checked.
2. Codec: start from my HW2 block-based hybrid codec (intra/inter prediction,
   integer DCT, Exp-Golomb, own bitstream) and add screen content tools one by
   one: 4:4:4 with the reversible YCoCg-R transform, skip mode, palette mode,
   transform skip, and a near-lossless mode with a bounded maximum error.
3. Comparison: x264, x265, AV1 (libaom, with and without its screen content
   tools) in lossy mode; FFV1, PNG, JPEG-LS, JPEG XL and the lossless modes of
   the video codecs in lossless mode.
4. Metrics: bitrate, PSNR, PSNR and maximum error inside the readout boxes,
   readout legibility (the digit shown vs. ground truth), worst-case frame size
   (important for a fixed-rate link), encode/decode time.

Timeline
Week 1: generator, test sequences, baseline RD curves.
Week 2: codec v1 (4:4:4, skip, palette).
Week 3: transform skip, near-lossless mode, legibility metric.
Week 4: experiments and comparison.
Week 5: report and demo (18 January).

Preliminary results
Synthetic PFD sequence, 1024x768, 30 fps, 600 frames (a right climbing turn and
a left descending turn). Lossy codecs use low delay (no B-frames) and an
I-frame every 30 frames.
- 4:2:0 chroma is not usable for this content: x264 4:2:0 stays below 36.2 dB
  PSNR-RGB even at 1 Mbit/s, while x264 4:4:4 reaches 46.7 dB at the same rate.
- No lossy codec bounds the error. Even at the highest quality points the
  maximum pixel error is 110-210, and at lower rates it is 255. Whether this
  makes a digit unreadable is still to be checked with the legibility test,
  but it supports a near-lossless mode with a guaranteed bound.
- The AV1 screen content tools (palette, intra block copy) save
  bitrate (12-24% at equal CRF, with equal or higher PSNR) compared with the
  same AV1 encoder without them.
- Lossless, compression ratio vs raw RGB: x264 RGB 114, x265 RGB 108,
  AV1 79, JPEG XL 70 (intra only), PNG 41, FFV1 36, JPEG-LS 25. Inter
  prediction matters a lot because most of the screen does not change.
- The RGB to YCbCr 8-bit conversion alone costs up to 2 levels of error
  (56.7 dB), which is why the reversible YCoCg-R transform is planned.
