#!/usr/bin/env python3
"""Rate-distortion baseline of standard codecs on a PFD sequence (via FFmpeg).

Encodes the lossless source with several codecs and settings, decodes back to
RGB 4:4:4 and measures, per run:
  size, bitrate, compression ratio (vs raw RGB24), largest frame,
  PSNR-RGB (all frames, mean of per-frame PSNR), PSNR inside the readout boxes,
  max absolute pixel error.

Lossy runs use a low-delay structure (no B-frames / no look-ahead, libaom in
realtime mode), an I-frame every 30 frames.

Example:
  python rd_baseline.py ../data/pfd_climbturn.mkv --layout ../data/pfd_climbturn_layout.json -o ../results
"""
import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

GOP = 30
LOSSY = {
    # name: (ffmpeg args, list of quality values, argument that takes the value)
    'x264 4:2:0': (['-c:v', 'libx264', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-bf', '0', '-g', str(GOP)],
                   [18, 24, 30, 36, 42], '-crf'),
    'x264 4:4:4': (['-c:v', 'libx264', '-preset', 'medium', '-pix_fmt', 'yuv444p', '-bf', '0', '-g', str(GOP)],
                   [18, 24, 30, 36, 42], '-crf'),
    'x265 4:4:4': (['-c:v', 'libx265', '-preset', 'medium', '-pix_fmt', 'yuv444p',
                    '-x265-params', 'bframes=0:keyint=%d:log-level=error' % GOP],
                   [18, 24, 30, 36, 42], '-crf'),
    # libaom 'good' mode ignores CRF on P-frames when lag-in-frames=0, so the low-delay runs use 'realtime'
    'AV1 libaom 4:4:4': (['-c:v', 'libaom-av1', '-usage', 'realtime', '-cpu-used', '6', '-row-mt', '1',
                          '-g', str(GOP), '-b:v', '0', '-pix_fmt', 'yuv444p', '-aom-params', 'tune-content=default'],
                         [20, 30, 40, 50, 60], '-crf'),
    'AV1 libaom 4:4:4 screen': (['-c:v', 'libaom-av1', '-usage', 'realtime', '-cpu-used', '6', '-row-mt', '1',
                                 '-g', str(GOP), '-b:v', '0', '-pix_fmt', 'yuv444p', '-aom-params', 'tune-content=screen'],
                                [20, 30, 40, 50, 60], '-crf'),
}
LOSSLESS = {
    'FFV1 (RGB)': ['-c:v', 'ffv1', '-level', '3', '-g', '1', '-pix_fmt', 'gbrp'],
    'PNG': ['-c:v', 'png', '-pix_fmt', 'rgb24'],
    'JPEG-LS': ['-c:v', 'jpegls', '-pix_fmt', 'rgb24'],
    'JPEG XL lossless': None,  # image sequence, see encode()
    'x264 lossless RGB': ['-c:v', 'libx264rgb', '-qp', '0', '-pix_fmt', 'bgr0', '-bf', '0', '-g', str(GOP)],
    'x265 lossless RGB': ['-c:v', 'libx265', '-pix_fmt', 'gbrp',
                          '-x265-params', 'lossless=1:bframes=0:keyint=%d:log-level=error' % GOP],
    'AV1 libaom lossless RGB screen': ['-c:v', 'libaom-av1', '-cpu-used', '6', '-row-mt', '1', '-lag-in-frames', '0',
                                       '-g', str(GOP), '-pix_fmt', 'gbrp',
                                       '-aom-params', 'lossless=1:tune-content=screen'],
    # not lossless in RGB: shows the loss of the RGB -> YCbCr 8-bit conversion alone
    'x264 4:4:4 qp0 (colour conversion only)': ['-c:v', 'libx264', '-qp', '0', '-pix_fmt', 'yuv444p', '-bf', '0',
                                                '-g', str(GOP)],
}


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def encode(src, out, args):
    if args is None:  # JPEG XL image sequence
        os.makedirs(out, exist_ok=True)
        run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-c:v', 'libjxl', '-distance', '0', '-effort', '7',
             '-pix_fmt', 'rgb24', os.path.join(out, '%04d.jxl')])
    else:
        run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src] + args + [out])


def frame_sizes(path):
    if os.path.isdir(path):
        return [os.path.getsize(f) for f in sorted(glob.glob(os.path.join(path, '*.jxl')))]
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=size',
                        '-of', 'csv=p=0', path], check=True, capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def frames(path, w, h):
    src = os.path.join(path, '%04d.jxl') if os.path.isdir(path) else path
    p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def psnr(mse):
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float('inf')


def measure(src, path, w, h, fps, mask):
    sizes = frame_sizes(path)
    p_all, p_roi, maxerr, n = [], [], 0, 0
    for a, b in zip(frames(src, w, h), frames(path, w, h)):
        e = a.astype(np.int16) - b.astype(np.int16)
        e2 = e.astype(np.float64) ** 2
        p_all.append(psnr(e2.mean()))
        p_roi.append(psnr(e2[mask].mean()))
        maxerr = max(maxerr, int(np.abs(e).max()))
        n += 1
    total = sum(sizes)
    mean = lambda v: float(np.mean(v)) if np.all(np.isfinite(v)) else float('inf')
    return dict(frames=n, bytes=total, kbps=total * 8 * fps / n / 1000, cr=n * w * h * 3 / total,
                max_frame_bytes=max(sizes), psnr_rgb=mean(p_all), psnr_readout=mean(p_roi), max_abs_err=maxerr)


def plot(rows, outdir, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [n for n in LOSSY]
    colors = ['#2a78d6', '#1baf7a', '#eda100', '#d55181', '#7e57c2']
    for key, label, fname in (('psnr_rgb', 'PSNR-RGB (dB)', 'rd_rgb'),
                              ('psnr_readout', 'PSNR inside readout boxes (dB)', 'rd_readout')):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for name, c in zip(names, colors):
            r = sorted([x for x in rows if x['codec'] == name], key=lambda x: x['kbps'])
            ax.plot([x['kbps'] for x in r], [x[key] for x in r], '-o', color=c, lw=2, ms=5, label=name)
        ax.set_xscale('log')
        ax.set_xlabel('bitrate (kbit/s, log scale)')
        ax.set_ylabel(label)
        ax.grid(True, which='both', color='#e4e4e4', lw=0.6)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(tag, fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, '%s_%s.png' % (fname, tag)), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', help='lossless source video (from pfd_gen.py)')
    ap.add_argument('--layout', required=True, help='<seq>_layout.json from pfd_gen.py')
    ap.add_argument('-o', '--outdir', default='../results')
    ap.add_argument('-j', '--jobs', type=int, default=4, help='parallel encodes')
    ap.add_argument('--keep', action='store_true', help='keep the encoded files')
    args = ap.parse_args()

    lay = json.load(open(args.layout))
    w, h, fps = lay['width'], lay['height'], lay['fps']
    mask = np.zeros((h, w, 3), bool)
    for x0, y0, x1, y1 in lay['readouts'].values():
        mask[y0:y1, x0:x1] = True
    tag = os.path.splitext(os.path.basename(args.src))[0]
    work = os.path.join(args.outdir, 'enc_' + tag)
    os.makedirs(work, exist_ok=True)

    jobs = []
    for name, (base, qs, qarg) in LOSSY.items():
        for q in qs:
            jobs.append((name, q, base + [qarg, str(q)]))
    for name, a in LOSSLESS.items():
        jobs.append((name, '', a))

    def one(job):
        name, q, a = job
        safe = ''.join(ch if ch.isalnum() else '_' for ch in name) + ('_q%s' % q if q != '' else '')
        out = os.path.join(work, safe + ('' if a is None else '.mkv'))
        encode(args.src, out, a)
        r = dict(codec=name, q=q, lossless_set=name in LOSSLESS)
        r.update(measure(args.src, out, w, h, fps, mask))
        print('%-42s %4s  %9.1f kbps  CR %7.1f  PSNR %6.2f  readout %6.2f  maxerr %3d'
              % (name, q, r['kbps'], r['cr'], r['psnr_rgb'], r['psnr_readout'], r['max_abs_err']), flush=True)
        return r

    with ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(one, jobs))
    path = os.path.join(args.outdir, 'rd_%s.csv' % tag)
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    plot([r for r in rows if not r['lossless_set']], args.outdir, tag)
    if not args.keep:
        shutil.rmtree(work)
    print('written:', path)


if __name__ == '__main__':
    main()
