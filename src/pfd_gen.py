#!/usr/bin/env python3
"""Synthetic primary flight display (PFD) video generator.

Draws a generic PFD (attitude indicator, speed / altitude tapes, vertical speed,
heading tape, mode annunciator) driven by a simple flight profile, and writes:

  <out>.mkv          lossless video (FFV1, planar RGB, 4:4:4)
  <out>_truth.csv    flight state and the values shown on the display, per frame
  <out>_layout.json  pixel rectangles of the display regions and readouts
  <out>_fNNNN.png    selected frames as PNG (--png)

The frame is drawn at 2x and box-filtered down, which gives anti-aliased edges.

Example:
  python pfd_gen.py -o ../data/pfd_climbturn --seconds 10 --fps 30 --png 135
"""
import argparse
import csv
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1024, 768
SS = 2  # supersampling factor

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
SKY = (30, 120, 210)
GROUND = (140, 85, 35)
TAPE = (70, 74, 84)
DARK = (40, 44, 52)
GREEN = (40, 230, 60)
MAGENTA = (255, 60, 255)
CYAN = (40, 220, 240)
YELLOW = (250, 210, 30)
GRAY = (150, 150, 150)

# layout in output pixels (x0, y0, x1, y1)
ADI_C = (512, 370)
ADI_W, ADI_H, ADI_CHAMFER = 400, 400, 40
PPD = 8.0  # attitude pixels per degree of pitch
RECT = {
    'adi': (312, 170, 712, 570),
    'speed_tape': (150, 170, 245, 570),
    'alt_tape': (780, 170, 880, 570),
    'vsi': (915, 190, 970, 550),
    'hdg_tape': (312, 650, 712, 700),
    'fma': (262, 16, 762, 64),
}
READOUT = {
    'speed': (128, 347, 232, 393),
    'altitude': (786, 347, 900, 393),
    'heading': (478, 610, 546, 642),
    'sel_speed': (150, 132, 245, 164),
    'sel_alt': (780, 132, 880, 164),
    'mach': (150, 576, 245, 606),
    'baro': (770, 576, 900, 606),
    'sel_hdg': (230, 660, 305, 690),
    'vs_up': (905, 160, 980, 188),
    'vs_down': (905, 552, 980, 580),
    'gs_tas': (16, 16, 200, 66),
}
SPD_PPK = 4.0   # speed tape pixels per knot
ALT_PPF = 0.5   # altitude tape pixels per foot
HDG_PPD = 8.0   # heading tape pixels per degree
CYCLE = 20.0    # flight profile period, seconds

FONT_DIR = '/usr/share/fonts/truetype/dejavu/'


def S(v):
    return int(round(v * SS))


def font(size, bold=False):
    name = 'DejaVuSansMono-Bold.ttf' if bold else 'DejaVuSansMono.ttf'
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, name), S(size))
    except OSError:
        return ImageFont.load_default(S(size))


F = {
    'tape': font(17, True), 'big': font(30, True), 'mid': font(24, True), 'small': font(20, True),
    'fma': font(19, True), 'info': font(17, True), 'ladder': font(15, True), 'hdg': font(16, True),
}


# ---------------------------------------------------------------- flight profile

# keyframes over one cycle: (t, roll deg, vertical speed fpm, IAS kt)
KEYS = [(0.0, 0, 0, 250), (1.5, 0, 0, 250), (3.0, 25, 1800, 252), (6.5, 25, 1800, 255),
        (8.0, 0, 1800, 255), (10.0, 0, 0, 255), (11.5, 0, 0, 255), (13.0, -20, -1200, 250),
        (17.0, -20, -1200, 243), (18.5, 0, -1200, 245), (20.0, 0, 0, 250)]
# mode annunciator changes over one cycle: (t, cell, text)
FMA_BASE = ['SPD', 'HDG SEL', 'ALT', '', 'AP1']
FMA_EVENTS = [(1.5, 2, 'V/S'), (8.0, 2, 'ALT*'), (10.0, 2, 'ALT'),
              (11.5, 1, 'LNAV'), (11.5, 2, 'V/S'), (18.5, 2, 'ALT*')]


def keyframe(tm, col):
    for (t0, *a), (t1, *b) in zip(KEYS[:-1], KEYS[1:]):
        if t0 <= tm <= t1:
            s = (tm - t0) / (t1 - t0)
            s = s * s * (3 - 2 * s)
            return a[col] + (b[col] - a[col]) * s
    return KEYS[-1][col + 1]


def turbulence(rng, t, amp):
    f = rng.uniform(0.15, 1.2, 3)
    ph = rng.uniform(0, 2 * math.pi, 3)
    return amp * np.sum(np.sin(2 * math.pi * f[None, :] * t[:, None] + ph[None, :]), axis=1) / math.sqrt(1.5)


def flight_profile(n, fps, seed, turb):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fps
    tm = t % CYCLE
    roll = np.array([keyframe(x, 0) for x in tm]) + turbulence(rng, t, 0.8 * turb)
    vs = np.array([keyframe(x, 1) for x in tm]) + turbulence(rng, t, 60 * turb)
    ias = np.array([keyframe(x, 2) for x in tm]) + turbulence(rng, t, 1.0 * turb)
    pitch = 2.0 + vs / 1000 * 2.3 + turbulence(rng, t, 0.3 * turb)
    slip = turbulence(rng, t, 2.0 * turb)
    alt = np.empty(n)
    hdg = np.empty(n)
    alt[0], hdg[0] = 4980.0, 90.0
    dt = 1 / fps
    for i in range(1, n):
        tas = ias[i - 1] * (1 + 0.02 * alt[i - 1] / 1000)
        alt[i] = alt[i - 1] + vs[i - 1] / 60 * dt
        hdg[i] = (hdg[i - 1] + 1091 * math.tan(math.radians(roll[i - 1])) / tas * dt) % 360
    tas = ias * (1 + 0.02 * alt / 1000)
    p = dict(t=t, pitch=pitch, roll=roll, heading=hdg, ias=ias, alt=alt, vs=vs, slip=slip,
             tas=tas, gs=tas - 12, mach=tas / 650)

    # selected values: target altitude / heading of the current half cycle
    def at(time):
        return min(int(round(time * fps)), n - 1)
    cyc = (t // CYCLE).astype(int)
    second = tm >= CYCLE / 2
    p['sel_spd'] = np.where(second, 245, 255)
    p['sel_alt'] = np.array([round(alt[at(c * CYCLE + (20.0 if s else 10.0))] / 100) * 100
                             for c, s in zip(cyc, second)])
    p['sel_hdg'] = np.array([round(hdg[at(c * CYCLE + 8.0)] / 5) * 5 % 360 for c in cyc])
    # flight director: where the aircraft will be one second later
    lead = np.minimum(np.arange(n) + int(fps), n - 1)
    p['fd_pitch'] = (pitch[lead] - pitch) * 2.0
    p['fd_roll'] = roll[lead] - roll

    # mode annunciator state and frame of last change per cell
    fma, changed = [], []
    last = [-10 ** 9] * 5
    for i, x in enumerate(tm):
        cells = list(FMA_BASE)
        for te, c, txt in FMA_EVENTS:
            if x >= te:
                cells[c] = txt
        if fma:
            last = [i if a != b else l for a, b, l in zip(cells, fma[-1], last)]
        fma.append(cells)
        changed.append(list(last))
    p['fma'], p['fma_changed'] = fma, changed
    return p


def displayed(p, i):
    """Values that the readouts show at frame i (ground truth for legibility tests)."""
    hd = int(round(p['heading'][i])) % 360
    vs = p['vs'][i]
    return dict(ias_disp=int(math.floor(p['ias'][i])),
                alt_disp=int(math.floor(p['alt'][i] / 20) * 20),
                hdg_disp=hd if hd else 360,
                vs_disp=int(round(vs / 50) * 50) if abs(vs) >= 400 else 0,
                mach_disp=int(round(p['mach'][i] * 1000)))


# ---------------------------------------------------------------- drawing helpers

def drum(img, x0, y0, x1, y1, labels, pos, fnt, color=WHITE, pitch=None):
    """Rolling digit drum inside (x0, y0, x1, y1). pos = label index (float); increasing pos scrolls down."""
    w, h = S(x1 - x0), S(y1 - y0)
    sub = Image.new('RGB', (w, h), BLACK)
    d = ImageDraw.Draw(sub)
    asc, desc = fnt.getmetrics()
    pitch = pitch or (asc + desc) * 0.95
    k = math.floor(pos)
    frac = pos - k
    for i in range(k - 1, k + 3):
        y = h / 2 + (frac - (i - k)) * pitch
        d.text((w / 2, y), labels[i % len(labels)], font=fnt, fill=color, anchor='mm')
    img.paste(sub, (S(x0), S(y0)))


def rot(points, cx, cy, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(S(cx + x * ca - y * sa), S(cy + x * sa + y * ca)) for x, y in points]


def adi_mask():
    x0, y0, x1, y1 = RECT['adi']
    c = ADI_CHAMFER
    m = Image.new('L', (S(ADI_W), S(ADI_H)), 0)
    pts = [(c, 0), (ADI_W - c, 0), (ADI_W, c), (ADI_W, ADI_H - c), (ADI_W - c, ADI_H), (c, ADI_H), (0, ADI_H - c), (0, c)]
    ImageDraw.Draw(m).polygon([(S(x), S(y)) for x, y in pts], fill=255)
    return m


MASK = None
SC = 600  # rotated attitude scene, output pixels


def draw_attitude(img, d, pitch, roll, slip, fd_p, fd_r):
    global MASK
    if MASK is None:
        MASK = adi_mask()
    c = SC / 2
    scene = Image.new('RGB', (S(SC), S(SC)), SKY)
    sd = ImageDraw.Draw(scene)
    hy = c + pitch * PPD
    sd.rectangle([0, S(hy), S(SC), S(SC)], fill=GROUND)
    sd.line([(0, S(hy)), (S(SC), S(hy))], fill=WHITE, width=S(2))
    for k in range(-36, 37):
        p = k * 2.5
        if p == 0 or abs(p - pitch) > 28:
            continue
        y = c + (pitch - p) * PPD
        half = 60 if p % 10 == 0 else 30 if p % 5 == 0 else 14
        sd.line([(S(c - half), S(y)), (S(c + half), S(y))], fill=WHITE, width=S(2))
        if p % 10 == 0:
            for x in (c - half - 16, c + half + 16):
                sd.text((S(x), S(y)), str(abs(int(p))), font=F['ladder'], fill=WHITE, anchor='mm')
    scene = scene.rotate(roll, resample=Image.BICUBIC)
    box = (S(c - ADI_W / 2), S(c - ADI_H / 2), S(c + ADI_W / 2), S(c + ADI_H / 2))
    x0, y0 = RECT['adi'][:2]
    img.paste(scene.crop(box), (S(x0), S(y0)), MASK)

    cx, cy = ADI_C
    R = 170
    # roll scale: arc, ticks, fixed index and moving pointer
    d.arc([S(cx - R), S(cy - R), S(cx + R), S(cy + R)], 210, 330, fill=WHITE, width=S(2))
    for a in (-60, -45, -30, -20, -10, 10, 20, 30, 45, 60):
        ln = 20 if abs(a) in (30, 60) else 12
        d.line(rot([(0, -R), (0, -R - ln)], cx, cy, a), fill=WHITE, width=S(2))
    d.polygon(rot([(0, -R), (-10, -R - 16), (10, -R - 16)], cx, cy, 0), outline=WHITE, width=S(2))
    d.polygon(rot([(0, -R + 2), (-10, -R + 18), (10, -R + 18)], cx, cy, -roll), fill=WHITE)
    d.polygon(rot([(-12 + slip, -R + 21), (12 + slip, -R + 21), (14 + slip, -R + 28), (-14 + slip, -R + 28)],
                  cx, cy, -roll), fill=WHITE)
    # flight director bars
    yb = cy + max(-90, min(90, fd_p * PPD))
    xb = cx + max(-90, min(90, fd_r * 6))
    d.line([(S(cx - 90), S(yb)), (S(cx + 90), S(yb))], fill=MAGENTA, width=S(4))
    d.line([(S(xb), S(cy - 90)), (S(xb), S(cy + 90))], fill=MAGENTA, width=S(4))
    # fixed aircraft symbol
    for sgn in (-1, 1):
        pts = [(60, -5), (150, -5), (150, 5), (72, 5), (72, 28), (60, 28)]
        d.polygon([(S(cx + sgn * x), S(cy + y)) for x, y in pts], fill=BLACK, outline=YELLOW, width=S(3))
    d.rectangle([S(cx - 6), S(cy - 6), S(cx + 6), S(cy + 6)], fill=BLACK, outline=YELLOW, width=S(3))


def draw_speed(img, d, ias, sel, mach):
    x0, y0, x1, y1 = RECT['speed_tape']
    w, h = x1 - x0, y1 - y0
    tape = Image.new('RGB', (S(w), S(h)), TAPE)
    td = ImageDraw.Draw(tape)
    for v in range(int(ias - h / 2 / SPD_PPK) // 10 * 10, int(ias + h / 2 / SPD_PPK) + 20, 10):
        y = h / 2 - (v - ias) * SPD_PPK
        td.line([(S(w - 14), S(y)), (S(w), S(y))], fill=WHITE, width=S(2))
        if v % 20 == 0:
            td.text((S(w - 20), S(y)), str(v), font=F['tape'], fill=WHITE, anchor='rm')
    y = h / 2 - (sel - ias) * SPD_PPK
    td.polygon([(S(w - 12), S(y - 12)), (S(w), S(y - 12)), (S(w), S(y + 12)), (S(w - 12), S(y + 12)),
                (S(w - 12), S(y + 4)), (S(w - 5), S(y)), (S(w - 12), S(y - 4))], outline=MAGENTA, width=S(3))
    img.paste(tape, (S(x0), S(y0)))
    # readout with rolling ones digit
    bx0, by0, bx1, by1 = READOUT['speed']
    cy = (by0 + by1) / 2
    d.polygon([(S(bx0), S(by0)), (S(bx1), S(by0)), (S(bx1), S(cy - 8)), (S(bx1 + 12), S(cy)),
               (S(bx1), S(cy + 8)), (S(bx1), S(by1)), (S(bx0), S(by1))], fill=BLACK, outline=WHITE, width=S(2))
    d.text((S(bx0 + 68), S(cy)), str(int(ias // 10)), font=F['big'], fill=WHITE, anchor='rm')
    drum(img, bx0 + 70, by0 + 3, bx0 + 92, by1 - 3, [str(i) for i in range(10)], ias, F['big'])
    tx = (x0 + x1) / 2
    d.text((S(tx), S(148)), str(int(sel)), font=F['small'], fill=MAGENTA, anchor='mm')
    d.text((S(tx), S(591)), '.%03d' % int(round(mach * 1000)), font=F['small'], fill=WHITE, anchor='mm')


def draw_altitude(img, d, alt, sel):
    x0, y0, x1, y1 = RECT['alt_tape']
    w, h = x1 - x0, y1 - y0
    tape = Image.new('RGB', (S(w), S(h)), TAPE)
    td = ImageDraw.Draw(tape)
    for v in range(int(alt - h / 2 / ALT_PPF) // 20 * 20, int(alt + h / 2 / ALT_PPF) + 40, 20):
        y = h / 2 - (v - alt) * ALT_PPF
        if v % 100 == 0:
            td.line([(0, S(y)), (S(14), S(y))], fill=WHITE, width=S(2))
        if v % 200 == 0:
            td.text((S(20), S(y)), str(v), font=F['tape'], fill=WHITE, anchor='lm')
    y = h / 2 - (sel - alt) * ALT_PPF
    td.polygon([(0, S(y - 14)), (S(12), S(y - 14)), (S(12), S(y - 4)), (S(5), S(y)), (S(12), S(y + 4)),
                (S(12), S(y + 14)), (0, S(y + 14))], outline=MAGENTA, width=S(3))
    img.paste(tape, (S(x0), S(y0)))
    bx0, by0, bx1, by1 = READOUT['altitude']
    cy = (by0 + by1) / 2
    d.polygon([(S(bx0), S(by0)), (S(bx1), S(by0)), (S(bx1), S(by1)), (S(bx0), S(by1)), (S(bx0), S(cy + 8)),
               (S(bx0 - 10), S(cy)), (S(bx0), S(cy - 8))], fill=BLACK, outline=WHITE, width=S(2))
    d.text((S(bx0 + 40), S(cy)), str(int(alt // 1000)), font=F['big'], fill=WHITE, anchor='rm')
    d.text((S(bx0 + 42), S(cy + 2)), str(int(alt // 100) % 10), font=F['mid'], fill=WHITE, anchor='lm')
    drum(img, bx0 + 60, by0 + 3, bx1 - 4, by1 - 3, ['00', '20', '40', '60', '80'], (alt % 100) / 20, F['small'])
    tx = (x0 + x1) / 2
    d.text((S(tx), S(148)), str(int(sel)), font=F['small'], fill=MAGENTA, anchor='mm')
    d.text((S(835), S(591)), '1013 HPA', font=F['info'], fill=CYAN, anchor='mm')


def vsi_y(vs):
    a = abs(vs)
    pts = [(0, 0), (500, 50), (1000, 85), (2000, 130), (6000, 170)]
    for (v0, y0), (v1, y1) in zip(pts[:-1], pts[1:]):
        if a <= v1:
            return math.copysign(y0 + (y1 - y0) * (a - v0) / (v1 - v0), vs)
    return math.copysign(170, vs)


def draw_vsi(d, vs):
    x0, y0, x1, y1 = RECT['vsi']
    cy = (y0 + y1) / 2
    d.polygon([(S(x0), S(y0)), (S(x0 + 25), S(y0)), (S(x1), S(cy - 60)), (S(x1), S(cy + 60)),
               (S(x0 + 25), S(y1)), (S(x0), S(y1))], fill=DARK)
    for v in (-6000, -2000, -1000, -500, 0, 500, 1000, 2000, 6000):
        y = cy - vsi_y(v)
        ln = 12 if v % 1000 == 0 else 7
        d.line([(S(x0 + 16), S(y)), (S(x0 + 16 + ln), S(y))], fill=WHITE, width=S(2))
        if v and v % 1000 == 0:
            d.text((S(x0 + 8), S(y)), str(abs(v) // 1000), font=F['info'], fill=WHITE, anchor='mm')
    px, py = 1010, cy
    tx, ty = x0 + 18, cy - vsi_y(vs)
    ex = x1 - 2
    ey = py + (ty - py) * (px - ex) / (px - tx)
    d.line([(S(tx), S(ty)), (S(ex), S(ey))], fill=WHITE, width=S(3))
    if abs(vs) >= 400:
        txt = str(int(round(abs(vs) / 50) * 50))
        r = READOUT['vs_up'] if vs > 0 else READOUT['vs_down']
        d.text((S((r[0] + r[2]) / 2), S((r[1] + r[3]) / 2)), txt, font=F['info'], fill=WHITE, anchor='mm')


def draw_heading(img, d, hdg, sel):
    x0, y0, x1, y1 = RECT['hdg_tape']
    w, h = x1 - x0, y1 - y0
    tape = Image.new('RGB', (S(w), S(h)), DARK)
    td = ImageDraw.Draw(tape)
    for v in range(int(hdg - w / 2 / HDG_PPD) // 5 * 5 - 5, int(hdg + w / 2 / HDG_PPD) + 10, 5):
        x = w / 2 + (v - hdg) * HDG_PPD
        big = v % 10 == 0
        td.line([(S(x), 0), (S(x), S(16 if big else 9))], fill=WHITE, width=S(2))
        if big:
            td.text((S(x), S(30)), '%02d' % ((v % 360) // 10), font=F['hdg'], fill=WHITE, anchor='mm')
    dv = (sel - hdg + 180) % 360 - 180
    x = w / 2 + dv * HDG_PPD
    td.polygon([(S(x - 12), 0), (S(x - 12), S(10)), (S(x + 12), S(10)), (S(x + 12), 0), (S(x + 4), 0),
                (S(x), S(6)), (S(x - 4), 0)], outline=MAGENTA, width=S(3))
    img.paste(tape, (S(x0), S(y0)))
    cx = (x0 + x1) / 2
    d.polygon([(S(cx), S(y0 + 2)), (S(cx - 8), S(y0 - 8)), (S(cx + 8), S(y0 - 8))], fill=WHITE)
    bx0, by0, bx1, by1 = READOUT['heading']
    d.rectangle([S(bx0), S(by0), S(bx1), S(by1)], fill=BLACK, outline=WHITE, width=S(2))
    hd = int(round(hdg)) % 360
    d.text((S(cx), S((by0 + by1) / 2)), '%03d' % (hd if hd else 360), font=F['small'], fill=WHITE, anchor='mm')
    r = READOUT['sel_hdg']
    d.text((S((r[0] + r[2]) / 2), S((r[1] + r[3]) / 2)), '%03dH' % sel, font=F['info'], fill=MAGENTA,
           anchor='mm')


def draw_fma(d, cells, changed, frame, fps):
    x0, y0, x1, y1 = RECT['fma']
    cw = (x1 - x0) / 5
    for k in range(1, 5):
        d.line([(S(x0 + k * cw), S(y0)), (S(x0 + k * cw), S(y1))], fill=GRAY, width=S(2))
    for k, txt in enumerate(cells):
        cx = x0 + (k + 0.5) * cw
        d.text((S(cx), S((y0 + y1) / 2)), txt, font=F['fma'], fill=GREEN, anchor='mm')
        if txt and 0 < frame - changed[k] < 4 * fps:
            d.rectangle([S(x0 + k * cw + 6), S(y0 + 4), S(x0 + (k + 1) * cw - 6), S(y1 - 4)], outline=WHITE,
                        width=S(2))


def render(p, i, fps):
    img = Image.new('RGB', (S(W), S(H)), BLACK)
    d = ImageDraw.Draw(img)
    draw_attitude(img, d, p['pitch'][i], p['roll'][i], p['slip'][i], p['fd_pitch'][i], p['fd_roll'][i])
    draw_speed(img, d, p['ias'][i], p['sel_spd'][i], p['mach'][i])
    draw_altitude(img, d, p['alt'][i], p['sel_alt'][i])
    draw_vsi(d, p['vs'][i])
    draw_heading(img, d, p['heading'][i], p['sel_hdg'][i])
    draw_fma(d, p['fma'][i], p['fma_changed'][i], i, fps)
    d.text((S(20), S(28)), 'GS  %3d' % round(p['gs'][i]), font=F['info'], fill=WHITE, anchor='lm')
    d.text((S(20), S(52)), 'TAS %3d' % round(p['tas'][i]), font=F['info'], fill=WHITE, anchor='lm')
    return img.reduce(SS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-o', '--out', required=True, help='output path without extension')
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--turbulence', type=float, default=1.0, help='0 = smooth flight')
    ap.add_argument('--png', type=int, nargs='*', default=[], help='frame numbers to save as PNG')
    ap.add_argument('--raw', action='store_true', help='also write raw rgb24 (<out>.rgb)')
    args = ap.parse_args()

    n = int(round(args.seconds * args.fps))
    p = flight_profile(n, args.fps, args.seed, args.turbulence)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', '%dx%d' % (W, H), '-r', str(args.fps), '-i', '-', '-c:v', 'ffv1', '-level', '3',
                           '-g', '1', '-slices', '4', '-pix_fmt', 'gbrp', args.out + '.mkv'], stdin=subprocess.PIPE)
    raw = open(args.out + '.rgb', 'wb') if args.raw else None
    with open(args.out + '_truth.csv', 'w', newline='') as fcsv:
        wr = csv.writer(fcsv)
        cols = ['t', 'pitch', 'roll', 'heading', 'ias', 'alt', 'vs', 'mach', 'sel_spd', 'sel_alt', 'sel_hdg']
        disp = list(displayed(p, 0).keys())
        wr.writerow(['frame'] + cols + disp + ['fma%d' % k for k in range(1, 6)])
        for i in range(n):
            frame = render(p, i, args.fps)
            buf = frame.tobytes()
            ff.stdin.write(buf)
            if raw:
                raw.write(buf)
            if i in args.png:
                frame.save('%s_f%04d.png' % (args.out, i))
            wr.writerow([i] + ['%.4f' % p[c][i] for c in cols] + list(displayed(p, i).values()) + p['fma'][i])
    ff.stdin.close()
    ff.wait()
    if raw:
        raw.close()
    layout = dict(width=W, height=H, fps=args.fps, frames=n, regions=RECT, readouts=READOUT)
    with open(args.out + '_layout.json', 'w') as f:
        json.dump(layout, f, indent=1)
    print('written: %s.mkv (%d frames, %dx%d, %d fps)' % (args.out, n, W, H, args.fps))


if __name__ == '__main__':
    main()
