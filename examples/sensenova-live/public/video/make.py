#!/usr/bin/env python3
"""Generate two silent, original test clips from geometric primitives.

Requires Python 3 and ffmpeg with libx264. No fonts, imported images, audio,
external files, model output, or third-party graphics are used.
"""
from pathlib import Path
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parent
W, H, FPS, SECONDS, S = 768, 432, 12, 8, 2
WW, HH = W * S, H * S


def color(value):
    return bytes.fromhex(value.removeprefix('#'))


def rect(buf, x0, y0, x1, y1, c):
    x0, y0 = max(0, round(x0 * S)), max(0, round(y0 * S))
    x1, y1 = min(WW, round(x1 * S)), min(HH, round(y1 * S))
    if x0 >= x1 or y0 >= y1:
        return
    row = color(c) * (x1 - x0)
    for y in range(y0, y1):
        off = (y * WW + x0) * 3
        buf[off:off + len(row)] = row


def rounded(buf, x0, y0, x1, y1, radius, c):
    x0, y0, x1, y1, radius = [round(v * S) for v in (x0, y0, x1, y1, radius)]
    radius = min(radius, (x1-x0)//2, (y1-y0)//2)
    rgb = color(c)
    for y in range(max(0, y0), min(HH, y1)):
        offset = 0
        if y < y0 + radius:
            dy = y0 + radius - y - .5
            offset = math.ceil(radius - math.sqrt(max(0, radius*radius - dy*dy)))
        elif y >= y1 - radius:
            dy = y - (y1 - radius) + .5
            offset = math.ceil(radius - math.sqrt(max(0, radius*radius - dy*dy)))
        left, right = max(0, x0 + offset), min(WW, x1 - offset)
        if left < right:
            row = rgb * (right - left)
            off = (y * WW + left) * 3
            buf[off:off + len(row)] = row


def circle(buf, cx, cy, radius, c):
    rounded(buf, cx-radius, cy-radius, cx+radius, cy+radius, radius, c)


def triangle(buf, points, c):
    pts = [(round(x*S), round(y*S)) for x, y in points]
    rgb = color(c)
    for y in range(max(0,min(p[1] for p in pts)), min(HH,max(p[1] for p in pts)+1)):
        crosses = []
        for (x1,y1),(x2,y2) in zip(pts, pts[1:]+pts[:1]):
            if y1 != y2 and min(y1,y2) <= y < max(y1,y2):
                crosses.append(x1 + (y-y1)*(x2-x1)/(y2-y1))
        if len(crosses) >= 2:
            left, right = max(0, math.ceil(min(crosses))), min(WW, math.floor(max(crosses))+1)
            if left < right:
                row = rgb * (right-left)
                off = (y*WW+left)*3
                buf[off:off+len(row)] = row


def background():
    b = bytearray(color('#e9eef1') * (WW*HH))
    # Pale grid creates a precise, original instrument-panel feel.
    for x in range(0, W, 32): rect(b,x,0,x+1,H,'#dce5e9')
    for y in range(0, H, 32): rect(b,0,y,W,y+1,'#dce5e9')
    # Main well and soft geometric shadow.
    rounded(b,25,40,745,405,21,'#c5d1d6')
    rounded(b,24,32,744,397,21,'#ffffff')
    rounded(b,36,45,732,385,15,'#f5f8f8')
    # A top status strip. Its circular indicator is drawn per frame.
    rounded(b,54,59,714,126,12,'#e2eaec')
    rounded(b,65,70,175,115,8,'#273a45')
    # Empty square and bars are purely decorative geometry, no lettering.
    rounded(b,186,70,495,115,8,'#f7faf9')
    rect(b,202,83,311,89,'#b5c9cd'); rect(b,202,96,388,102,'#d0dfe1')
    rounded(b,507,70,650,115,8,'#f7faf9')
    rect(b,522,83,565,89,'#b5c9cd'); rect(b,522,96,625,102,'#d0dfe1')
    rounded(b,654,65,708,120,10,'#273a45')
    # Travel lane with tick marks and an amber safety crossing.
    rounded(b,54,151,714,344,16,'#d5e1e4')
    rounded(b,64,161,704,334,13,'#fbfdfc')
    rect(b,80,231,688,233,'#d0dddd')
    for x in range(88,680,32):
        rect(b,x,177,x+2,187,'#aebfc3'); rect(b,x,308,x+2,318,'#aebfc3')
    rect(b,380,163,388,331,'#dba935')
    # End docks are visually distinct to make motion direction obvious.
    rounded(b,76,189,117,296,8,'#aec0c5')
    rounded(b,82,196,111,289,5,'#e7eef0')
    rounded(b,650,189,691,296,8,'#aec0c5')
    rounded(b,656,196,685,289,5,'#e7eef0')
    rect(b,58,357,710,359,'#dbe5e6')
    for i, tone in enumerate(('#1d6e80','#55a0a9','#b1cbd0','#dbe8e9')):
        circle(b,66+i*18,370,4,tone)
    return b


def frame(base, t, reverse, warn):
    b = base.copy()
    # Signalling lamp: an unambiguous dark-to-red change in only clip A.
    circle(b,681,92,21,'#11252f')
    if warn and 2.5 <= t < 5.0:
        circle(b,681,92,17,'#e34a40'); circle(b,675,86,5,'#ffb5a5')
    else:
        circle(b,681,92,17,'#64777b'); circle(b,675,86,5,'#91a1a1')
    # A top-down mobile robot glides along the lane. It has two wheels,
    # an asymmetric white nose and a large blue body; no brand or labels.
    f = t/SECONDS
    cx = 614 - 460*f if reverse else 154 + 460*f
    cy = 247
    rounded(b,cx-57,cy-45,cx+61,cy+52,14,'#b4c5c7')
    rounded(b,cx-55,cy-49,cx+57,cy+48,15,'#163745')
    rounded(b,cx-48,cy-42,cx+50,cy+40,12,'#13879a')
    rounded(b,cx-42,cy-36,cx+44,cy+34,10,'#41afba')
    rounded(b,cx-54,cy-35,cx-46,cy-12,3,'#172d37')
    rounded(b,cx+48,cy-35,cx+56,cy-12,3,'#172d37')
    rounded(b,cx-54,cy+8,cx-46,cy+31,3,'#172d37')
    rounded(b,cx+48,cy+8,cx+56,cy+31,3,'#172d37')
    rounded(b,cx-23,cy-21,cx+24,cy+19,8,'#e7f7f4')
    circle(b,cx-9,cy-2,5,'#174a59'); circle(b,cx+10,cy-2,5,'#174a59')
    if reverse:
        triangle(b,[(cx-43,cy),(cx-30,cy-9),(cx-30,cy+9)],'#f4ffff')
    else:
        triangle(b,[(cx+45,cy),(cx+32,cy-9),(cx+32,cy+9)],'#f4ffff')
    return b


def encode(name, reverse, warn, time_reverse=False):
    output = ROOT/name
    command = ['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
               '-video_size',f'{WW}x{HH}','-framerate',str(FPS),'-i','-',
               '-vf',f'scale={W}:{H}:flags=lanczos','-an','-c:v','libx264',
               '-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    base = background()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i in range(FPS*SECONDS):
            t = (FPS*SECONDS - 1 - i)/FPS if time_reverse else i/FPS
            proc.stdin.write(frame(base,t,reverse,warn))
        proc.stdin.close()
        code = proc.wait()
        if code: raise SystemExit(f'ffmpeg failed with {code}')
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait()
    print(output, flush=True)


def main():
    encode('robot-right-alert.mp4', False, True)
    encode('robot-reversed-alert.mp4', False, True, time_reverse=True)
    metadata = {
        'version': 1, 'fps': FPS, 'frame_count': FPS*SECONDS, 'duration_seconds': SECONDS,
        'dimensions': [W,H], 'audio': False,
        'clips': [
            {'file':'robot-right-alert.mp4','events':[
                {'description':'The blue mobile robot moves from left to right','start_seconds':0.0,'end_seconds':8.0},
                {'description':'The status lamp is red','start_seconds':2.5,'end_seconds':5.0},
                {'description':'A person enters the scene','present':False},
            ]},
            {'file':'robot-reversed-alert.mp4','events':[
                {'description':'The blue mobile robot moves from right to left','start_seconds':0.0,'end_seconds':8.0},
                {'description':'The status lamp is red','start_seconds':3.0,'end_seconds':5.5},
                {'description':'A person enters the scene','present':False},
            ]},
        ],
        'interval_convention':'Half-open intervals [start,end); each displayed frame occupies 1/12 second. The final displayed frame begins at 7.9166667 seconds.'
    }
    (ROOT/'ground-truth.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__ == '__main__': main()
