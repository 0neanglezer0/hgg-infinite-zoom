#!/usr/bin/env python3
"""HGG 무한 줌 v4 — 4K(2160×3840) 재조립.

1080 판(tools.py + final.py + assemble.py)의 파이프라인을 4K 로 옮긴 것.
  · 원본 raw(941×1672) → 2160×3840 고품질 리샘플(LANCZOS4) + L채널 미세 샤프닝
  · 장면 k 정중앙 1/3(720×1280) = 장면 k+1 축소본 → 3^f 확대 시 경계에서 배율이 맞물린다
  · 역순 연쇄(5→1) 합성 2패스로 정합 수렴

사용:
  python3 build_4k.py up            # raw → up/*_4k.png (캐시, 이미 있으면 건너뜀)
  python3 build_4k.py chain         # up/* → zoom4k/zoom_0N.png (2160×3840)
  python3 build_4k.py avif [q]      # zoom4k/*.png → site/img/*.avif
  python3 build_4k.py measure       # 체인 정합(중앙 1/3 vs 다음 장면) 실측
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

# ── 기준 해상도 (1080 판의 정확히 2배) ─────────────────────────────
W, H = 2160, 3840
CW, CH = W // 3, H // 3              # 720 × 1280
X0, Y0 = (W - CW) // 2, (H - CH) // 2  # 720, 1280
K = W / 1080.0                        # 스케일 배수 = 2

# 1080 판 파라미터를 픽셀 스케일만 바꿔 유지
RAMP = int(round(120 * K))            # 240
FEATHER = int(round(26 * K))          # 52
PAD = int(round(260 * K))             # 520
HFSIG = 3.0 * K                       # 디테일 스왑 시그마 6.0
BAND = int(round(26 * K))             # 테두리 띠 52

# 장면(바깥 → 안) : 파일명, 1080 판에서 쓰인 원본과 동일
OUTER = [
    ('zoom_01', 'scene_01_raw4.png'),
    ('zoom_02', 'scene_02_raw.png'),
    ('zoom_03', 'scene_03_raw2.png'),
    ('zoom_04', 'scene_04_shift.png'),
]
ROOM = 'room_reframe.png'             # 장면 5(가장 안쪽 방) — 루프를 닫는 재구도 컷
UP_DIR = 'up'
OUT_DIR = 'zoom4k'

# 업스케일 샤프닝: 941→2160(2.3배) 리샘플의 뭉갬만 살짝 되돌린다(과샤프 금지)
SHARP_AMOUNT = 0.45
SHARP_SIGMA = 1.9


def fit_center_img(im, w=W, h=H):
    """9:16 중앙 크롭 후 (w,h) 로 리사이즈."""
    tgt = w / h
    sw, sh = im.size
    if sw / sh > tgt:
        nw = int(round(sh * tgt)); x = (sw - nw) // 2
        im = im.crop((x, 0, x + nw, sh))
    else:
        nh = int(round(sw / tgt)); y = (sh - nh) // 2
        im = im.crop((0, y, sw, y + nh))
    return im.resize((w, h), Image.LANCZOS)


def load(p):
    return np.asarray(fit_center_img(Image.open(p).convert('RGB')), np.float32)


def unsharp_l(img_u8, amount=SHARP_AMOUNT, sigma=SHARP_SIGMA):
    """LAB 밝기 채널만 언샤프 — 색 번짐(할레이션) 없이 미세 대비만 복원."""
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    lf = l.astype(np.float32)
    blur = cv2.GaussianBlur(lf, (0, 0), sigma)
    l2 = np.clip(lf + amount * (lf - blur), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def upscale(src, dst, amount=SHARP_AMOUNT, sigma=SHARP_SIGMA):
    im = Image.open(src).convert('RGB')
    big = np.asarray(fit_center_img(im), np.uint8)          # 2160×3840 LANCZOS
    out = unsharp_l(big, amount, sigma)
    Image.fromarray(out).save(dst)
    return dst


def up_all():
    os.makedirs(UP_DIR, exist_ok=True)
    jobs = [p for _, p in OUTER] + [ROOM]
    for p in jobs:
        dst = os.path.join(UP_DIR, os.path.splitext(p)[0] + '_4k.png')
        if os.path.exists(dst):
            print('skip', dst)
            continue
        upscale(p, dst)
        print('up  ', p, '->', dst)


def up_path(name):
    return os.path.join(UP_DIR, os.path.splitext(name)[0] + '_4k.png')


def load_small(p):
    """안쪽 장면 → 정확히 720×1280 (셰이더가 중심 1/3 을 축소해 보여주는 크기)."""
    return np.asarray(fit_center_img(Image.open(p).convert('RGB'), CW, CH), np.float32)


def paste_center(outer_p, inner_p, out_p, ramp=RAMP, feather=FEATHER, lift=True):
    """바깥 장면 정중앙 1/3(720×1280)을 안쪽 장면 축소본으로 교체.

    (1) 붙이는 그림 테두리를 바깥 링 색으로 '톤 리프트'(중심으로 갈수록 0)
    (2) 바깥 장면의 고주파(종이 결·필름 그레인)를 안쪽에 '디테일 스왑'
    (3) 52px 페더 블렌드 — 경계선 없이
    """
    scene = load(outer_p)
    inner = load_small(inner_p)

    # 띠 색 비교
    band = np.zeros((CH, CW), bool); k = BAND
    band[:k, :] = True; band[-k:, :] = True; band[:, :k] = True; band[:, -k:] = True
    ie = inner[band].mean(0)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    du = np.maximum(np.abs(xs - X0 - CW / 2.0) - CW / 2.0, 0)
    dv = np.maximum(np.abs(ys - Y0 - CH / 2.0) - CH / 2.0, 0)
    d = np.sqrt(du ** 2 + dv ** 2)
    ring = (d > 2 * K) & (d < 34 * K)
    oe = scene[ring].mean(0)
    del du, dv, d, ring, ys, xs

    tinted = inner
    if lift:
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
        ins = np.minimum(CW / 2.0 - np.abs(xx - CW / 2.0), CH / 2.0 - np.abs(yy - CH / 2.0))
        f = (np.clip(1 - ins / ramp, 0, 1) ** 1.1)[:, :, None]
        tinted = inner + (oe - ie) * f
        del yy, xx, ins, f

    # 복제 패딩 + 페더
    pad = cv2.copyMakeBorder(tinted, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    big = np.zeros((H, W, 3), np.float32)
    y0, x0 = Y0 - PAD, X0 - PAD
    sy = slice(max(0, y0), min(H, y0 + pad.shape[0])); sx = slice(max(0, x0), min(W, x0 + pad.shape[1]))
    big[sy, sx] = pad[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0]
    del pad, sy, sx

    # 디테일 스왑: 바깥 장면의 고주파를 중앙에 얹어 재질을 이어 준다
    base = cv2.GaussianBlur(scene.astype(np.uint8), (0, 0), HFSIG).astype(np.float32)
    hp = scene - base
    del base
    big[Y0:Y0 + CH, X0:X0 + CW] += hp[Y0:Y0 + CH, X0:X0 + CW]
    del hp

    m = np.zeros((H, W), np.float32); m[Y0:Y0 + CH, X0:X0 + CW] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), feather)[:, :, None]
    out = scene * (1 - m) + big * m
    del scene, big, m, tinted, inner
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(out_p)
    return dict(inner_edge=ie.round(1).tolist(), outer_ring=oe.round(1).tolist())


def chain(passes=2):
    """역순 연쇄 합성. 1패스로는 중심 재귀가 한 바퀴 안에서 수렴하지 않으므로 2패스."""
    os.makedirs(OUT_DIR, exist_ok=True)
    outer_files = {'zoom_05': up_path(ROOM)}
    outer_files.update({n: up_path(f) for n, f in OUTER})
    inner_of = {'zoom_05': 'zoom_01', 'zoom_04': 'zoom_05', 'zoom_03': 'zoom_04',
                'zoom_02': 'zoom_03', 'zoom_01': 'zoom_02'}
    order = ['zoom_05', 'zoom_04', 'zoom_03', 'zoom_02', 'zoom_01']
    # 씨앗: 1패스의 zoom_05 가 참조할 zoom_01 = 바깥 장면 원본
    seed = os.path.join(OUT_DIR, 'zoom_01.png')
    if not os.path.exists(seed):
        Image.open(up_path('scene_01_raw4.png')).save(seed)
        print('seed zoom_01 <- up/scene_01_raw4_4k.png', flush=True)
    for p in range(passes):
        # 5 → 4 → 3 → 2 → 1 (안쪽부터 바깥으로), 같은 패스 안에서 결과가 다음 단계로 이어진다
        for name in order:
            paste_center(outer_files[name], os.path.join(OUT_DIR, inner_of[name] + '.png'),
                         os.path.join(OUT_DIR, name + '.png'))
            print(f'pass{p + 1} {name} <- {inner_of[name]} center', flush=True)
    for name in order:
        print(name, os.path.getsize(os.path.join(OUT_DIR, name + '.png')))


def avif(quality=74, speed=4):
    os.makedirs('site/img', exist_ok=True)
    for i in range(1, 6):
        src = os.path.join(OUT_DIR, f'zoom_0{i}.png')
        dst = os.path.join('site/img', f'zoom_0{i}.avif')
        im = Image.open(src).convert('RGB')
        im.save(dst, quality=quality, speed=speed, subsampling='4:2:0')
        print(dst, im.size, f'{os.path.getsize(dst) / 1024:.0f}KB')


def measure():
    z = {i: load(os.path.join(OUT_DIR, f'zoom_0{i}.png')) for i in range(1, 6)}
    for i in range(1, 6):
        j = i % 5 + 1
        c = z[i][Y0:Y0 + CH, X0:X0 + CW]
        n = cv2.resize(z[j], (CW, CH), interpolation=cv2.INTER_AREA)
        print(f'zoom_0{i} 중심 vs zoom_0{j}: {abs(c - n).mean() / 255:.4f}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'up'
    if cmd == 'up':
        up_all()
    elif cmd == 'chain':
        chain()
    elif cmd == 'avif':
        avif(int(sys.argv[2]) if len(sys.argv) > 2 else 74)
    elif cmd == 'measure':
        measure()
    else:
        raise SystemExit(__doc__)
