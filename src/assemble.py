#!/usr/bin/env python3
"""5단계 역순 아웃페인팅 조립 파이프라인.
각 장면의 중앙 1/3 = 다음(안쪽) 장면의 1080x1920 축소본.
경계선이 보이지 않도록: (1) 붙이는 그림의 테두리 띠를 바깥 링 색으로 '리프트',
(2) 26px 페더 블렌드, (3) 중심부 110px 안쪽은 원본 그대로.
"""
import numpy as np, cv2
from PIL import Image
import tools
from tools import fit_center, W, H, X0, Y0, CW, CH

CX, CY = W // 2, H // 2
PAD = 260


def _dist():
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    du = np.maximum(np.abs(xs - CX) - CW / 2., 0)
    dv = np.maximum(np.abs(ys - CY) - CH / 2., 0)
    return np.sqrt(du ** 2 + dv ** 2)


def paste_center(outer_p, inner_p, out_p, ramp=120, feather=26, lift=True):
    scene = np.asarray(fit_center(Image.open(outer_p).convert('RGB')), np.float32)
    inner = np.asarray(fit_center(Image.open(inner_p).convert('RGB'))).astype(np.float32)
    inner = cv2.resize(inner, (CW, CH), interpolation=cv2.INTER_AREA)
    d = _dist()
    # 띠 색
    band = np.zeros((CH, CW), bool); k = 26
    band[:k, :] = True; band[-k:, :] = True; band[:, :k] = True; band[:, -k:] = True
    ie = inner[band].mean(0)
    ring = ((d > 2) & (d < 34))
    oe = scene[ring].mean(0)
    tinted = inner
    if lift:
        delta = (oe - ie)
        yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
        ins = np.minimum(CW / 2. - np.abs(xx - CW / 2.), CH / 2. - np.abs(yy - CH / 2.))
        f = (np.clip(1 - ins / ramp, 0, 1) ** 1.1)[:, :, None]
        tinted = inner + delta * f
    # 패딩(복제) + 페더
    pad = cv2.copyMakeBorder(tinted, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    big = np.zeros((H, W, 3), np.float32)
    y0, x0 = Y0 - PAD, X0 - PAD
    sy = slice(max(0, y0), min(H, y0 + pad.shape[0])); sx = slice(max(0, x0), min(W, x0 + pad.shape[1]))
    big[sy, sx] = pad[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0]
    m = np.zeros((H, W), np.float32); m[Y0:Y0 + CH, X0:X0 + CW] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), feather)[:, :, None]
    # 페더 바깥쪽은 복제 패딩(테두리 색)이므로 이음매가 부드럽다
    out = scene * (1 - m) + big * m
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(out_p)
    return dict(inner_edge=ie.round(1).tolist(), outer_ring=oe.round(1).tolist())


if __name__ == '__main__':
    import sys
    print(paste_center(sys.argv[1], sys.argv[2], sys.argv[3]))
