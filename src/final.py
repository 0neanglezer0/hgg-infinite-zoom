#!/usr/bin/env python3
"""최종 조립: 톤 리프트 + 디테일 스왑 + 페더로 중앙 1/3 합성."""
import numpy as np, cv2, sys
from PIL import Image
import tools
from tools import fit_center, W, H, X0, Y0, CW, CH

CX, CY = W // 2, H // 2
PAD = 70


def load(p):
    return np.asarray(fit_center(Image.open(p).convert('RGB')), np.float32)


def paste(outer_p, inner_p, out_p, ramp=110, feather=26, lift=1.0, swap=True, inner_arr=None):
    scene = load(outer_p)
    if inner_arr is None:
        inner = load(inner_p)
    else:
        inner = inner_arr
    inner = cv2.resize(inner, (CW, CH), interpolation=cv2.INTER_AREA)
    band = np.zeros((CH, CW), bool); k = 26
    band[:k, :] = True; band[-k:, :] = True; band[:, :k] = True; band[:, -k:] = True
    ie = inner[band].mean(0)
    ring = np.zeros((H, W), bool)
    ring[Y0 - 10:Y0 + CH + 10, X0 - 10:X0 + CW + 10] = True
    ring[Y0:Y0 + CH, X0:X0 + CW] = False
    oe = scene[ring].mean(0)
    yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
    ins = np.minimum(CW / 2. - np.abs(xx - CW / 2.), CH / 2. - np.abs(yy - CH / 2.))
    f = (np.clip(1 - ins / ramp, 0, 1) ** 1.1)[:, :, None]
    inner_l = inner + (oe - ie) * f * lift
    pad = cv2.copyMakeBorder(inner_l, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    big = np.zeros((H, W, 3), np.float32)
    big[Y0 - PAD:Y0 - PAD + pad.shape[0], X0 - PAD:X0 - PAD + pad.shape[1]] = pad
    if swap:
        hh = scene - cv2.GaussianBlur(scene, (0, 0), 3.0)
        hp = np.zeros((H, W, 3), np.float32)
        hp[Y0:Y0 + CH, X0:X0 + CW] = hh[Y0:Y0 + CH, X0:X0 + CW]
        big = big + hp
    m = np.zeros((H, W), np.float32); m[Y0:Y0 + CH, X0:X0 + CW] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), feather)[:,:,None]
    out = scene * (1 - m) + big * m
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(out_p)
    return out_p


if __name__ == '__main__':
    print(paste(*sys.argv[1:4]))
