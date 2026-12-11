#!/usr/bin/env python3
"""가이드 생성 / 중앙 합성 도구. 1080x1920 (9:16) 기준, 중앙 360x640 = 1/3."""
import sys, numpy as np
from PIL import Image, ImageFilter

W, H = 1080, 1920
CW, CH = W // 3, H // 3          # 360 x 640
X0, Y0 = (W - CW) // 2, (H - CH) // 2   # 360, 640


def load(p):
    return Image.open(p).convert('RGB')


def fit_center(im):
    """9:16 으로 크롭(중앙) 후 1080x1920 로 리사이즈."""
    tgt = W / H
    w, h = im.size
    if w / h > tgt:                     # 너무 넓으면 좌우 크롭
        nw = int(round(h * tgt)); x = (w - nw) // 2
        im = im.crop((x, 0, x + nw, h))
    else:                               # 너무 길면 상하 크롭
        nh = int(round(w / tgt)); y = (h - nh) // 2
        im = im.crop((0, y, w, y + nh))
    return im.resize((W, H), Image.LANCZOS)


def guide(inner_path, out_path):
    """중앙 1/3 에 내부 그림을 놓고, 바깥은 안쪽 가장자리 색으로 채운 가이드."""
    inner = load(inner_path)
    small = fit_center(inner).resize((CW, CH), Image.LANCZOS)
    a = np.asarray(small, dtype=np.float32)
    b = 26
    left = a[:, :b].reshape(-1, 3).mean(0)
    right = a[:, -b:].reshape(-1, 3).mean(0)
    top = a[:b, :].reshape(-1, 3).mean(0)
    bot = a[-b:, :].reshape(-1, 3).mean(0)
    xs = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    ys = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    horiz = left[None, None, :] * (1 - xs) + right[None, None, :] * xs
    vert = top[None, None, :] * (1 - ys) + bot[None, None, :] * ys
    bg = (horiz + vert) / 2.0
    bg = 0.72 * bg + 0.28 * np.asarray(Image.fromarray(bg.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(90)), dtype=np.float32)
    # 아주 옅은 노이즈로 '단색 판' 느낌 완화
    rng = np.random.default_rng(7)
    bg = bg + rng.normal(0, 1.6, (H, W, 1))
    canvas = Image.fromarray(bg.clip(0, 255).astype(np.uint8))
    canvas.paste(small, (X0, Y0))
    canvas.save(out_path)
    return out_path


def composite(outer_path, inner_path, out_path, feather=18, poisson=True):
    """바깥 그림의 중앙 1/3 을 내부 그림 축소본으로 교체.
    - Poisson(seamlessClone): 경계선 없이 색을 맞춰 넣는다.
    - 실패/불가 시: feather 알파 블렌딩."""
    outer = fit_center(load(outer_path))
    small = fit_center(inner_path).resize((CW, CH), Image.LANCZOS)
    o = np.asarray(outer)
    s = np.asarray(small)
    mask = np.zeros((H, W), np.uint8)
    mask[Y0:Y0 + CH, X0:X0 + CW] = 255
    if poisson:
        try:
            import cv2
            center = (W // 2, H // 2)
            out = cv2.seamlessClone(s[:, :, ::-1].copy(), o[:, :, ::-1].copy(), mask, center, cv2.NORMAL_CLONE)
            res = Image.fromarray(out[:, :, ::-1])
            res.save(out_path)
            return out_path, 'poisson'
        except Exception as e:  # noqa
            print('poisson failed:', e, file=sys.stderr)
    # 알파 블렌딩 + 주변색 게인 매칭
    res = o.astype(np.float32).copy()
    m = np.zeros((H, W), np.float32)
    m[Y0:Y0 + CH, X0:X0 + CW] = 1.0
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(feather)), np.float32) / 255.0
    m3 = m[:, :, None]
    res = res * (1 - m3) + s.astype(np.float32) * m3
    Image.fromarray(res.clip(0, 255).astype(np.uint8)).save(out_path)
    return out_path, 'alpha'


def ringdiff(img_path, inner_path, band=(6, 22)):
    """내부 축소본과 바깥 그림 중앙영역의 경계 띠 차이(0~1), 그리고 경계선 급변 스파이크."""
    o = np.asarray(fit_center(load(img_path)), np.float32)
    s = np.asarray(fit_center(load(inner_path)).resize((CW, CH), Image.LANCZOS), np.float32)
    c = o[Y0:Y0 + CH, X0:X0 + CW]
    d = np.abs(c - s).mean(2)
    a, b = band
    ring = np.zeros_like(d, bool)
    ring[a:b, :] = True; ring[-b:-a, :] = True
    ring[:, a:b] = True; ring[:, -b:-a] = True
    inner = np.zeros_like(d, bool); inner[a + 4:b + 30, a + 4:b + 30] = True
    # 경계선 스파이크: 경계 바로 안/밖 세로줄 평균
    left_in = o[Y0 + 40:Y0 + CH - 40, X0 + 2:X0 + 6].mean()
    left_out = o[Y0 + 40:Y0 + CH - 40, X0 - 6:X0 - 2].mean()
    return dict(mean_all=float(d.mean() / 255), mean_ring=float(d[ring].mean() / 255),
                edge_step=float(abs(left_in - left_out) / 255))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'guide':
        print(guide(sys.argv[2], sys.argv[3]))
    elif cmd == 'comp':
        print(composite(sys.argv[2], sys.argv[3], sys.argv[4], poisson=(len(sys.argv) < 6 or sys.argv[5] != 'alpha')))
    elif cmd == 'ring':
        print(ringdiff(sys.argv[2], sys.argv[3]))
    elif cmd == 'fit':
        fit_center(load(sys.argv[2])).save(sys.argv[3])
