"""부드러운(경계 없는) 가이드: 중앙 1/3 그림을 주변색으로 페더링해 '사진'처럼 보이지 않게."""
import sys, numpy as np, cv2
from PIL import Image
import tools
from tools import fit_center, W, H, X0, Y0, CW, CH

CX, CY = W // 2, H // 2


def soft_guide(inner_path, out_path, ramp=150):
    inner = fit_center(Image.open(inner_path).convert('RGB'))
    small = np.asarray(inner.resize((CW, CH), Image.LANCZOS), np.float32)
    a = small
    b = 30
    left = a[:, :b].reshape(-1, 3).mean(0)
    right = a[:, -b:].reshape(-1, 3).mean(0)
    top = a[:b, :].reshape(-1, 3).mean(0)
    bot = a[-b:, :].reshape(-1, 3).mean(0)
    xs = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    ys = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg = ((left[None, None, :] * (1 - xs) + right[None, None, :] * xs) +
          (top[None, None, :] * (1 - ys) + bot[None, None, :] * ys)) / 2.0
    bg = cv2.GaussianBlur(bg.clip(0, 255).astype(np.uint8), (0, 0), 80).astype(np.float32)
    # 내부를 크게 늘인 '연속' 배경: 에지 복제 후 강블러 → 중심부 색이 주변으로 스며든다
    p = int(ramp * 1.6)
    pad = cv2.copyMakeBorder(small, p, p, p, p, cv2.BORDER_REPLICATE)
    big = np.zeros((H, W, 3), np.float32)
    y0, x0 = Y0 - p, X0 - p
    sy = slice(max(0, y0), min(H, y0 + pad.shape[0])); sx = slice(max(0, x0), min(W, x0 + pad.shape[1]))
    big[sy, sx] = pad[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0]
    big_blur = cv2.GaussianBlur(big, (0, 0), 45)
    ys2, xs2 = np.mgrid[0:H, 0:W].astype(np.float32)
    du = np.maximum(np.abs(xs2 - CX) - CW / 2., 0)
    dv = np.maximum(np.abs(ys2 - CY) - CH / 2., 0)
    d = np.sqrt(du ** 2 + dv ** 2)
    alpha = np.clip(1 - d / ramp, 0, 1)[:, :, None] ** 1.4
    canvas = bg * (1 - alpha) + big_blur * alpha
    # 정확한 내부를 얇게(8px)만 덧대어 '중심'을 알려준다
    exact = np.zeros((H, W, 3), np.float32)
    exact[Y0:Y0 + CH, X0:X0 + CW] = small
    m = np.zeros((H, W), np.float32); m[Y0:Y0 + CH, X0:X0 + CW] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), 6)[:, :, None]
    canvas = canvas * (1 - m) + exact * m
    Image.fromarray(canvas.clip(0, 255).astype(np.uint8)).save(out_path)
    return out_path


if __name__ == '__main__':
    print(soft_guide(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 150))
