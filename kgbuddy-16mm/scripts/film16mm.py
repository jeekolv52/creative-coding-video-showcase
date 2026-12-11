"""16mm 复古科学胶片光学管线（公共模块）。
提供统一的地平弧线坐标、胶片影调、Halation 红光晕、光学微色散、有机银盐颗粒、门框微颤与暗角。
"""
import math
import numpy as np
from PIL import Image, ImageFilter

W, H, FPS = 1920, 1080, 25

# 全片统一平缓地平弧线：中点在 y=612 (56.7%)，两端缓降至 y=772 (71.5%)
ARC_Y0 = 612.0
ARC_DROP = 160.0

def arc_y(x):
    u = (x - W / 2.0) / (W / 2.0)
    return ARC_Y0 + ARC_DROP * (u * u)

def arc_slope(x):
    u = (x - W / 2.0) / (W / 2.0)
    return 2.0 * ARC_DROP * u / (W / 2.0)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
RN2 = ((XX - W / 2.0) / (W / 2.0)) ** 2 + ((YY - H / 2.0) / (H / 2.0)) ** 2

def ease_in_out(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

def ease_out(u):
    u = np.clip(u, 0.0, 1.0)
    return 1.0 - (1.0 - u) ** 3

def _blur_rgb(arr, radius):
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, dtype=np.float32) / 255.0

def _blur_gray(arr, radius):
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, dtype=np.float32) / 255.0

def _shift_channel(ch, dx, dy):
    pad = 4
    p = np.pad(ch, ((pad, pad), (pad, pad)), mode="edge")
    im = Image.fromarray((np.clip(p, 0.0, 1.0) * 255.0).astype(np.uint8))
    shifted = im.transform((W + pad * 2, H + pad * 2), Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)
    arr = np.asarray(shifted, dtype=np.float32) / 255.0
    return arr[pad:pad + H, pad:pad + W]

def process_16mm(
    img,
    frame_idx,
    grain_amt=0.030,
    halation_amt=0.18,
    chroma_shift=0.75,
    softness=0.45,
    vignette_amt=0.22,
    lift=(0.022, 0.019, 0.017),
    weave_px=0.42,
    flicker_amt=0.008,
    seed_offset=0,
):
    """输入 float32 [H, W, 3] in [0, 1]，输出 16mm 光学胶片处理后的 float32 [H, W, 3]。"""
    rng = np.random.default_rng(20261210 + seed_offset * 1000 + frame_idx * 37)
    x = np.clip(img.astype(np.float32), 0.0, 1.0)

    # 1. 极微弱胶片门框微颤 (Gate Weave, 边缘复制防黑边)
    if weave_px > 0:
        wx = float(rng.normal(0.0, weave_px * 0.55))
        wy = float(rng.normal(0.0, weave_px * 0.55))
        pad = 4
        xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        im_w = Image.fromarray((xp * 255.0).astype(np.uint8))
        im_w = im_w.transform((W + pad * 2, H + pad * 2), Image.AFFINE, (1, 0, wx, 0, 1, wy), resample=Image.BICUBIC)
        x = (np.asarray(im_w, dtype=np.float32) / 255.0)[pad:pad + H, pad:pad + W]

    # 2. 老镜头轻微光学柔焦 + 边缘色散
    if softness > 0:
        soft = _blur_rgb(x, softness)
        x = x * 0.62 + soft * 0.38

    if chroma_shift > 0:
        # 仅在离中心越远的地方显现微弱色散
        edge_w = np.clip(RN2 * 0.75, 0.15, 1.0)
        r_sh = _shift_channel(x[..., 0], chroma_shift, 0.15)
        b_sh = _shift_channel(x[..., 2], -chroma_shift * 0.85, -0.15)
        x[..., 0] = x[..., 0] * (1.0 - edge_w * 0.65) + r_sh * (edge_w * 0.65)
        x[..., 2] = x[..., 2] * (1.0 - edge_w * 0.65) + b_sh * (edge_w * 0.65)

    # 3. 16mm Halation（红橙片基散射光晕）
    if halation_amt > 0:
        lum = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
        hi = np.clip((lum - 0.68) / 0.32, 0.0, 1.0) ** 1.6
        # 高反差边缘也产生微量暖光散射
        h_small = _blur_gray(hi, 3.5)
        h_wide = _blur_gray(hi, 16.0)
        halo = (h_small * 0.55 + h_wide * 0.45) * halation_amt
        halo_rgb = halo[..., None] * np.array([1.0, 0.34, 0.12], dtype=np.float32)
        x = 1.0 - (1.0 - x) * (1.0 - np.clip(halo_rgb, 0.0, 0.65))

    # 4. 胶片影调：温和 S 曲线 + 暗部轻抬（不死黑）+ 高光柔和滚落
    # Filmic roll-off
    x = x * (1.0 + 0.14 * x) / (1.0 + 0.14 * x * x + 0.08)
    x = np.clip(x * 1.06, 0.0, 1.0)
    lift_arr = np.array(lift, dtype=np.float32)[None, None, :]
    x = lift_arr + x * (1.0 - lift_arr * 1.15)

    # 5. 微弱胶片曝光呼吸 (Flicker)
    if flicker_amt > 0:
        fl = 1.0 + float(rng.normal(0.0, flicker_amt))
        x = np.clip(x * fl, 0.0, 1.0)

    # 6. 光学柔和暗角
    if vignette_amt > 0:
        vig = 1.0 - vignette_amt * np.clip(RN2 / 1.85, 0.0, 1.0) ** 1.25
        x = x * vig[..., None]

    # 7. 有机 16mm 银盐颗粒（低分辨率生成再插值形成颗粒团，亮度中灰权重调制）
    if grain_amt > 0:
        gw, gh = W // 2, H // 2
        luma_g = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        chroma_g = rng.normal(0.0, 0.35, (gh, gw, 3)).astype(np.float32)
        g_small = luma_g[..., None] * 0.82 + chroma_g * 0.32
        # 上采样制造 16mm 有机颗粒团
        g_up = np.empty((H, W, 3), dtype=np.float32)
        for c in range(3):
            gi = Image.fromarray(np.clip(g_small[..., c] * 42.0 + 128.0, 0, 255).astype(np.uint8))
            gi = gi.resize((W, H), Image.BILINEAR)
            g_up[..., c] = (np.asarray(gi, dtype=np.float32) - 128.0) / 42.0
        lum = x.mean(axis=2, keepdims=True)
        # 中灰最丰富，暗部/极亮略收敛
        weight = 0.38 + 0.62 * np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0)
        x = x + g_up * (grain_amt * weight)

    return np.clip(x, 0.0, 1.0)
