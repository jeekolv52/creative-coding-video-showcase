"""将刺猬 6 格停车表演动作表精准切格、全透抠蓝幕（含车轮辐条与车架封闭区，保护青绿帽/裤）
并按自行车双轮外沿与接地基线像素级对齐到纸偶_v2.py 的标准画布 (W*S, H*S)。"""
from pathlib import Path
from collections import deque
import numpy as np
from PIL import Image, ImageFilter

from 纸偶_v2 import puppet, W, H, S, REAR, FRONT, RADIUS, LANCZOS

V2_ASSETS = Path('../assets/v2')
POSE_NAMES = [
    'pose_0_reach',
    'pose_1_stow',
    'pose_2_thanks',
    'pose_3_startle',
    'pose_4_blush',
    'pose_5_wave',
]


def cutout_cobalt(im_rgba: Image.Image) -> Image.Image:
    """抠除钴蓝背景（外缘 flood-fill + 内部纯蓝封闭区如辐条/车架空隙），严格保护青绿帽子与裤子。"""
    arr = np.asarray(im_rgba.convert('RGBA'), dtype=np.float32)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3]
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # 从四边采样钴蓝幕基准色
    border = np.concatenate([
        rgb[0:6, :, :].reshape(-1, 3),
        rgb[-6:, :, :].reshape(-1, 3),
        rgb[:, 0:6, :].reshape(-1, 3),
        rgb[:, -6:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)

    # 1) 外缘 flood-fill
    seed = dist < 88.0
    outer = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if seed[0, x]:
            outer[0, x] = True; q.append((0, x))
        if seed[h - 1, x]:
            outer[h - 1, x] = True; q.append((h - 1, x))
    for y in range(h):
        if seed[y, 0] and not outer[y, 0]:
            outer[y, 0] = True; q.append((y, 0))
        if seed[y, w - 1] and not outer[y, w - 1]:
            outer[y, w - 1] = True; q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not outer[ny, nx] and seed[ny, nx]:
                outer[ny, nx] = True
                q.append((ny, nx))

    # 2) 内部封闭纯钴蓝区（车轮辐条间、车架三角内、手腿间隙）：
    # 钴蓝幕特征：B 显著高于 G（>32）且显著高于 R（>75），距离背景色 < 92；
    # 刺猬帽/裤是偏青绿 (G >= B 或 B-G < 18)，绝不会被误伤！
    inner_blue = (~outer) & (dist < 92.0) & ((b - g) > 32.0) & ((b - r) > 75.0)
    bg_mask = outer | inner_blue

    bg_dil = np.asarray(Image.fromarray(bg_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0

    alpha = np.full((h, w), 255.0, dtype=np.float32)
    thresh, feather = 56.0, 34.0
    alpha[bg_mask & (dist <= thresh)] = 0.0
    trans = bg_dil & (dist > thresh) & (dist < thresh + feather)
    alpha[trans] = np.clip((dist[trans] - thresh) / feather, 0.0, 1.0) * 255.0
    trans2 = bg_mask & (dist > thresh)
    alpha[trans2] = np.minimum(alpha[trans2], np.clip((dist[trans2] - thresh) / (feather * 0.8), 0.0, 1.0) * 255.0)

    # 边缘去蓝溢色（仅在贴近透明背景的边界带执行）
    edge = bg_dil & (alpha > 0) & (alpha < 252)
    out_rgb = rgb.copy()
    cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 1])
    excess = np.maximum(0.0, out_rgb[:, :, 2] - cap)
    out_rgb[edge, 2] -= excess[edge] * 0.88

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    a_im = Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
    out[:, :, 3] = np.asarray(a_im)
    res = Image.fromarray(out)
    bbox = res.getchannel('A').point(lambda v: 255 if v > 15 else 0).getbbox()
    if bbox:
        res = res.crop(bbox)
    return res


def measure_wheels(im: Image.Image):
    """测量图像下半部（自行车双轮区域）的最左 x、最右 x 和最底接地 y，用于像素级跨帧对齐。"""
    a = np.asarray(im.getchannel('A'))
    h, w = a.shape
    # 取底部 34% 区域（纯双轮所在行）
    band = a[round(h * 0.68):, :] > 120
    ys, xs = np.where(band)
    y_bot = round(h * 0.68) + int(ys.max())
    x_left = int(xs.min())
    x_right = int(xs.max())
    return x_left, x_right, y_bot


def align_to_puppet_canvas(im: Image.Image, ref_xl: int, ref_xr: int, ref_yb: int) -> Image.Image:
    xl, xr, yb = measure_wheels(im)
    span = max(1, xr - xl)
    ref_span = ref_xr - ref_xl
    scale = ref_span / span
    nw, nh = round(im.width * scale), round(im.height * scale)
    scaled = im.resize((nw, nh), LANCZOS)
    sxl, sxr, syb = round(xl * scale), round(xr * scale), round(yb * scale)
    # 放入与纸偶_v2.py 完全相同尺寸 (W*S, H*S) 的画布，车轮严丝合缝对齐！
    canvas = Image.new('RGBA', (W * S, H * S))
    dx = ref_xl - sxl
    dy = ref_yb - syb
    # 允许上方略有溢出时自动裁切不越界
    sx0 = max(0, -dx)
    sy0 = max(0, -dy)
    dx0 = max(0, dx)
    dy0 = max(0, dy)
    sx1 = min(nw, canvas.width - dx)
    sy1 = min(nh, canvas.height - dy)
    canvas.alpha_composite(scaled.crop((sx0, sy0, sx1, sy1)), (dx0, dy0))
    return canvas


def main():
    raw_path = V2_ASSETS / 'hedgehog_sheet_raw.png'
    sheet = Image.open(raw_path).convert('RGBA')
    sw, sh = sheet.size
    print('Loaded sheet:', sw, sh)

    # 先测量纸偶_v2.py 基准骑行帧的精确双轮外沿和接地线
    ref_pup = puppet(0.4, 0.4, bag_letters=1)
    ref_xl, ref_xr, ref_yb = measure_wheels(ref_pup)
    print(f'Reference puppet wheel box: xl={ref_xl}, xr={ref_xr}, span={ref_xr - ref_xl}, y_bot={ref_yb}')

    cw, ch = sw // 3, sh // 2
    aligned_list = []
    for idx, name in enumerate(POSE_NAMES):
        col, row = idx % 3, idx // 3
        cell = sheet.crop((col * cw, row * ch, (col + 1) * cw, (row + 1) * ch))
        cut = cutout_cobalt(cell)
        aligned = align_to_puppet_canvas(cut, ref_xl, ref_xr, ref_yb)
        out_p = V2_ASSETS / f'{name}.png'
        aligned.save(out_p)
        aligned_list.append((name, aligned))
        print(f'Saved {name}.png (cut={cut.size}, aligned={aligned.size})')

    # 生成深蓝底 + 半透明红车轮基准叠影质检图，亲眼核验 0 蓝边 & 0 跳车！
    tw, th = 360, 350
    board = Image.new('RGBA', (tw * 3, th * 2), (40, 44, 66, 255))
    ref_small = ref_pup.resize((tw, th), LANCZOS)
    # 淡红半透明基准车轮廓，用来检验每一格车轮是否纹丝不动重合
    ref_ghost = ref_small.copy()
    ga = np.asarray(ref_ghost.getchannel('A'), dtype=np.float32) * 0.25
    ref_ghost.putalpha(Image.fromarray(ga.astype(np.uint8)))
    for i, (name, im) in enumerate(aligned_list):
        col, row = i % 3, i // 2
        px, py = (i % 3) * tw, (i // 3) * th
        board.alpha_composite(ref_ghost, (px, py))
        board.alpha_composite(im.resize((tw, th), LANCZOS), (px, py))
    board.convert('RGB').save('./artifacts/scratch/sheet_aligned_check.jpg', quality=92)
    print('Saved sheet_aligned_check.jpg')


if __name__ == '__main__':
    main()
