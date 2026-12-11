"""切分并对齐 2×2 配角动作表（袋鼠妈妈 4 格取信递信表、外婆装大灰狼 4 格摸头递信表）。
以各格角色右侧躯干边缘与底边平切线作为严格锚点，保证切帧时身体纹丝不动、只有头与手臂灵动表演。"""
from pathlib import Path
from collections import deque
import numpy as np
from PIL import Image, ImageFilter

V2_ASSETS = Path('../assets/v2')
LANCZOS = Image.Resampling.LANCZOS


def cutout_chroma(im_rgba: Image.Image, mode: str = 'blue', clean_wolf_lens: bool = False) -> Image.Image:
    arr = np.asarray(im_rgba.convert('RGBA'), dtype=np.float32)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3]
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    border = np.concatenate([
        rgb[0:6, :, :].reshape(-1, 3),
        rgb[-6:, :, :].reshape(-1, 3),
        rgb[:, 0:6, :].reshape(-1, 3),
        rgb[:, -6:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)

    seed = dist < 85.0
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

    bg_mask = outer.copy()
    if mode == 'blue':
        # 清理封闭纯钴蓝空隙（如手臂与胸口之间）
        inner = (~outer) & (dist < 85.0) & ((b - g) > 32.0) & ((b - r) > 72.0)
        bg_mask |= inner
    elif mode == 'green':
        # 清理封闭纯翠绿空隙（如圆框眼镜内部、手臂腋下空隙）
        inner = (~outer) & (dist < 88.0) & ((g - r) > 30.0) & ((g - b) > 22.0)
        bg_mask |= inner

    bg_dil = np.asarray(Image.fromarray(bg_mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0
    alpha = np.full((h, w), 255.0, dtype=np.float32)
    thresh, feather = 56.0, 34.0
    alpha[bg_mask & (dist <= thresh)] = 0.0
    trans = bg_dil & (dist > thresh) & (dist < thresh + feather)
    alpha[trans] = np.clip((dist[trans] - thresh) / feather, 0.0, 1.0) * 255.0
    trans2 = bg_mask & (dist > thresh)
    alpha[trans2] = np.minimum(alpha[trans2], np.clip((dist[trans2] - thresh) / (feather * 0.8), 0.0, 1.0) * 255.0)

    edge = bg_dil & (alpha > 0) & (alpha < 252)
    out_rgb = rgb.copy()
    if mode == 'blue':
        cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 1])
        out_rgb[edge, 2] -= np.maximum(0.0, out_rgb[:, :, 2] - cap)[edge] * 0.86
    else:
        cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 2])
        out_rgb[edge, 1] -= np.maximum(0.0, out_rgb[:, :, 1] - cap)[edge] * 0.88

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    a_im = Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
    out[:, :, 3] = np.asarray(a_im)
    res = Image.fromarray(out)
    bbox = res.getchannel('A').point(lambda v: 255 if v > 15 else 0).getbbox()
    if bbox:
        res = res.crop(bbox)
    return res


def slice_and_align_2x2(raw_path: Path, prefix: str, mode: str):
    sheet = Image.open(raw_path).convert('RGBA')
    sw, sh = sheet.size
    cw, ch = sw // 2, sh // 2
    cuts = []
    for idx in range(4):
        col, row = idx % 2, idx // 2
        cell = sheet.crop((col * cw, row * ch, (col + 1) * cw, (row + 1) * ch))
        cut = cutout_chroma(cell, mode=mode)
        cuts.append(cut)

    # 以第 0 格的高度作为基准，确保 4 格身高一致，并按右边缘和底边对齐进统一画布
    ref_h = cuts[0].height
    scaled = []
    for i, c in enumerate(cuts):
        # 动作表 4 格本身头顶到腰底高度基本一致，微调在 ±5% 内保持稳定
        s = ref_h / c.height if abs(ref_h - c.height) / ref_h < 0.14 else 1.0
        sc = c.resize((round(c.width * s), round(c.height * s)), LANCZOS) if abs(s - 1.0) > 0.005 else c
        scaled.append(sc)

    max_w = max(im.width for im in scaled) + 12
    max_h = max(im.height for im in scaled) + 12
    # 统一画布：右边缘固定在 max_w - 6，底边固定在 max_h - 4
    # 这样 4 格角色右侧躯干与底座 100% 对齐，向左伸出的手臂/信封自动向左展开！
    board = Image.new('RGBA', (max_w * 2, max_h * 2), (40, 44, 66, 255))
    for idx, im in enumerate(scaled):
        canvas = Image.new('RGBA', (max_w, max_h))
        dx = max_w - 6 - im.width
        dy = max_h - 4 - im.height
        canvas.alpha_composite(im, (dx, dy))
        out_p = V2_ASSETS / f'{prefix}_{idx}.png'
        canvas.save(out_p)
        board.alpha_composite(canvas, ((idx % 2) * max_w, (idx // 2) * max_h))
        print(f'Saved {out_p.name}: cut={cuts[idx].size} -> aligned={canvas.size}')

    chk_p = Path('./artifacts/scratch') / f'{prefix}_sheet_check.jpg'
    board.convert('RGB').save(chk_p, quality=92)
    print('Saved check:', chk_p)


if __name__ == '__main__':
    k_raw = V2_ASSETS / 'kangaroo_sheet_raw.png'
    if k_raw.exists():
        slice_and_align_2x2(k_raw, 'kangaroo_pose', 'blue')
    w_raw = V2_ASSETS / 'wolf_sheet_raw.png'
    if w_raw.exists():
        slice_and_align_2x2(w_raw, 'wolf_pose', 'green')
