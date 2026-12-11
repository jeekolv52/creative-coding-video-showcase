"""将纯色底（蓝/绿幕）剪纸生图素材精准抠为透明底 RGBA，带防内部误抠 flood-fill 与边缘去溢色。"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from collections import deque


def chroma_cutout(src_path: Path, dst_path: Path, key_mode: str = 'auto', thresh: float = 52.0, feather: float = 28.0):
    im = Image.open(src_path).convert('RGBA')
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3]

    # 从四条外边框采样背景基准色（抗渐变微差）
    border = np.concatenate([
        rgb[0:8, :, :].reshape(-1, 3),
        rgb[-8:, :, :].reshape(-1, 3),
        rgb[:, 0:8, :].reshape(-1, 3),
        rgb[:, -8:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)

    # 颜色距离
    dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)

    # 外缘 Flood-fill 找到连通的背景区域（保证绝不抠穿角色内部！）
    seed_mask = dist < (thresh + feather * 0.8)
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if seed_mask[0, x]:
            visited[0, x] = True; q.append((0, x))
        if seed_mask[h - 1, x]:
            visited[h - 1, x] = True; q.append((h - 1, x))
    for y in range(h):
        if seed_mask[y, 0] and not visited[y, 0]:
            visited[y, 0] = True; q.append((y, 0))
        if seed_mask[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True; q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and seed_mask[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    # 稍微膨胀 2px 作为过渡羽化带
    bg_dilated = np.asarray(Image.fromarray(visited.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5))) > 0

    alpha = np.full((h, w), 255.0, dtype=np.float32)
    alpha[visited & (dist <= thresh)] = 0.0
    trans = bg_dilated & (dist > thresh) & (dist < thresh + feather)
    alpha[trans] = np.clip((dist[trans] - thresh) / feather, 0.0, 1.0) * 255.0
    # 纯背景连通区里略高于 thresh 的也按比例柔和过渡
    trans2 = visited & (dist > thresh)
    alpha[trans2] = np.minimum(alpha[trans2], np.clip((dist[trans2] - thresh) / (feather * 0.8), 0.0, 1.0) * 255.0)

    # 边缘去溢色（蓝幕去过剩蓝，绿幕去过剩绿）
    edge = bg_dilated & (alpha > 0) & (alpha < 252)
    out_rgb = rgb.copy()
    if key_mode == 'auto':
        key_mode = 'blue' if bg[2] > bg[1] and bg[2] > bg[0] else 'green'
    if key_mode == 'blue':
        cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 1])
        excess = np.maximum(0.0, out_rgb[:, :, 2] - cap)
        out_rgb[edge, 2] -= excess[edge] * 0.85
    elif key_mode == 'green':
        cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 2])
        excess = np.maximum(0.0, out_rgb[:, :, 1] - cap)
        out_rgb[edge, 1] -= excess[edge] * 0.85

    # 轻柔抗锯齿 + 裁去多余透明边
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    a_im = Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    out[:, :, 3] = np.asarray(a_im)
    res = Image.fromarray(out, 'RGBA')
    bbox = res.getchannel('A').point(lambda v: 255 if v > 15 else 0).getbbox()
    if bbox:
        pad = 6
        x0, y0, x1, y1 = max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(w, bbox[2] + pad), min(h, bbox[3] + pad)
        res = res.crop((x0, y0, x1, y1))
    res.save(dst_path)
    print(f"{src_path.name} -> {dst_path.name}: bg={np.round(bg,1)}, mode={key_mode}, out_size={res.size}")


if __name__ == '__main__':
    v2 = Path('../assets/v2')
    jobs = [
        ('rabbit_raw.png', 'rabbit.png', 'blue', 68.0, 34.0),
        ('kangaroo_raw.png', 'kangaroo.png', 'blue', 68.0, 34.0),
        ('wolf_raw.png', 'wolf.png', 'green', 68.0, 34.0),
        ('wolf_arm_raw.png', 'wolf_arm.png', 'green', 68.0, 34.0),
    ]
    for src, dst, mode, th, fe in jobs:
        p = v2 / src
        if p.exists():
            chroma_cutout(p, v2 / dst, mode, th, fe)
        else:
            print(f"Missing: {p}")
