"""《刺猬邮差 v2》1080p 24.5 秒完整合成脚本。
三幕互动：绿屋小兔子叼信 -> 黄屋袋鼠肚兜掏信 -> 紫屋外婆装慈祥大灰狼先惊吓后摸头交信 -> 三只折纸鸟飞上弯月。
运行：python3 刺猬邮差/制作/合成_v2.py
"""
from pathlib import Path
from functools import lru_cache
import math
import random
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageColor

from 纸偶_v2 import ROOT, ASSETS, puppet, puppet_unified, near_hand_local, LANCZOS, TAU, OX, OY, W as PUP_W, H as PUP_H
from 音轨_v2 import make_audio_v2

V2_ASSETS = ASSETS / 'v2'
WIDTH, HEIGHT = 1920, 1080
FPS = 12
DURATION = 27.5
SCALE = 1.56
BASE_Y = 936
GROUND_TOP = 830

# 背景天空宽幅（2172x724 -> 5200x920，充分容纳结尾驶离小镇骑行到开阔月夜的长纵深！）
SKY = Image.open(ASSETS / '暮色远山.png').convert('RGB').resize((5200, 920), LANCZOS)
SKY_SAMPLE = SKY.crop((100, 40, 820, 680)).convert('L')
FIBER = (np.asarray(SKY_SAMPLE, dtype=np.int16)
         - np.asarray(SKY_SAMPLE.filter(ImageFilter.GaussianBlur(10)), dtype=np.int16))
SHEET = Image.open(ASSETS / '小镇立面.png').convert('RGBA')


def smooth(a, b, t):
    if b <= a:
        return 1.0 if t >= b else 0.0
    q = min(1.0, max(0.0, (t - a) / (b - a)))
    return q * q * (3 - 2 * q)


def mix(a, b, s):
    return a + (b - a) * s


def pos(im, x, y, asset):
    ix, iy = round(x), round(y)
    # 快速裁剪在画布外的区域，防止 Pillow alpha_composite 负坐标越界报错
    aw, ah = asset.size
    bw, bh = im.size
    if ix >= bw or iy >= bh or ix + aw <= 0 or iy + ah <= 0:
        return
    sx0 = max(0, -ix)
    sy0 = max(0, -iy)
    dx0 = max(0, ix)
    dy0 = max(0, iy)
    sx1 = min(aw, bw - ix)
    sy1 = min(ah, bh - iy)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if sx0 == 0 and sy0 == 0 and sx1 == aw and sy1 == ah:
        im.alpha_composite(asset, (dx0, dy0))
    else:
        im.alpha_composite(asset.crop((sx0, sy0, sx1, sy1)), (dx0, dy0))


def masked_color(mask, color, grain_strength=1.35):
    w, h = mask.size
    texture = np.tile(FIBER, (h // FIBER.shape[0] + 1, w // FIBER.shape[1] + 1))[:h, :w]
    rgb = np.asarray(ImageColor.getrgb(color), dtype=np.int16)[None, None, :]
    arr = np.clip(rgb + grain_strength * texture[:, :, None], 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    im.putalpha(mask)
    return im


def shadow(asset, alpha=0.32, radius=4, offset=(6, 7)):
    pad = round(radius * 3 + max(abs(offset[0]), abs(offset[1])) + 2)
    w, h = asset.size
    sh = Image.new('RGBA', (w + 2 * pad, h + 2 * pad))
    mask = Image.new('L', sh.size)
    mask.paste(asset.getchannel('A'), (pad + offset[0], pad + offset[1]))
    mask = mask.filter(ImageFilter.GaussianBlur(radius)).point(lambda x: round(x * alpha))
    dye = Image.new('RGBA', sh.size, (46, 30, 36))
    dye.putalpha(mask)
    sh.alpha_composite(dye)
    sh.alpha_composite(asset, (pad, pad))
    return sh, pad


def with_shadow(im, x, y, pair):
    a, pad = pair
    pos(im, x - pad, y - pad, a)


def grade_night(asset, night_amt, warm_spill=0.0):
    """角色随场景光调色：夜色下柔和压冷蓝、带一点月光质感；门前暖光时微增琥珀暖色。"""
    if night_amt < 0.01 and warm_spill < 0.01:
        return asset
    arr = np.asarray(asset, dtype=np.float32)
    rgb = arr[:, :, :3]
    # 夜色压暗与冷调平衡（保持质感通透，不发灰发死）
    if night_amt > 0.01:
        mul = np.array([1.0 - 0.18 * night_amt, 1.0 - 0.13 * night_amt, 1.0 + 0.05 * night_amt], dtype=np.float32)
        add = np.array([-4.0 * night_amt, -2.0 * night_amt, 10.0 * night_amt], dtype=np.float32)
        rgb = rgb * mul + add
    if warm_spill > 0.01:
        mul_w = np.array([1.0 + 0.10 * warm_spill, 1.0 + 0.05 * warm_spill, 1.0 - 0.04 * warm_spill], dtype=np.float32)
        add_w = np.array([14.0 * warm_spill, 7.0 * warm_spill, -2.0 * warm_spill], dtype=np.float32)
        rgb = rgb * mul_w + add_w
    out = np.empty_like(arr, dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    return Image.fromarray(out)


def poly_mask(size, points):
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    return mask


# --- 三座房屋与精确门洞（含拱门弧顶遮罩）---
# (x0, y0, x1, y1, arch_ratio) arch_ratio > 0 表示顶部为半圆拱门
DOOR_SPECS = {
    0: (0.212, 0.640, 0.408, 0.946, 0.255),  # 1号绿屋拱门（小兔子）
    1: (0.332, 0.609, 0.537, 0.964, 0.0),    # 2号黄屋方门（袋鼠）
    2: (0.224, 0.678, 0.417, 0.960, 0.270),  # 3号紫屋蓝拱门（大灰狼）
}


def decorate_house(im: Image.Image, index: int) -> Image.Image:
    """用与原片同源的高频桑皮纸纤维纹理 + 统一左上柔光阴影，为三栋屋加上一眼可辨的专属剪纸装饰：
    0号绿屋（小兔子家）：屋顶铜色兔耳风向标 + 拱门顶胡萝卜木牌 + 门边一篮带绿叶胡萝卜；
    1号黄屋（袋鼠家）：门楣袋鼠母子（含育儿袋小宝宝）剪影徽章 + 门边缝线育儿袋小邮兜；
    2号紫屋（慈祥外婆装大灰狼家）：拱门顶金丝圆框眼镜+狼耳复古徽章 + 门边装酒红毛线球与竹织针的奶奶提篮！
    """
    w, h = im.size
    out = im.copy()

    def paste_paper_poly(pts, color, sh_alpha=0.28, sh_off=(3, 4), grain=1.25):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = max(0, math.floor(min(xs)) - 2), max(0, math.floor(min(ys)) - 2)
        x1, y1 = min(w, math.ceil(max(xs)) + 2), min(h, math.ceil(max(ys)) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        local = [(p[0] - x0, p[1] - y0) for p in pts]
        m = poly_mask((x1 - x0, y1 - y0), local)
        art = masked_color(m, color, grain)
        with_shadow(out, x0, y0, shadow(art, sh_alpha, 2.5, sh_off))

    def paste_paper_ellipse(box, color, sh_alpha=0.26, sh_off=(2, 3), grain=1.2):
        x0, y0, x1, y1 = round(box[0]), round(box[1]), round(box[2]), round(box[3])
        if x1 <= x0 or y1 <= y0:
            return
        m = Image.new('L', (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(m).ellipse((0, 0, x1 - x0 - 1, y1 - y0 - 1), fill=255)
        art = masked_color(m, color, grain)
        with_shadow(out, x0, y0, shadow(art, sh_alpha, 2.2, sh_off))

    if index == 0:
        # === 1 号绿屋 · 小兔子家 ===
        # (a) 二楼尖顶三角墙面正中：可爱的圆润双兔耳剪纸浮雕（完全在屋顶红瓦之内，不裁边！）
        tx, ty = w * 0.495, h * 0.255
        paste_paper_ellipse((tx - 24, ty - 14, tx + 24, ty + 14), '#dfcca0', 0.26, (2, 3))
        paste_paper_ellipse((tx - 16, ty - 38, tx - 3, ty - 4), '#d8c298', 0.22, (2, 2))
        paste_paper_ellipse((tx + 3, ty - 38, tx + 16, ty - 4), '#d8c298', 0.22, (2, 2))
        paste_paper_ellipse((tx - 13, ty - 33, tx - 6, ty - 9), '#d5937c', 0.10, (1, 1))
        paste_paper_ellipse((tx + 6, ty - 33, tx + 13, ty - 9), '#d5937c', 0.10, (1, 1))

        # (b) 红陶拱门正上方：复古暖木椭圆牌 + 两根交叉手工剪纸胡萝卜徽章！
        cx, cy = w * 0.312, h * 0.562
        paste_paper_ellipse((cx - 38, cy - 24, cx + 38, cy + 24), '#c49d6b', 0.32, (3, 4))
        paste_paper_ellipse((cx - 33, cy - 19, cx + 33, cy + 19), '#e4cfa3', 0.14, (1, 1))
        paste_paper_poly([(cx - 19, cy + 10), (cx + 12, cy - 10), (cx + 19, cy + 1)], '#d96d36', 0.24, (2, 2))
        paste_paper_poly([(cx + 12, cy - 8), (cx + 25, cy - 16), (cx + 22, cy - 4)], '#558447', 0.20, (1, 2))
        paste_paper_poly([(cx + 15, cy - 2), (cx + 28, cy - 5), (cx + 24, cy + 4)], '#6c9c59', 0.20, (1, 2))
        dd = ImageDraw.Draw(out)
        dd.line([(cx - 6, cy + 1), (cx - 2, cy + 5)], fill='#9e461f', width=2)
        dd.line([(cx + 3, cy - 4), (cx + 7, cy + 1)], fill='#9e461f', width=2)

        # (c) 右下石阶旁：手编复古纸篮装满 3 根带绿叶胡萝卜
        bx, by = w * 0.77, h * 0.895
        for ox, oy, tilt in [(-14, -18, -6), (0, -24, 0), (14, -16, 7)]:
            paste_paper_poly([(bx + ox - 7, by + oy + 20), (bx + ox + 7, by + oy + 20),
                              (bx + ox + 10 + tilt, by + oy - 6), (bx + ox - 8 + tilt, by + oy - 6)], '#d96f38', 0.24, (2, 3))
            paste_paper_poly([(bx + ox + tilt - 2, by + oy - 5), (bx + ox + tilt - 10, by + oy - 24),
                              (bx + ox + tilt + 2, by + oy - 14)], '#528044', 0.20, (1, 2))
            paste_paper_poly([(bx + ox + tilt + 1, by + oy - 5), (bx + ox + tilt + 11, by + oy - 22),
                              (bx + ox + tilt + 5, by + oy - 6)], '#6b9a57', 0.20, (1, 2))
        paste_paper_poly([(bx - 28, by - 4), (bx + 28, by - 4), (bx + 22, by + 28), (bx - 22, by + 28)], '#aa7847', 0.32, (3, 4))
        paste_paper_poly([(bx - 31, by - 8), (bx + 31, by - 8), (bx + 30, by + 1), (bx - 30, by + 1)], '#c7925b', 0.22, (2, 2))
        dd = ImageDraw.Draw(out)
        for yy in (by + 6, by + 15, by + 22):
            dd.line([(bx - 24, yy), (bx + 24, yy)], fill='#754c28', width=2)

    elif index == 1:
        # === 2 号黄屋 · 袋鼠妈妈与小宝宝的家 ===
        # (a) 精准落座在门上方原有卷曲黄铜托架正中央：复古袋鼠母子剪影椭圆形木牌（浑然天成！）
        cx, cy = w * 0.435, h * 0.512
        paste_paper_ellipse((cx - 48, cy - 30, cx + 48, cy + 30), '#9f6c38', 0.32, (3, 4))
        paste_paper_ellipse((cx - 43, cy - 25, cx + 43, cy + 25), '#e8d2a2', 0.14, (1, 1))
        # 修长清晰的袋鼠妈妈剪影（双长耳 + 尖吻 + 长弧尾）+ 育儿袋探头小宝宝！
        k_sil = [
            (cx - 24, cy - 9), (cx - 12, cy - 15), (cx - 7, cy - 23), (cx - 2, cy - 14),
            (cx + 5, cy - 22), (cx + 7, cy - 9), (cx + 12, cy + 3), (cx + 34, cy + 17),
            (cx + 22, cy + 19), (cx + 9, cy + 17), (cx - 10, cy + 17), (cx - 14, cy + 6),
            (cx - 9, cy - 3), (cx - 22, cy - 4),
        ]
        paste_paper_poly(k_sil, '#633e24', 0.20, (1, 2), grain=0.8)
        paste_paper_ellipse((cx - 16, cy + 2, cx - 3, cy + 12), '#f2dfba', 0.10, (1, 1), grain=0.6)
        paste_paper_poly([(cx - 11, cy + 3), (cx - 14, cy - 6), (cx - 7, cy + 2)], '#f2dfba', 0.10, (1, 1), grain=0.6)

        # (b) 门右侧石阶旁：缝线“育儿袋造型”布艺小邮兜（露一角信封）
        px, py = w * 0.625, h * 0.875
        paste_paper_poly([(px - 22, py - 18), (px + 22, py - 18), (px + 18, py + 18),
                          (px, py + 26), (px - 18, py + 18)], '#ceb086', 0.28, (3, 4))
        paste_paper_poly([(px - 10, py - 18), (px + 12, py - 28), (px + 18, py - 14), (px - 6, py - 12)], '#f2e1bc', 0.20, (1, 2))
        dd = ImageDraw.Draw(out)
        for sx in range(round(px - 16), round(px + 16), 7):
            dd.line([(sx, py - 13), (sx + 4, py - 13)], fill='#775234', width=2)
        dd.arc((px - 17, py - 12, px + 17, py + 22), 15, 165, fill='#775234', width=2)

    elif index == 2:
        # === 3 号紫屋 · 慈祥外婆装大灰狼的家（小红帽童话风！） ===
        # (a) 蓝拱门上方紫墙留白正中（不碰二楼花箱！）：小灰狼耳 + 复古金色圆框老花镜门徽！
        cx, cy = w * 0.320, h * 0.638
        paste_paper_poly([(cx - 23, cy - 10), (cx - 26, cy - 30), (cx - 10, cy - 18)], '#8e8882', 0.24, (2, 2))
        paste_paper_poly([(cx + 10, cy - 18), (cx + 26, cy - 30), (cx + 23, cy - 10)], '#8e8882', 0.24, (2, 2))
        paste_paper_ellipse((cx - 38, cy - 22, cx + 38, cy + 22), '#dfd0ae', 0.30, (3, 4))
        paste_paper_ellipse((cx - 33, cy - 17, cx + 33, cy + 17), '#5c6075', 0.16, (1, 1))
        dd = ImageDraw.Draw(out)
        dd.ellipse((cx - 22, cy - 9, cx - 3, cy + 10), outline='#e2ba5f', width=3)
        dd.ellipse((cx + 3, cy - 9, cx + 22, cy + 10), outline='#e2ba5f', width=3)
        dd.line([(cx - 3, cy), (cx + 3, cy)], fill='#e2ba5f', width=3)

        # (b) 暖灯下方石阶旁：装酒红毛线球 + 交叉竹编织针的奶奶提篮（呼应外婆装大灰狼的酒红针织毛衣！）
        bx, by = w * 0.565, h * 0.895
        dd = ImageDraw.Draw(out)
        dd.line([(bx - 8, by - 4), (bx - 26, by - 36)], fill='#cfb07a', width=4)
        dd.line([(bx + 8, by - 4), (bx + 26, by - 34)], fill='#cfb07a', width=4)
        paste_paper_ellipse((bx - 30, by - 40, bx - 22, by - 32), '#963e2e', 0.20, (1, 2))
        paste_paper_ellipse((bx + 22, by - 38, bx + 30, by - 30), '#963e2e', 0.20, (1, 2))
        paste_paper_ellipse((bx - 22, by - 26, bx + 6, by + 2), '#a04230', 0.26, (2, 3))
        paste_paper_ellipse((bx - 2, by - 22, bx + 22, by + 2), '#e0cda8', 0.24, (2, 3))
        dd = ImageDraw.Draw(out)
        dd.arc((bx - 19, by - 23, bx + 3, by - 1), 20, 170, fill='#6b261b', width=2)
        dd.arc((bx - 16, by - 20, bx + 1, by - 3), 200, 340, fill='#c4644b', width=2)
        dd.arc((bx - 24, by - 38, bx + 24, by + 8), 185, 355, fill='#8f6237', width=4)
        paste_paper_poly([(bx - 28, by - 6), (bx + 28, by - 6), (bx + 22, by + 24), (bx - 22, by + 24)], '#a87443', 0.32, (3, 4))
        paste_paper_poly([(bx - 31, by - 10), (bx + 31, by - 10), (bx + 30, by - 2), (bx - 30, by - 2)], '#c7925c', 0.22, (2, 2))
        dd = ImageDraw.Draw(out)
        for yy in (by + 4, by + 13):
            dd.line([(bx - 23, yy), (bx + 23, yy)], fill='#6e4725', width=2)

    return out


@lru_cache(maxsize=8)
def smoke_puff(radius=24):
    """桑皮纸质感小烟团（带柔和剪纸边缘与纸纤维纹理）。"""
    d = radius * 2 + 4
    m = Image.new('L', (d, d), 0)
    dr = ImageDraw.Draw(m)
    dr.ellipse((2, 2, d - 3, d - 3), fill=235)
    dr.ellipse((round(d * 0.24), 0, round(d * 0.85), round(d * 0.68)), fill=245)
    m = m.filter(ImageFilter.GaussianBlur(1.4))
    art = masked_color(m, '#efe5d6', 0.9)
    return art


@lru_cache(maxsize=1)
def paper_heart():
    """兔子交完信开心冒出的手工剪纸暖粉小爱心。"""
    s = 44
    m = Image.new('L', (s, s), 0)
    d = ImageDraw.Draw(m)
    d.ellipse((4, 6, 23, 25), fill=255)
    d.ellipse((21, 6, 40, 25), fill=255)
    d.polygon([(5, 18), (22, 39), (39, 18)], fill=255)
    art = masked_color(m, '#e48374', 1.1)
    return shadow(art, 0.24, 2, (2, 3))


@lru_cache(maxsize=1)
def stage_vignette():
    """实物微缩纸剧场灯箱暗角罩（四周极克制柔暗 9%，舞台中心通透）。"""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    nx = (xx - WIDTH * 0.5) / (WIDTH * 0.54)
    ny = (yy - HEIGHT * 0.48) / (HEIGHT * 0.56)
    r2 = nx * nx + ny * ny
    # 中心 0 -> 四角柔和过渡到 ~0.24 暗角（alpha ~ 62）
    vig = np.clip((r2 - 0.52) / 1.15, 0.0, 1.0) ** 1.6
    arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    arr[:, :, 0] = 24
    arr[:, :, 1] = 18
    arr[:, :, 2] = 32
    arr[:, :, 3] = np.clip(vig * 64.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def draw_soft_glow(frame, cx, cy, rx, ry, rgb=(255, 212, 128), peak_alpha=56):
    """在暖窗、门灯或魔法信封处叠加柔和灯箱漫反射光晕。"""
    w, h = max(4, round(rx * 2)), max(4, round(ry * 2))
    yy, xx = np.mgrid[0:h, 0:w]
    g = np.exp(-(((xx - rx) / max(1.0, rx * 0.48)) ** 2 + ((yy - ry) / max(1.0, ry * 0.48)) ** 2))
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = rgb
    arr[:, :, 3] = np.clip(g * peak_alpha, 0, 255).astype(np.uint8)
    pos(frame, cx - rx, cy - ry, Image.fromarray(arr))


def draw_chimney_smoke(frame, x, y, w, h, idx, t):
    """三座小屋烟囱缓缓升起并随风淡出的手工桑皮纸小烟圈。"""
    anchors = {0: (0.735, 0.015), 1: (0.215, 0.012), 2: (0.180, 0.025)}
    fx, fy = anchors[idx]
    cx0, cy0 = x + w * fx, y + h * fy
    if cx0 < -120 or cx0 > WIDTH + 120:
        return
    for k in range(4):
        phase = ((t * 0.34 + k * 0.25 + idx * 0.17) % 1.0)
        # 缓慢上升、略向右飘、尺寸渐大、首尾柔淡
        px = cx0 + 44 * (phase ** 1.2) + 8 * math.sin(phase * 6.0 + k)
        py = cy0 - 118 * phase
        rad = round(10 + 18 * phase)
        alpha_mul = math.sin(math.pi * phase) ** 0.85 * (0.48 if idx < 2 else 0.56)
        if alpha_mul < 0.03:
            continue
        puff = smoke_puff(rad).copy()
        pa = np.asarray(puff.getchannel('A'), dtype=np.float32) * alpha_mul
        puff.putalpha(Image.fromarray(np.clip(pa, 0, 255).astype(np.uint8)))
        pos(frame, px - puff.width * 0.5, py - puff.height * 0.5, puff)


def draw_house_lamp_bloom(frame, x, y, w, h, idx, t, night):
    """随夜色渐深增强三座小屋暖窗与紫屋门灯的灯箱柔光呼吸。"""
    if x + w < -100 or x > WIDTH + 100:
        return
    pulse = 0.92 + 0.08 * math.sin(t * 2.6 + idx * 1.3)
    if idx == 0:
        draw_soft_glow(frame, x + w * 0.67, y + h * 0.72, 68, 58, (255, 206, 118), round(22 * pulse))
    elif idx == 1:
        draw_soft_glow(frame, x + w * 0.72, y + h * 0.67, 74, 70, (255, 204, 112), round((24 + 16 * night) * pulse))
    elif idx == 2:
        # 紫屋门口挂灯 + 暖窗呼吸光晕，夜晚氛围拉满！
        lamp_pulse = 0.88 + 0.12 * math.sin(t * 3.4)
        draw_soft_glow(frame, x + w * 0.515, y + h * 0.725, 62, 62, (255, 212, 116), round((46 + 26 * night) * lamp_pulse))
        draw_soft_glow(frame, x + w * 0.74, y + h * 0.75, 86, 74, (255, 200, 110), round((26 + 22 * night) * pulse))
        draw_soft_glow(frame, x + w * 0.30, y + h * 0.50, 56, 48, (255, 204, 118), round((18 + 16 * night) * pulse))
        draw_soft_glow(frame, x + w * 0.62, y + h * 0.50, 56, 48, (255, 204, 118), round((18 + 16 * night) * pulse))


@lru_cache(maxsize=None)
def house(index, height):
    x0, x1 = [(0, 690), (700, 1435), (1470, 2160)][index]
    im = SHEET.crop((x0, 0, x1, SHEET.height))
    im = im.crop(im.getchannel('A').point(lambda x: 255 if x > 45 else 0).getbbox())
    im = im.resize((round(im.width * height / im.height), height), LANCZOS)
    im = decorate_house(im, index)
    return im, shadow(im, 0.27, 5, (7, 9))


@lru_cache(maxsize=None)
def door_mask_and_interior(index, ww, hh):
    arch = DOOR_SPECS[index][4]
    mask = Image.new('L', (ww, hh), 0)
    md = ImageDraw.Draw(mask)
    if arch > 0:
        arch_h = round(hh * arch * 2)
        md.pieslice((0, 0, ww - 1, arch_h), 180, 360, fill=255)
        md.rectangle((0, arch_h // 2, ww - 1, hh - 1), fill=255)
    else:
        md.rectangle((0, 0, ww - 1, hh - 1), fill=255)

    # 各自专属的温暖室内底光（兔屋浅杏暖光、袋鼠屋蜂蜜暖光、狼外婆屋壁炉琥珀暖光）
    palettes = {
        0: [(56, 178), (48, 128), (44, 72)],
        1: [(48, 168), (40, 114), (42, 62)],
        2: [(46, 162), (34, 98), (44, 58)],
    }
    yy, xx = np.mgrid[0:hh, 0:ww]
    glow = np.exp(-(((xx - ww * 0.48) / (ww * 0.85)) ** 2 + ((yy - hh * 0.40) / (hh * 0.68)) ** 2))
    arr = np.zeros((hh, ww, 3), dtype=np.uint8)
    for i, (a, b) in enumerate(palettes[index]):
        arr[:, :, i] = np.clip(a + (b - a) * glow, 0, 255)
    interior = Image.fromarray(arr).convert('RGBA')
    di = ImageDraw.Draw(interior)
    # 室内书架/壁纸微饰线，增加立体景深
    di.line([(ww * 0.16, 4), (ww * 0.16, hh * 0.78), (0, hh * 0.90)], fill='#8c6745', width=2)
    di.line([(ww * 0.82, 4), (ww * 0.82, hh * 0.78), (ww, hh * 0.90)], fill='#8c6745', width=2)
    interior.putalpha(mask)
    return mask, interior


def draw_house_with_door(frame, idx, x, h, door=0.0, occupant_in_door_fn=None, dutch_bottom_ratio=0.0):
    """严格物理遮挡层级的门洞渲染：
    1) 暖光室内背景
    2) 门内角色（严格裁剪在门洞内轮廓 mask 中，绝不穿出石门框或底门槛）
    3) 门板（在角色前面！门推开才自然露出门后角色；若 dutch_bottom_ratio>0，下半截门保持闭合当童话荷兰半门）
    4) 门前暖光溢出
    """
    asset, sh = house(idx, h)
    y = GROUND_TOP + 8 - h
    if x + asset.width < -120 or x > WIDTH + 120:
        return None
    with_shadow(frame, x, y, sh)

    fx0, fy0, fx1, fy1, _ = DOOR_SPECS[idx]
    ax, ay, ar, ab = round(fx0 * asset.width), round(fy0 * h), round(fx1 * asset.width), round(fy1 * h)
    ww, hh = ar - ax, ab - ay
    door_rect = (x + ax, y + ay, ww, hh)

    if door < 0.012:
        return door_rect

    mask, base_interior = door_mask_and_interior(idx, ww, hh)
    interior = base_interior.copy()

    # 门内角色层（绘制在门洞局部画布中，随后用门洞 mask 严格裁剪，物理杜绝穿出石框）
    if occupant_in_door_fn is not None:
        occ_layer = Image.new('RGBA', (ww, hh))
        occupant_in_door_fn(occ_layer, door_rect)
        # 严格限制在门洞内轮廓 mask 内
        clipped_a = np.minimum(np.asarray(occ_layer.getchannel('A')), np.asarray(mask))
        occ_layer.putalpha(Image.fromarray(clipped_a))
        interior.alpha_composite(occ_layer)

    # 门板绘制在角色前面（门未推开时自然遮住角色，随开门露出！）
    plank = asset.crop((ax, ay, ar, ab))
    panel_canvas = Image.new('RGBA', (ww, hh))
    if dutch_bottom_ratio > 0.01:
        split_y = round(hh * (1.0 - dutch_bottom_ratio))
        # 上半扇门向右内折推开
        upper_plank = plank.crop((0, 0, ww, split_y))
        narrow = max(4, round(ww * (1.0 - 0.88 * door)))
        u_panel = upper_plank.resize((narrow, split_y), LANCZOS)
        if door > 0.12:
            u_panel = Image.alpha_composite(u_panel, Image.new('RGBA', u_panel.size, (36, 22, 26, round(72 * door))))
        panel_canvas.alpha_composite(u_panel, (ww - narrow, 0))
        # 下半扇荷兰木门保持闭合，自然遮住兔子腰部，加一条精致暖木台沿增加立体感
        lower_plank = plank.crop((0, split_y, ww, hh))
        panel_canvas.alpha_composite(lower_plank, (0, split_y))
        pd = ImageDraw.Draw(panel_canvas)
        pd.rectangle((0, split_y - 3, ww - 1, split_y + 4), fill='#c88355', outline='#73422b', width=1)
        pd.line([(2, split_y - 2), (ww - 3, split_y - 2)], fill='#e7b284', width=2)
    else:
        narrow = max(4, round(ww * (1.0 - 0.88 * door)))
        panel = plank.resize((narrow, hh), LANCZOS)
        if door > 0.12:
            panel = Image.alpha_composite(panel, Image.new('RGBA', panel.size, (36, 22, 26, round(72 * door))))
        panel_canvas.alpha_composite(panel, (ww - narrow, 0))

    panel_canvas.putalpha(Image.fromarray(np.minimum(np.asarray(panel_canvas.getchannel('A')), np.asarray(mask))))
    interior.alpha_composite(panel_canvas)
    pos(frame, x + ax, y + ay, interior)

    # 门推开时，在门前投射一抹柔和暖光
    glow_w, glow_h = round(ww * 2.0), round(hh * 1.05)
    yy, xx = np.mgrid[0:glow_h, 0:glow_w]
    rad = np.exp(-(((xx - glow_w * 0.62) / (glow_w * 0.45)) ** 2 + ((yy - glow_h * 0.55) / (glow_h * 0.45)) ** 2))
    g_arr = np.zeros((glow_h, glow_w, 4), dtype=np.uint8)
    g_arr[:, :, 0] = 255
    g_arr[:, :, 1] = 205
    g_arr[:, :, 2] = 120
    g_arr[:, :, 3] = np.clip(rad * 36 * door, 0, 255).astype(np.uint8)
    pos(frame, x + ax - glow_w * 0.32, y + ay - glow_h * 0.05, Image.fromarray(g_arr))

    return door_rect


# --- 无缝石路与前景花丛（消除镜像接缝！）---
def build_seamless_road():
    road = Image.open(ASSETS / '石路与花丛.png').convert('RGBA')
    alpha = road.getchannel('A')
    bbox = alpha.point(lambda a: 255 if a > 100 else 0).getbbox()
    road = road.crop((0, bbox[1], road.width, road.height)).resize((1720, 270), LANCZOS)

    # 制作无缝水平循环单块（96px 边缘交叉淡入，彻底消除对称中缝）
    w, h = road.size
    blend = 96
    mid = w - 2 * blend
    arr = np.asarray(road, dtype=np.float32)
    mir = arr[:, ::-1, :].copy()
    tile_w = 2 * (w - blend)
    strip = np.zeros((h, tile_w, 4), dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, blend, dtype=np.float32)[None, :, None]
    strip[:, 0:mid, :] = arr[:, blend:w - blend, :]
    strip[:, mid:mid + blend, :] = arr[:, w - blend:w, :] * (1 - ramp) + mir[:, 0:blend, :] * ramp
    strip[:, mid + blend:2 * mid + blend, :] = mir[:, blend:w - blend, :]
    strip[:, 2 * mid + blend:tile_w, :] = mir[:, w - blend:w, :] * (1 - ramp) + arr[:, 0:blend, :] * ramp
    road_loop = Image.fromarray(np.clip(strip, 0, 255).astype(np.uint8))

    # 分离底部绿色前景花丛层
    raw = np.asarray(road_loop.convert('RGB'), dtype=np.int16)
    ygrid = np.arange(road_loop.height)[:, None]
    green = (raw[:, :, 1] - raw[:, :, 2] > 14) & (raw[:, :, 1] - raw[:, :, 0] > -13) & (raw[:, :, 0] < 172) & (ygrid > 148)
    cand = np.where(green | (ygrid > 228), 255, 0).astype(np.uint8)
    mask = Image.fromarray(cand).filter(ImageFilter.MedianFilter(3))
    ImageDraw.floodfill(mask, (20, mask.height - 1), 160, thresh=0)
    mask = mask.point(lambda a: 255 if a == 160 else 0)
    ImageDraw.floodfill(mask, (0, 0), 100, thresh=0)
    mask = mask.point(lambda a: 0 if a == 100 else 255).filter(ImageFilter.GaussianBlur(0.5))
    flowers = road_loop.copy()
    flowers.putalpha(mask)
    return road_loop, flowers


ROAD_LOOP, FLOWER_LOOP = build_seamless_road()


def tiled_loop(frame, tile_im, offset, y):
    w = tile_im.width
    start = math.floor(offset / w)
    for i in range(start, start + 3):
        pos(frame, i * w - offset, y, tile_im)


# --- 加载新配角素材 ---
@lru_cache(maxsize=1)
def load_characters():
    rabbit = Image.open(V2_ASSETS / 'rabbit.png').convert('RGBA')
    kangaroo = Image.open(V2_ASSETS / 'kangaroo.png').convert('RGBA')
    wolf_p = V2_ASSETS / 'wolf.png'
    wolf = Image.open(wolf_p).convert('RGBA') if wolf_p.exists() else None
    wolf_arm = Image.open(V2_ASSETS / 'wolf_arm.png').convert('RGBA')

    # 将大灰狼手臂精准分为两节自然关节件（上臂红毛衣袖 + 前臂带奶油罗纹袖口与毛茸茸狼爪），带圆润肘部过渡
    aw, ah = wolf_arm.size
    # 上臂袖管：右侧 [0.46*aw .. aw]，左端做一个柔和椭圆羽化圆头，作为肘部叠层关节
    u_crop = wolf_arm.crop((round(aw * 0.46), 0, aw, ah)).copy()
    ua = np.asarray(u_crop.getchannel('A'), dtype=np.float32)
    uh, uw = ua.shape
    uyy, uxx = np.mgrid[0:uh, 0:uw]
    # 左侧边缘修成圆润半圆肘头（避免齐平直切口！）
    rad_e = uh * 0.44
    cx_e, cy_e = rad_e * 0.85, uh * 0.52
    left_round = np.where(uxx < cx_e, np.clip(1.0 - (np.hypot(uxx - cx_e, (uyy - cy_e) * 1.15) - rad_e) / 6.0, 0.0, 1.0), 1.0)
    u_crop.putalpha(Image.fromarray(np.clip(ua * left_round, 0, 255).astype(np.uint8)))

    # 前臂 + 奶油罗纹袖口 + 温柔狼爪：左侧 [0 .. 0.56*aw]，右端同样修成圆润肘头完美叠在上臂上！
    f_crop = wolf_arm.crop((0, 0, round(aw * 0.56), ah)).copy()
    fa = np.asarray(f_crop.getchannel('A'), dtype=np.float32)
    fh, fw = fa.shape
    fyy, fxx = np.mgrid[0:fh, 0:fw]
    cx_f, cy_f = fw - rad_e * 0.85, fh * 0.52
    right_round = np.where(fxx > cx_f, np.clip(1.0 - (np.hypot(fxx - cx_f, (fyy - cy_f) * 1.15) - rad_e) / 6.0, 0.0, 1.0), 1.0)
    f_crop.putalpha(Image.fromarray(np.clip(fa * right_round, 0, 255).astype(np.uint8)))
    wolf_arm_parts = (u_crop, f_crop)

    # 加载 4 格袋鼠妈妈肚兜取信递信手绘动作表
    k_poses = [
        Image.open(V2_ASSETS / f'kangaroo_pose_{i}.png').convert('RGBA')
        for i in range(4)
        if (V2_ASSETS / f'kangaroo_pose_{i}.png').exists()
    ]

    # 加载 6 格已按车轮像素级对齐的刺猬停车表演帧
    pose_names = ['pose_0_reach', 'pose_1_stow', 'pose_2_thanks', 'pose_3_startle', 'pose_4_blush', 'pose_5_wave']
    poses = {
        name: Image.open(V2_ASSETS / f'{name}.png').convert('RGBA')
        for name in pose_names
        if (V2_ASSETS / f'{name}.png').exists()
    }

    # 为小兔子准备“上嘴唇+鼻吻局部遮罩层”：叼信时盖在信封右上角前面，做出真·嘴里咬信的层次！
    rw, rh = rabbit.size
    rarr = np.asarray(rabbit)
    ryy, rxx = np.mgrid[0:rh, 0:rw]
    upper_lip_zone = (ryy < rh * 0.618) & (rxx < rw * 0.32) & (rarr[:, :, 3] > 15)
    lip_arr = np.zeros_like(rarr)
    lip_arr[upper_lip_zone] = rarr[upper_lip_zone]
    rabbit_lip = Image.fromarray(lip_arr)

    return rabbit, rabbit_lip, kangaroo, k_poses, wolf, wolf_arm_parts, poses


# --- 日月、云朵、三色信封、三只折纸飞鸟、片名卡 ---
@lru_cache(maxsize=1)
def ornaments():
    sunmask = Image.new('L', (188, 188))
    d = ImageDraw.Draw(sunmask)
    points = []
    for i in range(32):
        a = i * TAU / 32
        r = 88 if i % 2 == 0 else 67
        points.append((94 + r * math.cos(a), 94 + r * math.sin(a)))
    d.polygon(points, fill=255)
    sun = masked_color(sunmask, '#d99343')
    circle = Image.new('L', (188, 188))
    ImageDraw.Draw(circle).ellipse((28, 28, 160, 160), fill=255, outline=235, width=3)
    sun.alpha_composite(masked_color(circle, '#f9bc62'))
    ImageDraw.Draw(sun).arc((30, 30, 158, 158), 177, 320, fill='#ffe29a', width=3)

    moonmask = Image.new('L', (216, 216))
    d = ImageDraw.Draw(moonmask)
    d.ellipse((14, 14, 202, 202), fill=255)
    d.ellipse((32, -34, 218, 152), fill=0)
    moon = masked_color(moonmask, '#f5d27e', 1.3).rotate(-14, resample=Image.Resampling.BICUBIC, expand=True)
    return shadow(sun, 0.30, 4, (5, 6)), moon


@lru_cache(maxsize=None)
def cloud(k):
    w, h = [(240, 52), (200, 55), (300, 49), (156, 38)][k % 4]
    r = random.Random(128 + k)
    outline = []
    for i in range(32):
        s = i / 31
        v = (math.sin(math.pi * s) ** 0.6) * (0.42 + 0.15 * math.sin(s * 16 - 1) + 0.19 * math.cos(s * 9 + 0.5))
        outline.append((6 + s * (w - 12), h - 12 - v * h + r.uniform(-3, 3)))
    for i in range(22, -1, -1):
        s = i / 22
        outline.append((6 + s * (w - 12), h - 10 + 4 * math.sin(math.pi * s) + r.uniform(-3, 2)))
    col = ['#e9c4ac', '#c1aab6', '#dec2b6', '#c9b7bf'][k % 4]
    return shadow(masked_color(poly_mask((w, h), outline), col), 0.24, 3, (3, 4))


@lru_cache(maxsize=8)
def letter_art(seal='#b34f3b', scale=1.0):
    w, h = round(74 * scale), round(48 * scale)
    mask = poly_mask((w, h), [(2, round(6 * scale)), (round(67 * scale), 2), (round(72 * scale), round(39 * scale)), (round(6 * scale), round(46 * scale))])
    art = masked_color(mask, '#faecc8', 1.2)
    d = ImageDraw.Draw(art)
    d.line([(3, round(8 * scale)), (round(36 * scale), round(26 * scale)), (round(66 * scale), 3)], fill='#a58260', width=max(2, round(3 * scale)))
    d.line([(8, round(42 * scale)), (round(26 * scale), round(24 * scale))], fill='#d3b18c', width=max(1, round(2 * scale)))
    d.line([(round(48 * scale), round(20 * scale)), (round(69 * scale), round(38 * scale))], fill='#d3b18c', width=max(1, round(2 * scale)))
    cx, cy, rr = round(36 * scale), round(25 * scale), max(4, round(6.5 * scale))
    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=seal, outline='#7a382c', width=1)
    return art


def place_letter(frame, cx, cy, angle, seal='#b34f3b', scale=1.0):
    a = letter_art(seal, scale).rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    with_shadow(frame, cx - a.width / 2, cy - a.height / 2, shadow(a, 0.30, 3, (3, 4)))


@lru_cache(maxsize=120)
def bird_art(phase, tint_idx=0):
    """更醒目、高对比度的暖金折纸鸟，3 种微妙暖调区分三家信件。"""
    scale = 2
    im = Image.new('RGBA', (168 * scale, 140 * scale))

    def cut(points, color):
        m = poly_mask(im.size, [(round(x * scale), round(y * scale)) for x, y in points])
        im.alpha_composite(masked_color(m, color, 1.1))

    palettes = [
        ('#dfd2ae', '#fff0c6', '#fff8df', '#ebd199', '#5a8e6c'),  # 兔屋：浅绿小尾饰
        ('#e6cf9f', '#ffebb8', '#fff5d1', '#ebc982', '#d49a3a'),  # 袋鼠屋：暖金
        ('#e8c9a8', '#ffe8be', '#fff4d8', '#e8be8c', '#b9533f'),  # 狼外婆屋：暖红小饰
    ]
    back_w, body_c, top_up, top_dn, accent = palettes[tint_idx % 3]
    v = math.sin(TAU * phase / 16)
    # 远侧翅膀
    cut([(44, 78), (30 - 5 * v, 65 - 42 * v), (50, 62 - 28 * v), (76, 76)], back_w)
    # 折纸鸟身体（加暖亮轮廓使其在深蓝夜空一眼醒目）
    cut([(58, 76), (92, 68), (106, 54), (118, 53), (125, 59), (118, 68),
         (109, 69), (96, 87), (74, 92), (56, 88), (24, 98), (38, 84), (18, 80)], body_c)
    # 尾尖火漆色小折角（呼应三家信封火漆！）
    cut([(24, 98), (38, 84), (48, 87), (35, 95)], accent)
    # 近侧翅膀
    cut([(60, 83), (26 - 6 * v, 60 - 48 * v), (52, 64 - 30 * v), (81, 78)], top_up if v >= 0 else top_dn)
    d = ImageDraw.Draw(im)
    d.line([(60 * scale, 82 * scale), ((36 - 4 * v) * scale, (64 - 33 * v) * scale)], fill='#c8aa7e', width=3)
    cut([(119, 58), (138, 62), (120, 65)], '#c77e47')
    d.ellipse((116 * scale, 57 * scale, 120 * scale, 61 * scale), fill='#4a3a2d')
    im = im.resize((164, 137), LANCZOS)
    return shadow(im, 0.34, 3, (3, 4))


@lru_cache(maxsize=1)
def title_card():
    w, h = 490, 182
    rng = random.Random(2026)
    points = ([(x, 8 + rng.randrange(-3, 4)) for x in range(6, w - 7, 10)]
              + [(w - 7, y + rng.randrange(-3, 3)) for y in range(7, h - 7, 7)]
              + [(x, h - 7 + rng.randrange(-3, 3)) for x in range(w - 7, 6, -9)]
              + [(6 + rng.randrange(-2, 4), y) for y in range(h - 7, 7, -8)])
    im = masked_color(poly_mask((w, h), points), '#eedcb6', 1.05)
    d = ImageDraw.Draw(im)
    song = '/System/Library/Fonts/Supplemental/Songti.ttc'
    bask = '/System/Library/Fonts/Supplemental/Baskerville.ttc'
    f = ImageFont.truetype(song, 72, index=0)
    small = ImageFont.truetype(bask, 20)
    num = ImageFont.truetype(bask, 22)
    ink = '#473d34'
    red = '#995644'
    d.text((30, 16), '刺 猬 邮 差', font=f, fill=ink)
    d.line([(34, 118), (454, 118)], fill='#9c8667', width=2)
    d.text((38, 128), 'P A P E R   P O S T', font=small, fill=ink)
    d.text((382, 127), 'Nº 02', font=num, fill=red)
    return im


# --- 运动轨迹（三站起停 + 结尾告别小镇畅快骑行近 3 秒驶入开阔月夜远山！）---
def world_x(t):
    x = 110.0
    x += (535.0 - 110.0) * smooth(0.00, 2.80, t)      # -> 1号绿屋门左侧（小兔子）
    x += (1555.0 - 535.0) * smooth(6.20, 8.60, t)     # -> 2号黄屋门左侧（袋鼠妈妈）
    x += (2482.0 - 1555.0) * smooth(12.30, 14.80, t)  # -> 3号紫屋门前（大灰狼摸头递信）
    x += (3240.0 - 2482.0) * smooth(20.15, 23.00, t)  # -> 告别小镇，畅快骑行 758px 驶入开阔静谧月夜！
    return x


def layout(t):
    wx = world_x(t)
    # 结尾驶离小镇后，刺猬停留在画面偏左 (430px)，右侧展开宽广的靛蓝星空与木杆弯月！
    screen_x = (360.0
                + 240.0 * smooth(0.0, 2.5, t)
                - 60.0 * smooth(13.0, 15.2, t)
                - 110.0 * smooth(20.2, 23.0, t))
    cam = wx - screen_x
    return screen_x, cam


def stage(t):
    hero_x, cam = layout(t)
    rabbit_im, rabbit_lip_im, kangaroo_im, k_poses, wolf_im, wolf_arm_parts, poses = load_characters()

    # 昼夜过渡因子（0 = 暖杏黄昏，1 = 靛蓝星空）
    night = smooth(950.0, 2050.0, cam)

    # 1) 天空与远山视差
    sky_off = round(max(0, min(SKY.width - WIDTH, 20 + cam * 0.72)))
    frame = Image.new('RGBA', (WIDTH, HEIGHT), (42, 46, 76, 255))
    sky_crop = SKY.crop((sky_off, 0, sky_off + WIDTH, min(SKY.height, HEIGHT))).convert('RGBA')
    frame.alpha_composite(sky_crop, (0, 0))

    # 2) 夜空星辰（右侧冷蓝夜空）
    d = ImageDraw.Draw(frame)
    stars = [
        (1380, 145, 7), (1590, 88, 6), (1820, 128, 9), (1960, 275, 5),
        (2120, 108, 7), (2260, 320, 6), (2390, 65, 5), (2590, 165, 7),
        (2780, 225, 8), (2940, 110, 6), (3120, 190, 8), (3280, 95, 5),
    ]
    for k, (wx, sy, rr) in enumerate(stars):
        sx = wx - cam * 0.36
        if -20 < sx < WIDTH + 20:
            r2 = rr * (1 + 0.14 * math.sin(t * 1.6 + k))
            pts = [(sx, sy - r2), (sx + r2 * .24, sy - r2 * .21), (sx + r2 * .82, sy),
                   (sx + r2 * .22, sy + r2 * .22), (sx, sy + r2), (sx - r2 * .2, sy + r2 * .2),
                   (sx - r2 * .78, sy), (sx - r2 * .2, sy - r2 * .22)]
            d.polygon(pts, fill='#f5d99e')

    # 3) 剪纸云朵
    clouds = [(150, 215), (760, 105), (1280, 220), (1920, 330), (2290, 240), (2680, 120), (3050, 250)]
    for k, (wx, y) in enumerate(clouds):
        with_shadow(frame, wx - cam * 0.44 + 3 * math.sin(t * 0.4 + k), y, cloud(k))

    # 4) 吊线太阳下降 + 立杆弯月上升与三鸟落月弹性摇晃！
    sun_pair, moon_base = ornaments()
    sun_x = 220 - cam * 0.24
    sun_y = 165 + 480 * smooth(0.8, 10.5, t)
    d.line([(sun_x, 0), (sun_x, sun_y - 60)], fill='#a77b54', width=3)
    with_shadow(frame, sun_x - 94, sun_y - 94, sun_pair)

    moon_x = 2435 - cam * 0.28
    moon_y = 430 - 195 * smooth(9.5, 19.5, t)
    # 计算三只折纸白鸽落月引发的阻尼摇晃角度（25.55 / 25.90 / 26.25s）
    moon_wobble = 0.0
    for land_t, amp in [(25.55, 9.5), (25.90, 7.5), (26.25, 6.5)]:
        if t >= land_t:
            dt = t - land_t
            moon_wobble += amp * math.sin(dt * 11.5) * math.exp(-dt * 2.6)
    moon_rot = moon_base.rotate(moon_wobble, resample=Image.Resampling.BICUBIC, expand=True)
    # 弯月木杆（随弯月顶部微微跟摆）
    rod_top_x = moon_x + 2 - moon_wobble * 1.4
    d.line([(rod_top_x, moon_y + 52), (moon_x + 2, GROUND_TOP + 6)], fill='#a88e78', width=4)
    with_shadow(frame, moon_x - moon_rot.width / 2, moon_y - moon_rot.height / 2, shadow(moon_rot, 0.32, 4, (4, 6)))

    # --- 三幕角色回调与门开合状态 ---
    # 1号绿屋（兔子）
    door0 = smooth(2.85, 3.50, t) * (1.0 - smooth(5.55, 6.20, t))
    # 2号黄屋（袋鼠）
    door1 = smooth(8.65, 9.30, t) * (1.0 - smooth(11.60, 12.28, t))
    # 3号紫屋（大灰狼——推开后一直开着温柔目送到片尾）
    door2 = smooth(14.85, 15.55, t)

    # 记录门内信封交接点与需在门洞外小幅探出的“嘴叼信封”
    hand_anchors = {}

    def occ_rabbit_in_door(door_canvas, rect):
        """小兔子站在荷兰半截门后方，腰部自然藏在下半扇木门后，绝无半身悬空或穿石框！
        3.05..3.98s 嘴里真正叼着信封（上唇压住信封右角，信封向左下自然斜垂）。"""
        dx, dy, dw, dh = rect
        # 角色从门内阴影里缓缓上前探身，门合上时缩回
        pop = smooth(3.15, 3.65, t) * (1.0 - smooth(5.35, 5.85, t))
        if pop < 0.02:
            return
        lean = smooth(3.75, 4.15, t) * (1.0 - smooth(4.65, 5.15, t))
        # 开心微跳 + 交完信后的两下欢快小跳（4.65..5.45s）
        hop = abs(math.sin(max(0.0, t - 3.2) * 7.0)) * 7.0 * pop * (1.0 - 0.55 * lean)
        if 4.65 <= t <= 5.45:
            hop += abs(math.sin((t - 4.65) / 0.80 * math.pi * 2.0)) * 9.0
        rh = round(dh * 0.80)
        rw = round(rabbit_im.width * rh / rabbit_im.height)

        # 在兔子局部画布里把“嘴里叼信”与“上唇压边”先合成一体，这样旋转点头时信封 100% 锁死在嘴里！
        pad_l = 48
        comp = Image.new('RGBA', (rw + pad_l, rh))
        r_body = rabbit_im.resize((rw, rh), LANCZOS)
        r_lip = rabbit_lip_im.resize((rw, rh), LANCZOS)
        comp.alpha_composite(r_body, (pad_l, 0))

        # 咬合点坐标（在 comp 中）
        bite_x = pad_l + rw * 0.195
        bite_y = rh * 0.625

        holding_in_mouth = (t < 4.02)
        if holding_in_mouth:
            # 精致口叼信封，右顶角插进上下唇之间，向左下自然斜垂 16°，完整清晰露出！
            env = letter_art('#4f8562', 0.62).rotate(16.0, resample=Image.Resampling.BICUBIC, expand=True)
            ex = round(bite_x - env.width * 0.80)
            ey = round(bite_y - env.height * 0.22)
            pos(comp, ex, ey, env)
            # 上嘴唇与小棕鼻盖在信封角前面 -> 真·用嘴叼着！
            comp.alpha_composite(r_lip, (pad_l, 0))

        # 轻微开心点头旋转
        rot = 6.5 * lean + 2.2 * math.sin(t * 6.5) * pop
        comp_rot = comp.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)

        # 兔子稳稳站在矮荷兰半门（24%）后方，完整露出头部、嘴叼整封信与绿马甲上半部，腰底藏在半门后零悬空！
        rx = round(dw * 0.50 - comp_rot.width * 0.50 + 10 * (1 - pop) - 6 * lean)
        ry = round(dh * 0.82 - comp_rot.height + 6 - hop)
        with_shadow(door_canvas, rx, ry, shadow(comp_rot, 0.22, 3, (3, 4)))

        hand_anchors['rabbit_mouth'] = (dx + rx + pad_l * 0.72, dy + ry + comp_rot.height * 0.63)
        hand_anchors['rabbit_heart'] = (dx + dw * 0.48, dy + dh * 0.16)

    def occ_kangaroo_in_door(door_canvas, rect):
        """袋鼠妈妈 4 格手绘取信递信表演：
        格0开门微笑 -> 格1低头伸爪进肚兜摸信 -> 格2从肚兜抽出信举在胸前 -> 格3探爪向前递信！
        格0/1/2严格在门洞内绘制；格3向外伸出的手臂与信封在前景叠加（身体仍对齐门内零跳动！）。"""
        dx, dy, dw, dh = rect
        pop = smooth(8.95, 9.45, t) * (1.0 - smooth(11.45, 11.98, t))
        if pop < 0.02 or len(k_poses) < 4:
            return
        # 选择当前时刻对应的袋鼠动作格
        if t < 9.52:
            k_idx = 0      # 开门微笑亮相
        elif t < 10.05:
            k_idx = 1      # 低头伸爪进肚兜摸出信封！
        elif t < 10.48:
            k_idx = 2      # 亲手把信封从肚兜抽出来举高！
        elif t < 11.02:
            k_idx = 3      # 开心伸爪向左前方把信递给刺猬！
        else:
            k_idx = 0      # 交完信微笑目送

        kh = round(dh * 0.88)
        k_src = k_poses[k_idx]
        kw = round(k_src.width * kh / k_src.height)
        im = k_src.resize((kw, kh), LANCZOS)
        breathe = 1.6 * math.sin(t * 3.6) * pop
        # 4 格均以右侧躯干对齐到门洞右侧内沿 (dw - 14)，切帧时袋鼠和小宝宝纹丝不动！
        kx = round(dw - 14 - kw + 18 * (1 - pop))
        ky = round(dh - kh + 2 + breathe)

        if k_idx in (2, 3):
            # 格 2（举高信封）和格 3（探爪递信）均在门框前景层绘制（严格裁剪右沿与底沿），
            # 让袋鼠抽出的完整信封与伸出的小爪子绝不被左石门框切掉半角！
            hand_anchors['kangaroo_reach_overlay'] = (im, dx + kx, dy + ky, dx + dw - 6, dy + dh)
        else:
            with_shadow(door_canvas, kx, ky, shadow(im, 0.24, 3, (3, 4)))
        hand_anchors['kangaroo_pouch'] = (dx + kx + kw * 0.14, dy + ky + kh * 0.56)

    def occ_wolf_in_door(door_canvas, rect):
        if wolf_im is None:
            return
        dx, dy, dw, dh = rect
        pop = smooth(15.05, 15.60, t)
        if pop < 0.02:
            return
        # 递信阶段 (18.28..19.12s) 时大灰狼稍微站稳直身，避免狼鼻太靠前挡住递出的信封
        pat_lean = smooth(16.45, 16.95, t) * (1.0 - smooth(18.12, 18.42, t))
        wh = round(dh * 0.98)
        ww = round(wolf_im.width * wh / wolf_im.height)
        im = wolf_im.resize((ww, wh), LANCZOS)
        im = grade_night(im, night * 0.35, warm_spill=0.65)
        rot = 4.0 * pat_lean + 0.9 * math.sin(t * 2.4) * pop
        im = im.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)
        # 摸头时大灰狼温柔迈出半步微探出身（24px）凑近安抚小刺猬，同时右侧与底部严丝合缝贴合门框！
        wx = round(dw * 0.50 - im.width * 0.50 + 18 * (1 - pop) - 24 * pat_lean)
        wy = round(dh - im.height + 5 + 2 * pat_lean)
        if pat_lean > 0.05:
            # 探身安抚时允许狼鼻和帽檐微探出门洞左沿（右沿和底沿依然严格贴门框裁剪！）
            hand_anchors['wolf_lean_overlay'] = (im, dx + wx, dy + wy, dx + dw - 6, dy + dh)
        else:
            # 阶段 C（挥手再见）时，把大灰狼的远侧右手先画在狼身后面（door_canvas 底层），再盖上狼身，做出 100% 自然的右肩出臂！
            hand_anchors['wolf_door_body'] = (im, dx + wx, dy + wy, dx + dw - 6, dy + dh)
            with_shadow(door_canvas, wx, wy, shadow(im, 0.26, 3, (3, 4)))
        hand_anchors['wolf_shoulder'] = (dx + wx + im.width * 0.48, dy + wy + im.height * 0.65)
        hand_anchors['wolf_right_shoulder'] = (dx + wx + im.width * 0.34, dy + wy + im.height * 0.66)
        hand_anchors['wolf_height'] = wh
        hand_anchors['wolf_door_right'] = dx + dw - 6

    # 5) 绘制三座房屋（1号绿屋采用矮童话荷兰半截门 dutch=0.22，藏住兔子腰底且完整露出嘴叼信与绿马甲！）
    houses_cfg = [
        (0, 620, 654, door0, occ_rabbit_in_door, 0.22),
        (1, 1520, 710, door1, occ_kangaroo_in_door, 0.0),
        (2, 2480, 660, door2, occ_wolf_in_door, 0.0),
    ]
    for idx, xw, hh, d_open, fn, dutch in houses_cfg:
        h_asset, _ = house(idx, hh)
        hy = GROUND_TOP + 8 - hh
        # 先画烟囱缓缓升起的剪纸小烟团（在屋顶烟囱口上方自然飘起）
        draw_chimney_smoke(frame, xw - cam, hy, h_asset.width, hh, idx, t)
        draw_house_with_door(frame, idx, xw - cam, hh, d_open, fn, dutch_bottom_ratio=dutch)
        # 叠加暖窗与紫屋门灯的呼吸灯箱柔光
        draw_house_lamp_bloom(frame, xw - cam, hy, h_asset.width, hh, idx, t, night)

    # 兔子交完信后从门洞上方缓缓升起一颗暖粉手工剪纸小爱心（4.65..5.65s）
    if 4.65 <= t <= 5.65 and 'rabbit_heart' in hand_anchors:
        q_h = (t - 4.65) / 1.00
        hx0, hy0 = hand_anchors['rabbit_heart']
        h_im, h_pad = paper_heart()
        sc = 0.55 + 0.45 * math.sin(min(1.0, q_h * 2.2) * math.pi * 0.5)
        alp = math.sin(math.pi * q_h) ** 0.7
        h_sc = h_im.resize((max(8, round(h_im.width * sc)), max(8, round(h_im.height * sc))), LANCZOS)
        ha = np.asarray(h_sc.getchannel('A'), dtype=np.float32) * alp
        h_sc.putalpha(Image.fromarray(np.clip(ha, 0, 255).astype(np.uint8)))
        pos(frame, hx0 - h_sc.width * 0.5 + 8 * math.sin(q_h * 5.0), hy0 - 52 * q_h - h_sc.height * 0.5, h_sc)

    # 通用大灰狼两节弯肘红毛衣手臂绘制函数（支持摸头/右手递信/右手挥手再见，可画在狼身之后或前景层！）
    def draw_wolf_two_segment_arm(shx, shy, paw_x, paw_y, wh_ref, right_lim, holding_letter=False, seg_ratio=0.205, bend_down=True, flip_paw=False, single_forearm=False):
        u_src, f_src = wolf_arm_parts
        if flip_paw:
            f_src = ImageOps.flip(f_src)
        seg_h = max(26, round(wh_ref * seg_ratio))
        u_w = round(u_src.width * seg_h / u_src.height * (1.12 if not single_forearm else 0.96))
        f_w = round(f_src.width * seg_h / f_src.height * (1.12 if not single_forearm else 1.00))

        def place_seg(src_im, target_w, p_right, p_left, clamp_right=True):
            seg = src_im.resize((target_w, seg_h), LANCZOS)
            seg = grade_night(seg, night * 0.32, warm_spill=0.65)
            ang = math.degrees(math.atan2(-(p_left[1] - p_right[1]), -(p_left[0] - p_right[0])))
            rot = seg.rotate(-ang, resample=Image.Resampling.BICUBIC, expand=True)
            sh_im, pad = shadow(rot, 0.22, 3, (3, 4))
            mx, my = (p_right[0] + p_left[0]) * 0.5, (p_right[1] + p_left[1]) * 0.5
            x0, y0 = round(mx - rot.width * 0.5) - pad, round(my - rot.height * 0.5) - pad
            if clamp_right and x0 + sh_im.width > right_lim:
                kw_keep = max(1, round(right_lim) - x0)
                sh_im = sh_im.crop((0, 0, kw_keep, sh_im.height))
            pos(frame, x0, y0, sh_im)

        if single_forearm:
            # 远侧右手从胸口后方自然平伸而出，信封清晰展示在狼爪与刺猬手心之间！
            place_seg(f_src, f_w, (shx, shy), (paw_x, paw_y), clamp_right=False)
            if holding_letter:
                place_letter(frame, paw_x - 24, paw_y - 3, -6.0, seal='#b34f3b', scale=0.68)
            return paw_x, paw_y

        L1 = u_w * 0.66
        L2 = f_w * 0.70
        dx, dy = paw_x - shx, paw_y - shy
        dist = max(12.0, math.hypot(dx, dy))
        max_reach = L1 + L2 - 3.0
        min_reach = abs(L1 - L2) + 8.0
        if dist > max_reach:
            scale_d = max_reach / dist
            paw_x, paw_y = shx + dx * scale_d, shy + dy * scale_d
            dx, dy = paw_x - shx, paw_y - shy
            dist = max_reach
        elif dist < min_reach:
            scale_d = min_reach / dist
            paw_x, paw_y = shx + dx * scale_d, shy + dy * scale_d
            dx, dy = paw_x - shx, paw_y - shy
            dist = min_reach
        along = (L1 * L1 - L2 * L2 + dist * dist) / (2.0 * dist)
        high = math.sqrt(max(0.0, L1 * L1 - along * along))
        nx, ny = -dy / dist, dx / dist
        e1 = (shx + along * dx / dist + high * nx, shy + along * dy / dist + high * ny)
        e2 = (shx + along * dx / dist - high * nx, shy + along * dy / dist - high * ny)
        elx, ely = (e1 if e1[1] >= e2[1] else e2) if bend_down else (e1 if e1[1] <= e2[1] else e2)

        place_seg(u_src, u_w, (shx, shy), (elx, ely), clamp_right=True)
        if holding_letter:
            place_letter(frame, paw_x - 16, paw_y + 2, -6.0, seal='#b34f3b', scale=0.64)
        place_seg(f_src, f_w, (elx, ely), (paw_x, paw_y), clamp_right=False)
        return paw_x, paw_y

    # 袋鼠格 2/3 先画在前景层；大灰狼的远侧右手（阶段 B 递信 / 阶段 C 挥手再见）严格画在狼身之前，
    # 再把狼身叠在右手肩根之上，让右手从右肩胸后自然伸出，100% 符合人体结构！
    if 'kangaroo_reach_overlay' in hand_anchors:
        o_im, ox0, oy0, o_rlim, o_blim = hand_anchors['kangaroo_reach_overlay']
        o_sh, o_pad = shadow(o_im, 0.25, 3, (3, 4))
        px0, py0 = round(ox0) - o_pad, round(oy0) - o_pad
        cw_keep = max(1, min(o_sh.width, round(o_rlim) - px0))
        ch_keep = max(1, min(o_sh.height, round(o_blim) - py0))
        pos(frame, px0, py0, o_sh.crop((0, 0, cw_keep, ch_keep)))

    # 阶段 B（18.28..19.12s 右手递信）与 阶段 C（20.05..21.85s 右手挥手再见）：先画在狼身之后（右肩出臂）！
    arm_vis_give = smooth(18.28, 18.58, t) * (1.0 - smooth(18.92, 19.12, t))
    arm_vis_bye = smooth(20.05, 20.38, t) * (1.0 - smooth(21.45, 21.85, t))
    if arm_vis_give > 0.02 and 'wolf_right_shoulder' in hand_anchors:
        shx_r, shy_r = hand_anchors['wolf_right_shoulder']
        wh_ref = hand_anchors.get('wolf_height', 175)
        rlim = hand_anchors.get('wolf_door_right', WIDTH)
        # 提前算刺猬掌心大致位置（与下方 hand_x/hand_y 一致）
        _hl = hero_x - (148 + OX) * SCALE
        _ht = BASE_Y - (275 + OY) * SCALE
        _hx = _hl + round(PUP_W * SCALE) * 0.665
        _hy = _ht + round(PUP_H * SCALE) * 0.430
        rest_rx, rest_ry = shx_r - 22, shy_r + 8
        px = mix(rest_rx, _hx + 18, arm_vis_give)
        py = mix(rest_ry, _hy - 2, arm_vis_give)
        holding = (t < 18.94)
        draw_wolf_two_segment_arm(shx_r + 6, shy_r + 2, px, py, wh_ref, rlim, holding_letter=holding, seg_ratio=0.195, flip_paw=True, single_forearm=True)

    if arm_vis_bye > 0.02 and 'wolf_right_shoulder' in hand_anchors:
        shx_r, shy_r = hand_anchors['wolf_right_shoulder']
        wh_ref = hand_anchors.get('wolf_height', 175)
        rlim = hand_anchors.get('wolf_door_right', WIDTH)
        # 大灰狼站在门洞里，远侧右手从右肩侧前方优雅高举挥手再见（清晰在狼鼻左侧挥动，绝不挡脸、绝不叠在骑走的刺猬背上！）
        sway = math.sin((t - 20.15) * 7.0)
        bye_x = shx_r - 82 + 12 * sway
        bye_y = shy_r - 68 + 5 * abs(sway)
        px = mix(shx_r - 28, bye_x, arm_vis_bye)
        py = mix(shy_r + 4, bye_y, arm_vis_bye)
        draw_wolf_two_segment_arm(shx_r + 2, shy_r + 2, px, py, wh_ref, rlim, holding_letter=False, seg_ratio=0.195, bend_down=True, flip_paw=True)

    # 再把大灰狼身体盖在右肩根之上，让右手自然从狼身胸后伸出！
    for wkey in ('wolf_lean_overlay', 'wolf_door_body'):
        if wkey in hand_anchors:
            o_im, ox0, oy0, o_rlim, o_blim = hand_anchors[wkey]
            o_sh, o_pad = shadow(o_im, 0.25, 3, (3, 4))
            px0, py0 = round(ox0) - o_pad, round(oy0) - o_pad
            cw_keep = max(1, min(o_sh.width, round(o_rlim) - px0))
            ch_keep = max(1, min(o_sh.height, round(o_blim) - py0))
            pos(frame, px0, py0, o_sh.crop((0, 0, cw_keep, ch_keep)))

    # 6) 无缝石子路
    tiled_loop(frame, ROAD_LOOP, cam, GROUND_TOP)

    # 7) 刺猬邮差渲染：骑行段使用 IK 自行车无缝踩踏，停车演戏段无缝切入 6 格大师手绘剪纸动作表！
    wx_now = world_x(t)
    ph = (wx_now - 110.0) / 285.0 * TAU
    spin = (wx_now - 110.0) / (42.0 * SCALE)

    # 被大灰狼温柔摸头两拍（17.02s 与 17.65s）
    pat1 = math.exp(-((t - 17.02) / 0.19) ** 2)
    pat2 = math.exp(-((t - 17.65) / 0.19) ** 2)
    pat_squish = min(1.0, 0.85 * pat1 + 0.90 * pat2)

    # 邮包中递增的信件数（骑行段 IK 纸偶：20.15..23.02s 满载 3 封信畅快骑入月夜，23.02s 起三封信浮出变白鸽！）
    bag_letters = 0
    if t >= 5.10:
        bag_letters = 1
    if t >= 11.65:
        bag_letters = 2
    if 19.50 <= t < 23.02:
        bag_letters = 3
    elif 23.02 <= t < 23.16:
        bag_letters = 2
    elif 23.16 <= t < 23.30:
        bag_letters = 1
    elif t >= 23.30:
        bag_letters = 0

    # 选择当前时刻对应的手绘停车表演帧（None 表示处于骑行段，走 IK 纸偶）
    active_pose = None
    if 3.80 <= t < 4.50:
        active_pose = 'pose_0_reach'    # 绿屋伸手接兔子信
    elif 4.50 <= t < 5.20:
        active_pose = 'pose_1_stow'     # 低头微笑亲手把信塞进邮包！
    elif 5.20 <= t < 5.95:
        active_pose = 'pose_2_thanks'   # 弯眼开心致谢
    elif 10.38 <= t < 11.05:
        active_pose = 'pose_0_reach'    # 黄屋伸手接袋鼠信
    elif 11.05 <= t < 11.72:
        active_pose = 'pose_1_stow'     # 亲手塞进邮包！
    elif 11.72 <= t < 12.28:
        active_pose = 'pose_2_thanks'   # 弯眼开心致谢
    elif 15.35 <= t < 16.52:
        active_pose = 'pose_3_startle'  # 见大灰狼吓到瞪大眼、张o嘴、邮差帽飞起！
    elif 16.52 <= t < 18.28:
        active_pose = 'pose_4_blush'    # 被大灰狼摸头后的幸福低头弯眼笑 + 暖腮红！
    elif 18.28 <= t < 19.02:
        active_pose = 'pose_0_reach'    # 开心伸手接大灰狼的第 3 封信
    elif 19.02 <= t < 19.62:
        active_pose = 'pose_1_stow'     # 亲手把大灰狼的信珍重塞进邮包！
    elif 19.62 <= t < 20.15:
        active_pose = 'pose_2_thanks'   # 向慈祥大灰狼弯眼开心致谢告别！
    elif t >= 23.45:
        active_pose = 'pose_5_wave'     # 三封信浮空展开为白鸽瞬间，刺猬抬头大笑举手目送飞向弯月！

    warm_near = max(door0 * 0.75, door1 * 0.80, door2 * 0.90)

    hero_left = hero_x - (148 + OX) * SCALE
    hero_top = BASE_Y - (275 + OY) * SCALE
    pw_sc, ph_sc = round(PUP_W * SCALE), round(PUP_H * SCALE)

    # 接地接触阴影
    shade = Image.new('RGBA', (460, 56))
    ImageDraw.Draw(shade).ellipse((18, 14, 440, 38), fill=(52, 34, 30, 82))
    shade = shade.filter(ImageFilter.GaussianBlur(7))
    pos(frame, hero_x - 230, BASE_Y - 18, shade)

    jitter_x, jitter_y = 0.0, 0.0
    if active_pose is not None and active_pose in poses:
        pup_im = poses[active_pose].resize((pw_sc, ph_sc), LANCZOS)
        # 细节微动：受惊瞬间轻微震颤 + 摸头两拍柔和微沉回弹（保持车轮贴地不动感）
        if active_pose == 'pose_3_startle':
            dt_s = t - 15.35
            jitter_x = -6.0 * math.exp(-dt_s * 3.5) + 3.0 * math.sin(dt_s * 38.0) * math.exp(-dt_s * 4.5)
        elif active_pose == 'pose_4_blush' and pat_squish > 0.02:
            # 仅上半身轻微柔和微沉 2.5%，底部车轮严格贴地
            sq_h = round(ph_sc * (1.0 - 0.022 * pat_squish))
            sq_im = pup_im.resize((pw_sc, sq_h), LANCZOS)
            canvas_sq = Image.new('RGBA', (pw_sc, ph_sc))
            canvas_sq.alpha_composite(sq_im, (0, ph_sc - sq_h))
            pup_im = canvas_sq
        elif active_pose == 'pose_5_wave':
            # 挥手目送时极轻柔呼吸微晃
            jitter_y = -2.5 * abs(math.sin((t - 23.15) * 4.5))
    else:
        look_ride = 0.55 * smooth(21.60, 23.00, t)
        pup_im = puppet_unified(ph, spin, look=look_ride, bag_letters=bag_letters).resize((pw_sc, ph_sc), LANCZOS)

    pup_im = grade_night(pup_im, night * 0.82, warm_spill=warm_near)
    with_shadow(frame, hero_left + jitter_x, hero_top + jitter_y, shadow(pup_im, 0.25, 3, (5, 6)))

    # 精准锚定 pose_0_reach 摊开手掌中心 (0.665, 0.430) 与 pose_4_blush 帽顶中心 (0.525, 0.255)
    hand_x = hero_left + pw_sc * 0.665
    hand_y = hero_top + ph_sc * 0.430
    bag_x = hero_left + pw_sc * 0.31
    bag_y = hero_top + ph_sc * 0.56
    head_top_x = hero_left + pw_sc * 0.525
    head_top_y = hero_top + ph_sc * (0.255 + 0.015 * pat_squish)

    # 8) 刺猬在紫屋门前：阶段 A 温柔摸头(16.48..18.28s)画在刺猬前景层，让狼掌温柔轻覆帽顶；
    # 阶段 B 右手递信与阶段 C 右手挥手再见已严格画在狼身右肩后方层，此处仅补 18.94..19.02s 交接瞬间信封。
    arm_vis_pat = smooth(16.48, 16.82, t) * (1.0 - smooth(18.02, 18.28, t))
    if arm_vis_pat > 0.02 and 'wolf_shoulder' in hand_anchors:
        wh_ref = hand_anchors.get('wolf_height', 175)
        rlim = hand_anchors.get('wolf_door_right', WIDTH)
        shx, shy = hand_anchors['wolf_shoulder']
        rest_x, rest_y = shx - 32, shy + 24
        pat_y = head_top_y - 14 - 12 * (1.0 - pat_squish) * arm_vis_pat
        pat_x = head_top_x + 12 - 4 * math.sin(max(0.0, t - 16.9) * 4.5)
        px = mix(rest_x, pat_x, arm_vis_pat)
        py = mix(rest_y, pat_y, arm_vis_pat)
        draw_wolf_two_segment_arm(shx, shy, px, py, wh_ref, rlim, holding_letter=False, seg_ratio=0.255, bend_down=True, flip_paw=False)
    if 18.94 <= t < 19.02:
        place_letter(frame, hand_x + 4, hand_y - 2, -4.0, seal='#b34f3b', scale=0.65)

    # 9) 第 1 封信（4.02s 离开小兔子嘴 -> 4.48s 稳稳落入刺猬 pose_0_reach 掌心；4.50s 切 pose_1_stow 自带手中信封塞包！）
    if 4.02 <= t < 4.50 and 'rabbit_mouth' in hand_anchors:
        rmx, rmy = hand_anchors['rabbit_mouth']
        q = smooth(4.02, 4.46, t)
        lx = mix(rmx, hand_x + 4, q)
        ly = mix(rmy, hand_y - 2, q) - 8 * math.sin(math.pi * q)
        place_letter(frame, lx, ly, mix(16.0, -4.0, q), seal='#4f8562', scale=0.65)

    # 10) 第 2 封信由袋鼠格 1/2/3 手绘亲手从肚兜掏出并递到刺猬手边（10.48..11.02s 袋鼠格 3 已拿着信递出！
    # 仅在 10.95..11.05s 极短交接瞬间无缝过渡到刺猬掌心，11.05s 切 pose_1_stow 亲手塞入邮包！）
    if 10.96 <= t < 11.05:
        place_letter(frame, hand_x + 4, hand_y - 2, -4.0, seal='#d49a3a', scale=0.65)

    # 11) 结尾高潮：月夜停稳后，三封信先带暖金微光从邮包优雅浮空排开 -> 依次展翅化作三只折纸白鸽飞向弯月（附星屑尾迹！）
    birds_cfg = [
        # (浮空时间, 起飞变鸟时间, 落月时间, 色号, 火漆色, 浮空悬停偏移(hx,hy), 落月相对偏移(dx, dy), 弧高, 尺寸缩放)
        (23.02, 23.45, 25.55, 0, '#4f8562', (220, -185), (-16, 46), 205, 0.94),  # 绿屋兔子信鸽
        (23.16, 23.85, 25.90, 1, '#d49a3a', (295, -230), (14, 16), 245, 1.00),   # 黄屋袋鼠信鸽
        (23.30, 24.25, 26.25, 2, '#b34f3b', (245, -280), (-4, -34), 275, 0.90),  # 紫屋大灰狼信鸽
    ]
    d_star = ImageDraw.Draw(frame)
    for float_t, start_t, land_t, tint, seal, (hdx, hdy), (mdx, mdy), arc_h, bscale in birds_cfg:
        if t < float_t:
            continue
        hover_x = bag_x + hdx
        hover_y = bag_y + hdy
        if t < start_t:
            # 魔法仪式感阶段：信封从邮包口缓缓浮起到半空悬停，带温柔暖金微光！
            qf = smooth(float_t, min(start_t, float_t + 0.34), t)
            fx = mix(bag_x + 12, hover_x, qf)
            fy = mix(bag_y - 10, hover_y, qf) - 22 * math.sin(math.pi * qf) + 5 * math.sin((t - float_t) * 6.0)
            draw_soft_glow(frame, fx, fy, 46, 36, (255, 224, 148), round(48 * qf))
            place_letter(frame, fx, fy, -12 + 16 * qf + 4 * math.sin((t - float_t) * 5.0), seal=seal, scale=0.62 + 0.16 * qf)
            continue

        q = smooth(start_t, land_t, t)
        rad_w = math.radians(-moon_wobble)
        ex = moon_x + mdx * math.cos(rad_w) - mdy * math.sin(rad_w)
        ey = moon_y + mdx * math.sin(rad_w) + mdy * math.cos(rad_w)

        def bird_xy(qq):
            xx = mix(hover_x, ex, qq)
            yy = mix(hover_y, ey, qq) - arc_h * math.sin(math.pi * qq) + 14 * math.sin(qq * math.pi * 3) * (1 - qq)
            return xx, yy

        bx, by = bird_xy(q)

        # 白鸽划过夜空留下的极细暖金四角纸星屑尾迹
        if q > 0.05 and t < land_t + 0.65:
            for sk in range(1, 6):
                qt = q - sk * 0.055
                if qt <= 0.02 or qt >= 0.98:
                    continue
                tx, ty = bird_xy(qt)
                ty += sk * 5.0 + 3.0 * math.sin(t * 4.0 + sk + tint)
                fade = max(0.0, 1.0 - sk * 0.18) * (1.0 - smooth(land_t, land_t + 0.65, t))
                rr = (5.2 - sk * 0.55) * (0.75 + 0.25 * math.sin(t * 7.0 + sk * 2))
                if fade > 0.08 and rr > 1.2:
                    pts = [(tx, ty - rr), (tx + rr * .26, ty - rr * .24), (tx + rr * .85, ty),
                           (tx + rr * .24, ty + rr * .24), (tx, ty + rr), (tx - rr * .24, ty + rr * .24),
                           (tx - rr * .85, ty), (tx - rr * .24, ty - rr * .24)]
                    d_star.polygon(pts, fill=(252, 232, 168, round(215 * fade)))

        if t < land_t:
            phase = round(16 * ((t - start_t) * 3.0)) % 16
        else:
            phase = round(mix(2, -2, smooth(land_t, land_t + 0.42, t))) % 16

        pair = bird_art(phase, tint)
        b_im, _ = pair
        factor = (0.52 + 0.48 * smooth(start_t, start_t + 0.34, t)) * (1.0 - 0.32 * q) * bscale
        bw, bh = max(12, round(b_im.width * factor)), max(12, round(b_im.height * factor))
        # 展翅瞬间一缕柔光绽放
        if t < start_t + 0.40:
            draw_soft_glow(frame, bx, by, 54, 44, (255, 228, 158), round(56 * (1.0 - (t - start_t) / 0.40)))
        pos(frame, bx - bw * 0.52, by - bh * 0.56, b_im.resize((bw, bh), LANCZOS))

        fold = 1.0 - smooth(start_t, start_t + 0.36, t)
        if fold > 0.03:
            fl = letter_art(seal, 0.78)
            fl = fl.resize((max(8, round(fl.width * (0.45 + 0.55 * fold))), max(4, round(fl.height * fold))), LANCZOS)
            fl = fl.rotate(-10 * fold, resample=Image.Resampling.BICUBIC, expand=True)
            fl.putalpha(fl.getchannel('A').point(lambda n: round(n * fold)))
            pos(frame, bx - fl.width / 2, by - fl.height / 2, fl)

    # 月夜暖金萤火虫（19.2s 起在开阔夜空与草丛间悠悠漂浮微闪！）
    ff_vis = smooth(19.2, 21.5, t)
    if ff_vis > 0.02:
        fireflies = [
            (2850, 740, 0.8, 0.0), (3040, 620, 1.1, 1.4), (3220, 770, 0.9, 2.7),
            (3390, 560, 1.0, 0.9), (3560, 710, 0.75, 3.8), (3740, 640, 1.15, 2.1),
            (3910, 760, 0.85, 4.9), (4120, 580, 0.95, 1.7), (4280, 720, 1.05, 3.2),
        ]
        for wx_f, wy_f, spd, ph_f in fireflies:
            fx = wx_f - cam * 0.92 + 24 * math.sin(t * spd + ph_f)
            fy = wy_f + 16 * math.cos(t * spd * 0.8 + ph_f)
            if -30 < fx < WIDTH + 30:
                twk = (0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 2.8 * spd + ph_f))) * ff_vis
                draw_soft_glow(frame, fx, fy, 18, 18, (255, 224, 126), round(68 * twk))
                d_star.ellipse((fx - 2.5, fy - 2.5, fx + 2.5, fy + 2.5), fill=(255, 248, 204, round(240 * twk)))

    # 12) 前景绿叶花丛（随夜色略微压暗）
    flw = grade_night(FLOWER_LOOP, night * 0.65)
    tiled_loop(frame, flw, cam * 1.085 + 80, GROUND_TOP + 42)

    # 13) 温柔的导演镜头呼吸推近：绿屋/黄屋轻推 1.09×，紫屋大灰狼推至 1.18×，20.15s 驶离紫屋时优雅拉回 1.00× 全景！
    z1 = 0.09 * smooth(2.70, 3.55, t) * (1.0 - smooth(5.45, 6.35, t))
    z2 = 0.09 * smooth(8.50, 9.35, t) * (1.0 - smooth(11.45, 12.35, t))
    z3 = 0.18 * smooth(14.50, 15.65, t) * (1.0 - smooth(19.90, 21.10, t))
    zoom = 1.0 + max(z1, z2, z3)
    if zoom > 1.002:
        fx = min(WIDTH - 100, max(100, hero_x + 175))
        fy = BASE_Y - 195
        cw, ch = WIDTH / zoom, HEIGHT / zoom
        x0 = max(0.0, min(WIDTH - cw, fx - cw * 0.5))
        y0 = max(0.0, min(HEIGHT - ch, fy - ch * 0.54))
        frame = frame.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch))).resize((WIDTH, HEIGHT), LANCZOS)

    # 13.5) 实物微缩纸剧场“灯箱光学统一收口”：极克制暖冷舞台色温洗色 + 四周柔暗角
    wash_col = (255, 224, 182, round(10 * (1.0 - night))) if night < 0.5 else (66, 86, 148, round(12 * night))
    if wash_col[3] > 0:
        frame.alpha_composite(Image.new('RGBA', (WIDTH, HEIGHT), wash_col))
    frame.alpha_composite(stage_vignette())

    # 14) 片尾悬线撕边牛皮纸片名卡（在开阔静谧的靛蓝夜空正中偏左垂下，画面超级大气舒展！）
    if t >= 25.15:
        ease = smooth(25.15, 25.90, t)
        y = mix(-240, 88, ease)
        if t >= 25.90:
            y += 10 * math.sin((t - 25.90) * 5.5) * math.exp(-(t - 25.90) * 3.6)
        rot = 2.0 + 4.5 * (1 - ease) + 1.5 * math.exp(-max(0.0, t - 25.90) * 3.0) * math.sin(max(0.0, t - 25.90) * 6.5)
        ticket = title_card().rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)
        cx_card = 760
        d2 = ImageDraw.Draw(frame)
        d2.line([(cx_card + 78, 0), (cx_card + 82, y + 32)], fill='#9e876e', width=3)
        d2.line([(cx_card + 408, 0), (cx_card + 410, y + 24)], fill='#9e876e', width=3)
        with_shadow(frame, cx_card, y, shadow(ticket, 0.38, 5, (6, 8)))

    return frame.convert('RGB')


def render_preview_grid(out_path, times=None):
    """快速导出关键幕审片拼图，便于先校对站位、大小、交互与构图再全量渲染。"""
    if times is None:
        times = [1.2, 3.6, 10.25, 15.65, 17.02, 18.75, 21.6, 24.4, 26.8]
    cols = 3
    rows = (len(times) + cols - 1) // cols
    tw, th = 640, 360
    grid = Image.new('RGB', (tw * cols, th * rows))
    for i, tt in enumerate(times):
        im = stage(tt).resize((tw, th), LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle((8, 8, 118, 34), fill=(20, 20, 28))
        d.text((14, 14), f't={tt:.2f}s', fill=(255, 230, 170))
        grid.paste(im, ((i % cols) * tw, (i // cols) * th))
    grid.save(out_path, quality=92)
    print('Saved preview grid:', out_path)


def main():
    import sys
    if '--part1-preview' in sys.argv:
        render_preview_grid(
            './artifacts/scratch/v2_part1_grid.jpg',
            times=[1.2, 3.55, 4.25, 9.35, 10.15, 10.85],
        )
        return
    if '--preview' in sys.argv:
        render_preview_grid('./artifacts/scratch/v2_preview_grid.jpg')
        return

    part1 = '--part1' in sys.argv
    dur = 13.5 if part1 else DURATION
    out = ROOT / ('刺猬邮差-v2-前半段.mp4' if part1 else '刺猬邮差-v2.mp4')

    with tempfile.TemporaryDirectory() as td:
        sound = Path(td) / '配乐_v2.wav'
        make_audio_v2(sound, DURATION)
        af = 'afade=t=out:st=12.9:d=0.6' if part1 else 'anull'
        cmd = [
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}',
            '-framerate', str(FPS), '-i', '-',
            '-i', str(sound),
            '-vf', 'fps=24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
            '-af', af,
            '-c:v', 'libx264', '-crf', '16', '-preset', 'medium', '-pix_fmt', 'yuv420p',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
            '-movflags', '+faststart', '-t', str(dur), str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        total = round(FPS * dur)
        for i in range(total):
            im = stage(i / FPS)
            proc.stdin.write(im.tobytes())
            if (i + 1) % 40 == 0 or i + 1 == total:
                print(f'Rendered {i + 1}/{total} frames ({(i + 1) / total * 100:.0f}%)', flush=True)
        proc.stdin.close()
        assert proc.wait() == 0
        print('Done:', out)


if __name__ == '__main__':
    main()
