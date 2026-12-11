"""《刺猬邮差 v2》纸偶关节与自行车（1080p 高精超采样 + 惊吓弹帽/摸头回弹/邮包收信递增）。"""
from pathlib import Path
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / '素材'
S = 4
W, H = 320, 310
# 坐标系原点偏移，保证上方弹帽与左侧后仰留足空间
OX, OY = 12, 18
REAR, FRONT, CRANK = (65 + OX, 233 + OY), (232 + OX, 233 + OY), (135 + OX, 229 + OY)
RADIUS = 42
TAU = 2 * math.pi
LANCZOS = Image.Resampling.LANCZOS


def pt(p):
    return (round(p[0] * S), round(p[1] * S))


class Paper:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S))
        self.draw = ImageDraw.Draw(self.im)

    def polygon(self, pts, fill, edge=None):
        q = [pt(p) for p in pts]
        if edge:
            self.draw.polygon([(x + S, y + round(S * 1.6)) for x, y in q], fill=edge)
        self.draw.polygon(q, fill=fill)

    def line(self, pts, color, width=1):
        self.draw.line([pt(p) for p in pts], fill=color, width=max(1, round(width * S)), joint='curve')

    def circle(self, x, y, r, fill=None, outline=None, width=1):
        self.draw.ellipse([pt((x - r, y - r)), pt((x + r, y + r))],
                          fill=fill, outline=outline, width=max(1, round(width * S)))

    def limb(self, a, b, w1, w2, face, shadow):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(1e-5, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        pts = [(a[0] + nx * w1, a[1] + ny * w1), (b[0] + nx * w2, b[1] + ny * w2),
               (b[0] - nx * w2, b[1] - ny * w2), (a[0] - nx * w1, a[1] - ny * w1)]
        self.polygon(pts, face, shadow)
        self.circle(*a, w1, face)
        self.circle(*b, w2, face)

    def stitched(self, pts, col, width=1):
        for a, b in zip(pts, pts[1:]):
            length = math.dist(a, b)
            n = max(1, round(length / 5))
            for i in range(n):
                self.line([tuple(x + (y - x) * k / n for x, y in zip(a, b)) for k in (i + .12, i + .64)], col, width)


def wheel(p, hub, turn):
    x, y = hub
    p.circle(x, y + 1, RADIUS + 1, None, '#342d30', 5.5)
    p.circle(x, y, RADIUS, None, '#503c35', 4.7)
    p.circle(x, y, RADIUS - 3, None, '#f3d2a0', 2.3)
    p.circle(x, y, RADIUS - 5, None, '#90694b', 1.2)
    for k in range(12):
        a = turn + TAU * k / 12
        p.line([(x + 2 * math.cos(a + .6), y + 2 * math.sin(a + .6)),
                (x + 36.3 * math.cos(a), y + 36.3 * math.sin(a))], '#b7895f', 1.5)
    a = turn + .3
    p.circle(x + 35 * math.cos(a), y + 35 * math.sin(a), 2.5, '#f6c35f')
    p.circle(x, y, 6.0, '#735342')
    p.circle(x - 1, y - 1, 3.7, '#f4ca82')


def foot_at(ph):
    return (CRANK[0] + 19 * math.cos(ph), CRANK[1] + 19 * math.sin(ph))


def joints(hip, pedal):
    ankle = (pedal[0] - 9, pedal[1] - 8)
    dx, dy = ankle[0] - hip[0], ankle[1] - hip[1]
    dist = max(1e-4, math.hypot(dx, dy))
    thigh, shin = 36, 40
    # 防止极端后仰时超伸
    dist = min(dist, thigh + shin - 0.5)
    along = (thigh * thigh - shin * shin + dist * dist) / (2 * dist)
    high = math.sqrt(max(0, thigh * thigh - along * along))
    knee = (hip[0] + (along * dx + high * dy) / dist, hip[1] + (along * dy - high * dx) / dist)
    return knee, ankle


def leg(p, hip, ph, near):
    pedal = foot_at(ph)
    knee, ankle = joints(hip, pedal)
    jacket, shade = ('#395856', '#253b39') if near else ('#36505a', '#273940')
    calf = '#71877a' if near else '#536761'
    p.limb(hip, knee, 9.4, 7.9, jacket, shade)
    p.limb(knee, ankle, 7.2, 4.5, calf, shade)
    p.line([(knee[0] - 4, knee[1] + 1), (ankle[0] - 2, ankle[1] - 1)], '#a4a98a' if near else '#78877a', 1.3)
    x, y = pedal
    p.line([CRANK, pedal], '#6a4a3b' if near else '#856853', 3.3)
    p.line([(x - 8, y + 1.3), (x + 7.7, y + 1.3)], '#54392c', 3)
    p.line([(x - 6, y + .1), (x + 7, y + .1)], '#d29a4f', 1.7)
    p.polygon([(x - 15, y - 9), (x - 9, y - 10), (x - 4, y - 7), (x + 2, y - 5),
               (x + 8, y - 4), (x + 9, y - 1), (x + 5, y), (x - 14, y)],
              '#9c4d30' if near else '#714531', '#503b2e')
    p.line([(x - 13, y - .6), (x + 7.7, y - .6)], '#e7b572' if near else '#b79061', 1.5)
    p.line([(x - 8, y - 7), (x - 3, y - 6)], '#edce98', 1.2)


def tubing(p, pts, width=6):
    p.line([(x + .9, y + 1.5) for x, y in pts], '#663e32', width + 1)
    p.line(pts, '#b84d35', width)
    p.line([(x - .5, y - 1.2) for x, y in pts], '#ec9462', max(.9, width * .2))


def bike(p, shake=0.0):
    sh = shake * 2.2
    o = lambda x, y: (x + OX, y + OY)
    for path in [
        [REAR, o(111, 183), CRANK, REAR],
        [CRANK, o(150, 229), o(161, 222), o(198, 176)],
        [o(111, 184), o(117, 208), o(129, 217), o(146, 217), o(192, 173)],
        [o(198, 165), o(209, 202), FRONT]
    ]:
        tubing(p, path, 5 if len(path) < 5 else 5.8)
    p.line([o(199, 171), o(194 + sh * .3, 151), o(198 + sh * .4, 144), o(207 + sh * .5, 143)], '#bba982', 3.7)
    p.line([o(201 + sh * .4, 143), o(212 + sh * .5, 143)], '#523c30', 5.2)
    p.line([o(201, 148), o(215, 157), o(218, 178), o(219, 195)], '#654e3f', 1.1)
    p.circle(201 + OX + sh * .4, 139 + OY, 3.5, '#d1a34d', '#775a3c')
    p.line([o(109, 188), o(106, 176)], '#ad9c79', 4)
    p.polygon([o(91, 173), o(100, 171), o(120, 173), o(121, 175), o(113, 179), o(95, 179)], '#603e2e', '#392d25')
    p.line([o(94, 173), o(115, 174)], '#d9a26a', 1.5)
    p.polygon([o(64, 226), o(132, 218), o(141, 221), o(144, 230), o(138, 237), o(69, 236), o(63, 234)], '#a44d36', '#654236')
    p.line([o(66, 228), o(130, 221)], '#e4a471', 1.5)
    p.circle(*CRANK, 8, '#984c37', '#f1b987', 1)
    for x in [REAR[0], FRONT[0]]:
        pts = [(x + 45 * math.cos(a), 233 + OY + 45 * math.sin(a)) for a in np.linspace(3.60, 5.87, 22)]
        p.line(pts, '#734637', 4)
        p.line([(px, py - .7) for px, py in pts], '#d37549', 2)
    p.line([o(34, 182), o(83, 182), o(96, 184)], '#684835', 3)
    p.line([o(36, 183), REAR, o(78, 184)], '#9c704c', 2)


@lru_cache(maxsize=1)
def head_parts():
    """分离头部与邮差帽，使受惊时邮差帽可以独立往上弹起一小截，同时平时完美无缝贴合。"""
    im = Image.open(ASSETS / '邮差纸偶.png').convert('RGBA')
    box = im.getchannel('A').point(lambda n: 255 if n > 22 else 0).getbbox()
    im = im.crop(box)
    width = 126 * S
    full = im.resize((width, round(width * im.height / im.width)), LANCZOS)
    arr = np.asarray(full)
    # 通过色相识别蓝绿色帽身与深灰帽檐（仅在上半部分），用于受惊弹帽效果
    r, g, b, a = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16), arr[:, :, 3]
    hh, ww = a.shape
    yy, xx = np.mgrid[0:hh, 0:ww]
    teal = (g > r + 14) & (b > r + 10) & (a > 30) & (yy < hh * 0.56)
    visor = (r < 95) & (g < 85) & (b < 80) & (xx > ww * 0.54) & (yy < hh * 0.52) & (yy > hh * 0.25) & (a > 30)
    brass = (r > 120) & (g > 90) & (b < 70) & (xx > ww * 0.44) & (xx < ww * 0.58) & (yy > hh * 0.24) & (yy < hh * 0.44) & (a > 30)
    hat_mask = Image.fromarray(np.where(teal | visor | brass, 255, 0).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.2))
    hm = np.asarray(hat_mask)
    # 排除耳朵位置（耳朵在帽带左下），保证帽子起跳不带走耳朵
    ear_excl = ((xx > ww * 0.34) & (xx < ww * 0.52) & (yy > hh * 0.34) & (yy < hh * 0.62) & (r > g + 18))
    hm = np.where(ear_excl, 0, hm)
    hat_arr = arr.copy()
    hat_arr[:, :, 3] = np.minimum(arr[:, :, 3], hm)
    face_arr = arr.copy()
    face_arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.int16) - hm.astype(np.int16), 0, 255).astype(np.uint8)
    return full, Image.fromarray(face_arr), Image.fromarray(hat_arr)


def envelope(p, x, y, size=10, seal='#b34f3b', angle_shift=0.0):
    dy = angle_shift
    p.polygon([(x, y + dy), (x + size, y - 1 - dy), (x + size, y + size * .61 - dy), (x, y + size * .63 + dy)], '#f3dca7', '#835d42')
    p.line([(x, y + dy), (x + size * .5, y + size * .31), (x + size, y - 1 - dy)], '#a67c4b', .9)
    p.circle(x + size * .5, y + size * .31, max(1.2, size * .11), seal)


@lru_cache(maxsize=1)
def grain():
    raw = Image.open(ASSETS / '暮色远山.png').crop((100, 40, 750, 480)).convert('L').resize((W * S, H * S), LANCZOS)
    return np.asarray(raw, dtype='int16') - np.asarray(raw.filter(ImageFilter.GaussianBlur(8)), dtype='int16')


def arm_ik(shoulder, hand, upper=34.0, fore=37.0, bend_down=True):
    """2D 逆向运动学解算近侧手臂肩-肘-手，保证接信与亲手放信入邮包时手臂长度严格不变、自然弯曲。"""
    dx, dy = hand[0] - shoulder[0], hand[1] - shoulder[1]
    dist = max(1e-4, math.hypot(dx, dy))
    max_d = upper + fore - 0.5
    min_d = abs(upper - fore) + 1.0
    if dist > max_d:
        scale = max_d / dist
        hand = (shoulder[0] + dx * scale, shoulder[1] + dy * scale)
        dx, dy = hand[0] - shoulder[0], hand[1] - shoulder[1]
        dist = max_d
    elif dist < min_d:
        scale = min_d / dist
        hand = (shoulder[0] + dx * scale, shoulder[1] + dy * scale)
        dx, dy = hand[0] - shoulder[0], hand[1] - shoulder[1]
        dist = min_d
    along = (upper * upper - fore * fore + dist * dist) / (2 * dist)
    high = math.sqrt(max(0.0, upper * upper - along * along))
    # 法向量选择让手肘自然朝下弯曲
    nx, ny = -dy / dist, dx / dist
    c1 = (shoulder[0] + along * dx / dist + high * nx, shoulder[1] + along * dy / dist + high * ny)
    c2 = (shoulder[0] + along * dx / dist - high * nx, shoulder[1] + along * dy / dist - high * ny)
    elbow = c1 if (c1[1] >= c2[1]) == bend_down else c2
    return elbow, hand


def near_hand_local(ph, reach=0.0, stow=0.0, startle=0.0, pat_squish=0.0, wave=0.0):
    """计算刺猬近侧手掌在纸偶局部坐标系 (W×H) 下的精确位置，供绘制手臂与锁死手中信封共用。"""
    lean_x = -9.5 * startle
    lean_y = 2.8 * pat_squish - 3.0 * startle
    bob = 1.65 * math.sin(ph * 2) * (1 - 0.6 * startle) + lean_y
    bx = OX + lean_x
    by = OY + bob
    shoulder = (139 + bx, 139 + by)

    # 基础扶车把位置 -> 伸手接信位置
    wave_lift = min(1.0, wave * 3.0) if wave > 0.01 else 0.0
    wave_dx = 12 * math.sin(wave * math.pi * 4) * wave_lift
    base_hand = (
        203 + OX - 8 * reach - 22 * startle - 14 * wave_lift + wave_dx,
        144 + OY - 56 * reach - 18 * startle - 42 * wave_lift,
    )
    if stow > 0.001:
        # stow: 0 -> 1 表示手拿着信从接信位顺着胸腰下方优雅弧线亲手送入身后邮包袋口 (89, 151)
        bag_mouth = (91 + bx, 151 + by)
        u = stow
        # 中段稍微向下绕开脸和脖子，走真实自然的胸腰弧线
        hx = base_hand[0] + (bag_mouth[0] - base_hand[0]) * u
        hy = base_hand[1] + (bag_mouth[1] - base_hand[1]) * u + 22.0 * math.sin(math.pi * u)
        target = (hx, hy)
    else:
        target = base_hand
    elbow, hand = arm_ik(shoulder, target, upper=34.0, fore=37.0, bend_down=True)
    return shoulder, elbow, hand


def puppet(ph, spin, look=0.0, reach=0.0, stow=0.0, startle=0.0, hat_hop=0.0, pat_squish=0.0, blush=0.0, bag_letters=0, wave=0.0):
    """
    渲染刺猬邮差与复古自行车：
    - reach: 0..1 向前伸手接信
    - stow: 0..1 拿着信亲手向后放进斜挎邮包里（与 near_hand_local 严格同步）
    - startle: 0..1 见到大灰狼时惊吓后仰
    - hat_hop: 0..1 邮差帽惊跳腾空高度
    - pat_squish: 0..1 被大灰狼摸头时温柔微压回弹
    - blush: 0..1 安心暖腮红增强
    - bag_letters: 0..3 斜挎邮包露出的已收信件数量
    - wave: 0..1 抬手开心挥手
    """
    p = Paper()
    for axle in [REAR, FRONT]:
        wheel(p, axle, spin)

    # 后仰与骑行起伏
    lean_x = -9.5 * startle
    lean_y = 2.8 * pat_squish - 3.0 * startle
    bob = 1.65 * math.sin(ph * 2) * (1 - 0.6 * startle) + lean_y
    hip = (112 + OX + lean_x * 0.35, 175 + OY + bob * .42)
    leg(p, (hip[0] + 1, hip[1]), ph + math.pi, False)
    bike(p, shake=math.sin(startle * math.pi * 6) * startle)

    # 上身偏移（受惊时身体后缩，被摸头时柔和微沉）
    bx = OX + lean_x
    by = OY + bob

    # 红围巾尾（受惊时微微竖起）
    scarf_lift = -6.0 * startle
    p.polygon([(123 + bx, 132 + by), (100 + bx, 131 + by),
               (81 + bx, 129 + by + 2 * math.sin(ph) + scarf_lift),
               (85 + bx, 135 + by + scarf_lift * .6), (77 + bx, 139 + by + scarf_lift * .4),
               (106 + bx, 143 + by), (126 + bx, 139 + by)], '#a84233', '#763b2f')

    # 外套与翻领
    p.polygon([(119 + bx, 127 + by), (140 + bx, 128 + by), (150 + bx, 141 + by), (142 + bx, 157 + by),
               (133 + bx, 175 + by), (123 + bx, 184 + by), (94 + bx, 181 + by), (90 + bx, 176 + by),
               (99 + bx, 156 + by), (105 + bx, 142 + by)], '#bd893f', '#765437')
    p.polygon([(125 + bx, 135 + by), (138 + bx, 133 + by), (140 + bx, 144 + by),
               (135 + bx, 155 + by), (128 + bx, 146 + by)], '#e1b46b', '#9a713e')
    p.line([(135 + bx, 151 + by), (129 + bx, 174 + by)], '#856b3c', 1.2)
    for x, y in [(132, 155), (130, 164)]:
        p.circle(x + bx, y + by, 1.7, '#5b4938')
    p.stitched([(98 + bx, 175 + by), (112 + bx, 178 + by), (128 + bx, 177 + by)], '#efd390', 1)
    leg(p, hip, ph, True)

    # 邮差斜挎包 + 随收信递增的信封（绿/黄/红三色火漆）
    p.line([(131 + bx, 132 + by), (104 + bx, 156 + by), (91 + bx, 164 + by)], '#6b4635', 6.3)
    p.line([(131 + bx, 131 + by), (104 + bx, 155 + by), (91 + bx, 163 + by)], '#cd9260', 2.3)
    seals = ['#4f8562', '#d49a3a', '#b34f3b']
    for k in range(min(3, int(bag_letters))):
        envelope(p, 76 + bx + k * 5.2, 149 + by - k * 2.2, 15, seal=seals[k], angle_shift=(k - 1) * 1.1)
    p.polygon([(76 + bx, 153 + by), (100 + bx, 151 + by), (105 + bx, 157 + by),
               (102 + bx, 178 + by), (78 + bx, 182 + by), (73 + bx, 177 + by)], '#985436', '#5f3d2c')
    p.polygon([(74 + bx, 153 + by), (102 + bx, 151 + by), (103 + bx, 161 + by),
               (93 + bx, 167 + by), (77 + bx, 166 + by)], '#bd774a', '#795134')
    p.stitched([(78 + bx, 168 + by), (80 + bx, 177 + by), (99 + bx, 174 + by)], '#e8b57d', 1)
    p.polygon([(87 + bx, 162 + by), (93 + bx, 162 + by), (93 + bx, 169 + by), (87 + bx, 169 + by)], '#d0a456', '#6b4c30')

    # 双臂（远手扶把，近手由 2D IK 精确驱动：接信 + 亲手拿信放进邮包！）
    p.limb((140 + bx, 138 + by), (166 + OX + lean_x * .35, 151 + OY + lean_y * .4), 6, 5, '#a7753a', '#6e5434')
    p.limb((166 + OX + lean_x * .35, 151 + OY + lean_y * .4), (204 + OX, 145 + OY), 4.8, 3.5, '#a87f50', '#765537')

    shoulder, elbow, hand = near_hand_local(ph, reach=reach, stow=stow, startle=startle, pat_squish=pat_squish, wave=wave)
    p.limb(shoulder, elbow, 7.7, 6.4, '#cc994f', '#86623e')
    p.limb(elbow, hand, 5.5, 3.7, '#dec28d', '#866846')
    p.circle(*hand, 4.6, '#e1bc83', '#9b7652', 1)

    # 给纸偶车身/服装叠统一纸纤维
    pix = np.array(p.im)
    noise = grain()
    pix[:, :, :3] = np.clip(pix[:, :, :3].astype('int16') + noise[:, :, None] * 1.45, 0, 255)
    im = Image.fromarray(pix)

    # 头部 + 可分离弹跳邮差帽
    full_h, face_h, hat_h = head_parts()
    head_rot = 2 + 17 * look - 1.3 * math.sin(2 * ph) + 12 * startle - 8 * pat_squish
    neck_c = pt((128 + bx, 136 + by))
    hx = round((62 + bx) * S)
    hy = round((137 + by) * S - full_h.height)

    if hat_hop > 0.01:
        # 补画被帽子平时遮住的小块圆润头顶刺毛，避免帽子弹起时额头出现平切口
        temp_face = Image.new('RGBA', im.size)
        fd = ImageDraw.Draw(temp_face)
        fd.ellipse([pt((104 + bx, 80 + by)), pt((156 + bx, 108 + by))], fill='#9a5c32')
        fd.ellipse([pt((122 + bx, 86 + by)), pt((162 + bx, 114 + by))], fill='#e5c38b')
        temp_face.alpha_composite(face_h, (hx, hy))
        temp_face = temp_face.rotate(head_rot, resample=Image.Resampling.BICUBIC, center=neck_c)
        im.alpha_composite(temp_face)

        temp_hat = Image.new('RGBA', im.size)
        hop_px = round(hat_hop * 18 * S)
        temp_hat.alpha_composite(hat_h, (hx - round(hat_hop * 3 * S), max(0, hy - hop_px)))
        temp_hat = temp_hat.rotate(head_rot + 12 * hat_hop, resample=Image.Resampling.BICUBIC, center=neck_c)
        im.alpha_composite(temp_hat)
    else:
        temp_head = Image.new('RGBA', im.size)
        temp_head.alpha_composite(full_h, (hx, hy))
        # 被摸头时柔和压扁一点点（仅 4% 高度，极有手感）
        if pat_squish > 0.01:
            sq_h = max(10, round(full_h.height * (1 - 0.055 * pat_squish)))
            sq = full_h.resize((full_h.width, sq_h), LANCZOS)
            temp_head = Image.new('RGBA', im.size)
            temp_head.alpha_composite(sq, (hx, hy + (full_h.height - sq_h)))
        temp_head = temp_head.rotate(head_rot, resample=Image.Resampling.BICUBIC, center=neck_c)
        im.alpha_composite(temp_head)

    # 安心摸头时的暖粉腮红微光 + 受惊瞬间头顶小剪纸惊叹线
    overlay = Image.new('RGBA', im.size)
    od = ImageDraw.Draw(overlay)
    if blush > 0.02:
        cx, cy = pt((146 + bx, 108 + by + 2 * pat_squish))
        rr = round(10 * S)
        od.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(235, 118, 96, round(95 * blush)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(3 * S))
        im.alpha_composite(overlay)
    if startle > 0.18:
        ex = Image.new('RGBA', im.size)
        ed = ImageDraw.Draw(ex)
        alpha = round(235 * min(1.0, (startle - 0.18) / 0.35))
        col = (247, 224, 166, alpha)
        for ang, d0, d1 in [(-115, 22, 36), (-90, 26, 42), (-65, 22, 36)]:
            rad = math.radians(ang)
            cx0, cy0 = 152 + bx, 58 + by - 12 * hat_hop
            p0 = pt((cx0 + d0 * math.cos(rad), cy0 + d0 * math.sin(rad)))
            p1 = pt((cx0 + d1 * math.cos(rad), cy0 + d1 * math.sin(rad)))
            ed.line([p0, p1], fill=col, width=round(2.8 * S))
        im.alpha_composite(ex)

    return im


# =====================================================================
# 统一角色一致性骑行引擎（与 pose_0..5 同源画风：像素级零跳变 + IK 踩踏 + 车轮旋转）
# =====================================================================
_U_REAR = (308.0, 1003.0)
_U_FRONT = (976.0, 1003.0)
_U_CRANK = (585.0, 995.0)
_U_RIM_IN = 144.0


@lru_cache(maxsize=1)
def _unified_rig_parts():
    """从同源 6 格动作表提取骑行所需的分层零件（睁眼头 + 扶把躯干/车架 + 空/满邮包 + 外套下摆遮罩），
    彻底消除骑行段与停车表演段之间的角色体型、服装、红围巾与画风差异。"""
    v2_dir = ASSETS / 'v2'
    p0 = Image.open(v2_dir / 'pose_0_reach.png').convert('RGBA')
    p2 = Image.open(v2_dir / 'pose_2_thanks.png').convert('RGBA')
    uw, uh = p2.size  # 1280 x 1240

    arr_base = np.asarray(p2, dtype=np.float32).copy()
    arr_p0 = np.asarray(p0, dtype=np.float32)
    yy, xx = np.mgrid[0:uh, 0:uw]

    # 用 pose_0_reach 的睁眼笑脸头部无缝替换 pose_2_thanks 的闭眼头部（避开右侧抬手区域，杜绝零星残点）
    head_w = np.clip((522.0 - yy) / 14.0, 0.0, 1.0)
    head_w = np.where((xx > 815) & (yy > 460), 0.0, head_w)
    arr_base = arr_p0 * head_w[:, :, None] + arr_base * (1.0 - head_w[:, :, None])

    # 空邮包补丁（来自 pose_0_reach，尚未收信时邮包不露信封）
    satchel_empty = p0.crop((335, 635, 520, 820))

    r, g, b, a = arr_base[:, :, 0], arr_base[:, :, 1], arr_base[:, :, 2], arr_base[:, :, 3]

    # 识别并擦除静态青绿裤腿与两只静靴，保留金色外套下摆
    is_teal = (yy >= 762) & (yy <= 1020) & (xx >= 460) & (xx <= 725) & (a > 20) & (g > r + 10) & (b > r + 6)
    teal_mask = np.asarray(Image.fromarray((is_teal * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
    is_coat = (r > g + 18) & (yy < 795)
    teal_mask = teal_mask & (~is_coat)

    is_near_boot = (yy >= 1002) & (yy <= 1065) & (xx >= 612) & (xx <= 730) & (a > 20)
    is_far_boot = (yy >= 925) & (yy <= 965) & (xx >= 455) & (xx <= 530) & (a > 20) & (r < 145) & (g < 105)

    # 擦除轮圈内部的静态辐条与反光片，完整保留车架、前叉、后下叉与链罩
    d_rear = np.hypot(xx - _U_REAR[0], yy - _U_REAR[1])
    d_front = np.hypot(xx - _U_FRONT[0], yy - _U_FRONT[1])
    in_wheel = (d_rear < _U_RIM_IN) | (d_front < _U_RIM_IN)

    def _dseg(px, py, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    frame_keep = (
        ((yy >= 948) & (yy <= 1034) & (xx >= 290) & (xx <= 615))
        | (_dseg(xx, yy, 492, 835, 308, 1003) < 28)
        | (_dseg(xx, yy, 838, 760, 976, 1003) < 28)
    )
    remove_spokes = in_wheel & (~frame_keep) & (a > 10)

    bike_arr = arr_base.copy()
    bike_arr[remove_spokes | teal_mask | is_near_boot | is_far_boot, 3] = 0.0
    bike_im = Image.fromarray(np.clip(bike_arr, 0, 255).astype(np.uint8))

    # 无缝补回被原静裤遮挡的一小段红色双下管与立管
    bridge = Image.new('RGBA', (uw, uh))
    bd = ImageDraw.Draw(bridge)

    def _tube(pts, w=22):
        bd.line([(x + 3, y + 4) for x, y in pts], fill=(95, 42, 28, 255), width=w + 4, joint='curve')
        bd.line(pts, fill=(176, 73, 47, 255), width=w, joint='curve')
        bd.line([(x - 2, y - 3) for x, y in pts], fill=(224, 134, 92, 255), width=max(3, w // 4), joint='curve')

    _tube([(498, 825), (528, 900), (558, 965)], w=22)
    _tube([(748, 855), (676, 932), (618, 960), (580, 965)], w=20)
    _tube([(768, 882), (696, 965), (642, 994), (585, 998)], w=20)

    b_arr = np.asarray(bridge)
    bike_a = np.asarray(bike_im.getchannel('A'))
    fill_zone = teal_mask & (b_arr[:, :, 3] > 20) & (bike_a < 180)
    final_bike = np.asarray(bike_im).copy()
    final_bike[fill_zone] = b_arr[fill_zone]
    bike_clean = Image.fromarray(final_bike)

    # 仅保留外套下摆区域 (x >= 490, 720 <= y <= 792)，确保近侧腿根藏入衣摆且绝不遮挡邮包里的信封
    coat_arr = final_bike.copy()
    coat_arr[(yy > 792) | (yy < 715) | (xx < 485), 3] = 0
    coat_over = Image.fromarray(coat_arr)

    return bike_clean, coat_over, satchel_empty


def _solve_u_leg(hip, pedal):
    ankle = (pedal[0] - 20.0, pedal[1] - 20.0)
    dx, dy = ankle[0] - hip[0], ankle[1] - hip[1]
    dist = max(1e-4, math.hypot(dx, dy))
    thigh, shin = 136.0, 146.0
    dist = min(dist, thigh + shin - 2.0)
    along = (thigh * thigh - shin * shin + dist * dist) / (2.0 * dist)
    high = math.sqrt(max(0.0, thigh * thigh - along * along))
    knee = (hip[0] + (along * dx + high * dy) / dist, hip[1] + (along * dy - high * dx) / dist)
    return knee, ankle


def _draw_u_leg(layer, hip, ph, near=True):
    pedal = (_U_CRANK[0] + 46.0 * math.cos(ph), _U_CRANK[1] + 46.0 * math.sin(ph))
    knee, ankle = _solve_u_leg(hip, pedal)
    d = ImageDraw.Draw(layer)

    def _limb(a, b, w1, w2, col, sh):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(1e-4, math.hypot(dx, dy))
        nx, ny = -dy / length, dx / length
        pts = [(a[0] + nx * w1, a[1] + ny * w1), (b[0] + nx * w2, b[1] + ny * w2),
               (b[0] - nx * w2, b[1] - ny * w2), (a[0] - nx * w1, a[1] - ny * w1)]
        d.polygon([(x + 4, y + 5) for x, y in pts], fill=sh)
        d.polygon(pts, fill=col)
        d.ellipse((a[0] - w1, a[1] - w1, a[0] + w1, a[1] + w1), fill=col)
        d.ellipse((b[0] - w2, b[1] - w2, b[0] + w2, b[1] + w2), fill=col)

    col = (47, 87, 86, 255) if near else (34, 66, 68, 255)
    sh = (24, 48, 50, 255)
    # 曲柄与脚踏
    d.line([_U_CRANK, pedal], fill=(112, 74, 54, 255) if near else (88, 60, 46, 255), width=11)
    px, py = pedal
    d.rounded_rectangle((px - 28, py - 5, px + 28, py + 8), radius=4, fill=(84, 54, 38, 255))
    # 复古棕靴（与 pose_0..5 棕靴同色）
    boot_col = (150, 75, 52, 255) if near else (106, 56, 38, 255)
    boot_pts = [(px - 42, py - 28), (px - 8, py - 32), (px + 14, py - 16), (px + 38, py - 11),
                (px + 44, py + 2), (px + 30, py + 8), (px - 42, py + 8)]
    d.polygon([(x + 3, y + 4) for x, y in boot_pts], fill=(64, 34, 24, 255))
    d.polygon(boot_pts, fill=boot_col)
    d.line([(px - 40, py + 5), (px + 36, py + 5)], fill=(224, 180, 116, 255) if near else (168, 134, 88, 255), width=6)
    # 裤腿（饱满圆润剪纸轮廓）
    _limb(hip, knee, 43, 34, col, sh)
    _limb(knee, ankle, 33, 24, col, sh)


def _apply_grain_rgba(im: Image.Image) -> Image.Image:
    """给 IK 裤腿与车轮辐条叠加与同源桑皮纸一致的纤维颗粒。"""
    pix = np.array(im)
    noise = grain()
    mask = pix[:, :, 3] > 20
    pix[:, :, :3] = np.where(
        mask[:, :, None],
        np.clip(pix[:, :, :3].astype('int16') + noise[:, :, None] * 1.45, 0, 255),
        pix[:, :, :3],
    )
    return Image.fromarray(pix)


def puppet_unified(ph, spin, look=0.0, bag_letters=0):
    """同源画风骑行刺猬：100% 复用 pose_0..5 的头部、红围巾、金色外套、邮包与复古红车架，
    结合旋转车轮辐条与 2D IK 踩踏双腿，做到骑行/停车无缝零跳变。"""
    bike_clean, coat_over, satchel_empty = _unified_rig_parts()
    uw, uh = bike_clean.size
    fr = Image.new('RGBA', (uw, uh))

    # 1) 旋转前后轮辐条 + 黄色反光片 + 轮毂
    wh = Image.new('RGBA', (uw, uh))
    wd = ImageDraw.Draw(wh)
    for cx, cy in (_U_REAR, _U_FRONT):
        for k in range(12):
            ang = spin + TAU * k / 12.0
            x0, y0 = cx + 10 * math.cos(ang + 0.35), cy + 10 * math.sin(ang + 0.35)
            x1, y1 = cx + (_U_RIM_IN + 4) * math.cos(ang), cy + (_U_RIM_IN + 4) * math.sin(ang)
            wd.line([(x0 + 2, y0 + 2), (x1 + 2, y1 + 2)], fill=(90, 72, 58, 135), width=7)
            wd.line([(x0, y0), (x1, y1)], fill=(198, 178, 146, 255), width=6)
        ra = spin + 0.72
        rx, ry = cx + 134 * math.cos(ra), cy + 134 * math.sin(ra)
        wd.ellipse((rx - 11, ry - 11, rx + 11, ry + 11), fill=(235, 195, 86, 255), outline=(145, 108, 45, 255), width=2)
        wd.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), fill=(118, 82, 62, 255))
        wd.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(224, 184, 122, 255))
    fr.alpha_composite(_apply_grain_rgba(wh))

    # 2) 远侧 IK 踩踏腿（在车架后方）
    bob = round(2.5 * math.sin(2.0 * ph))
    hip = (558.0, 788.0 + bob * 0.5)
    far_leg = Image.new('RGBA', (uw, uh))
    _draw_u_leg(far_leg, (hip[0] + 6, hip[1]), ph + math.pi, near=False)
    fr.alpha_composite(_apply_grain_rgba(far_leg))

    # 3) 同源车架与上半身（随蹬踏极轻柔上下起伏 2px；未收信时使用空邮包）
    body_frame = bike_clean.copy()
    if int(bag_letters) <= 0:
        body_frame.paste(satchel_empty, (335, 635), satchel_empty)
    elif int(bag_letters) >= 2:
        # 2-3 封信时在邮包袋口多露出一两角彩封火漆信，呼应收信进度
        bd = ImageDraw.Draw(body_frame)
        extra_seals = [(79, 133, 98, 255), (212, 154, 58, 255), (179, 79, 59, 255)]
        for k in range(1, min(3, int(bag_letters))):
            ex, ey = 422 + k * 24, 654 - k * 8
            poly = [(ex, ey), (ex + 54, ey - 10), (ex + 62, ey + 28), (ex + 8, ey + 38)]
            bd.polygon(poly, fill=(244, 224, 174, 255), outline=(140, 98, 66, 255))
            bd.ellipse((ex + 25, ey + 9, ex + 36, ey + 20), fill=extra_seals[k])

    fr.alpha_composite(body_frame)

    # 4) 近侧 IK 踩踏腿（在车架前方、金色外套下摆之后）
    near_leg = Image.new('RGBA', (uw, uh))
    _draw_u_leg(near_leg, hip, ph, near=True)
    fr.alpha_composite(_apply_grain_rgba(near_leg))

    # 5) 叠回金色外套下摆，让腿根严丝合缝藏入衣摆
    fr.alpha_composite(coat_over)

    # 6) 结尾月夜骑行抬头望月时，让头部微仰一点点增加灵气
    if look > 0.02:
        head_only = fr.crop((240, 150, 860, 525))
        head_rot = head_only.rotate(look * 10.0, resample=Image.Resampling.BICUBIC, center=(360, 355))
        arr_fr = np.asarray(fr).copy()
        arr_fr[150:512, 240:860, 3] = 0
        fr = Image.fromarray(arr_fr)
        fr.alpha_composite(head_rot, (240, 150))

    return fr
