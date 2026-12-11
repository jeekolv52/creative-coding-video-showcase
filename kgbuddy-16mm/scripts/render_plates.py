"""kgbuddy · 16mm 复古胶片版全片 10 镜底片渲染器 (1920x1080, 25fps, 463 帧 = 18.52s)
所有实拍镜头、NASA 轨道影像、原创科学测绘图形共用 film16mm.py 统一弧线与光学胶片管线。
"""
import math, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
SRC = os.path.join(ROOT, "素材")
OLD_PX = os.path.join(os.path.dirname(ROOT), "原始素材", "Pexels")
NASA_TERRA = os.path.join(REPO, "原始素材", "Terra")
PLATES = os.path.join(ROOT, "试片")
os.makedirs(PLATES, exist_ok=True)

sys.path.insert(0, HERE)
import film16mm as F

W, H, FPS = F.W, F.H, F.FPS
S = 2
MONO_FONT = "/System/Library/Fonts/Supplemental/PTMono.ttc"
if not os.path.exists(MONO_FONT):
    MONO_FONT = "/System/Library/Fonts/Courier.ttc"
SERIF_FONT = os.path.join(REPO, "GPT-6.2", "工程", "assets", "LibreBaskerville.ttf")

# ----------------------------------------------------------------------
# 公共编码与帧提取工具
# ----------------------------------------------------------------------
def write_plate(name, gen, nf):
    mp4 = os.path.join(PLATES, f"{name}.mp4")
    enc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
        "-crf", "18", "-maxrate", "16M", "-bufsize", "24M", "-g", "10",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", mp4,
    ], stdin=subprocess.PIPE)
    for i, fr in gen:
        u8 = (np.clip(fr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        enc.stdin.write(u8.tobytes())
        if i == nf // 2:
            Image.fromarray(u8).resize((640, 360), Image.LANCZOS).save(os.path.join(PLATES, f"{name}_mid.jpg"), quality=90)
    enc.stdin.close()
    enc.wait()
    print(f"BUILT {name}.mp4 ({nf}f / {nf/FPS:.2f}s)", flush=True)

def stream_video_frames(path, ss, vf, nf):
    """用 ffmpeg 提取恰好 nf 帧 1920x1080 float32 [0..1]。"""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{ss:.3f}", "-i", path, "-vf", vf,
           "-frames:v", str(nf), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    last = None
    for i in range(nf):
        buf = p.stdout.read(W * H * 3)
        if len(buf) == W * H * 3:
            last = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3).astype(np.float32) / 255.0
        yield i, last
    p.stdout.close()
    p.wait()

# ----------------------------------------------------------------------
# 复古 16mm 柯达调色矩阵集
# ----------------------------------------------------------------------
def kodak_warm_sky_cool_ridge(x, sky_boost=1.08, ridge_blue=(0.016, 0.038, 0.072)):
    """1970s 柯达暖沙杏桃天 + 沉静炭蓝坡（样片 B 已验证同款核心色调）。"""
    lum = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    r2 = r * 1.04 + g * 0.06 - b * 0.06
    g2 = r * 0.08 + g * 0.98 + b * 0.02
    b2 = -r * 0.06 + g * 0.14 + b * 0.78
    y = np.clip(np.stack([r2, g2, b2], axis=2), 0.0, 1.0)
    l2 = y.mean(axis=2, keepdims=True)
    y = l2 + (y - l2) * 0.66
    sh = np.clip((0.35 - lum) / 0.35, 0.0, 1.0)[..., None]
    hi = np.clip((lum - 0.32) / 0.68, 0.0, 1.0)[..., None]
    y = y + sh * np.array(ridge_blue, dtype=np.float32)
    y = y * (1.0 - hi * 0.10) + hi * np.array([0.115, 0.082, 0.030], dtype=np.float32)
    return np.clip(y * sky_boost, 0.0, 1.0)

def kodak_blue_sky_warm_sand(x):
    """冷暖反转：复古青钴蓝天空 + 暖琥珀赭石沙丘（用于 S02 双人沙丘）。"""
    lum = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    # 沙丘中暗部提暖赭石，天空偏柔和复古钴蓝
    sky_mask = np.clip((F.arc_y(F.XX) - F.YY + 50.0) / 140.0, 0.0, 1.0)[..., None]
    ground_mask = 1.0 - sky_mask
    # 柔和去数码灰白
    l2 = x.mean(axis=2, keepdims=True)
    y = l2 + (x - l2) * 0.85
    sky_grade = np.clip(y * np.array([0.78, 0.94, 1.18], dtype=np.float32) + np.array([-0.02, 0.03, 0.09], dtype=np.float32), 0.0, 1.0)
    sand_grade = np.clip(y * np.array([1.14, 0.92, 0.68], dtype=np.float32) + np.array([0.04, 0.01, -0.02], dtype=np.float32), 0.0, 1.0)
    out = sky_grade * sky_mask + sand_grade * ground_mask
    return np.clip(out * 1.04, 0.0, 1.0)

# ----------------------------------------------------------------------
# S01: 0.00-2.80s (70f) | 极简暮蓝山脊独行（锚点 8% -> 18%）
# 素材: hill-hiker-9721937.mp4 (4096x1742, 25fps, 23.52s)
# ----------------------------------------------------------------------
def render_s01():
    nf = 70
    src = os.path.join(SRC, "hill-hiker-9721937.mp4")
    # 原片 4096x1742，用克制的 1.8x 沉静步速（绝不鬼畜快进），精准裁切 3096x1742 靠左偏上
    vf = "setpts=PTS/1.8,crop=3096:1742:0:0,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 0.6, vf, nf):
            u = i / max(nf - 1, 1)
            # 调成 Fable 5.2 首镜式的「暖沙桃色晨空 + 深钴蓝山坡」复古胶片色盘！
            sky_m = np.clip((F.arc_y(F.XX) - F.YY + 35.0) / 110.0, 0.0, 1.0)[..., None]
            # 利用原片青蓝天空极干净的特点，将其映射为柔和暖沙微青晨光天，山坡压为沉静深钴蓝剪影
            lum = raw[..., 0] * 0.299 + raw[..., 1] * 0.587 + raw[..., 2] * 0.114
            # 天空与山脊边界由原片蓝色通道与绿色差异自然分离，零生硬抠图边缘
            is_sky = np.clip((raw[..., 2] - raw[..., 1] * 0.86 + 0.04) / 0.18, 0.0, 1.0)
            is_sky = is_sky * np.clip((720.0 - F.YY) / 140.0, 0.0, 1.0)
            # 平滑一下过渡防止杂边
            sky_im = Image.fromarray((is_sky * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
            sm = (np.asarray(sky_im, dtype=np.float32) / 255.0)[..., None]

            # 暖沙晨空（微渐层，顶部偏柔灰沙，地平线略暖桃金）
            v_grad = np.clip(F.YY / 620.0, 0.0, 1.0)[..., None]
            sky_base = (np.array([0.78, 0.72, 0.63], dtype=np.float32) * (1.0 - v_grad)
                        + np.array([0.89, 0.74, 0.58], dtype=np.float32) * v_grad)
            # 保留原片微云纹理
            cloud_var = (lum - lum.mean())[..., None] * 0.42
            sky_col = np.clip(sky_base + cloud_var, 0.0, 1.0)

            # 沉静复古钴蓝深山坡（保留山坡岩石微纹理，极小剪影保持清晰深剪影）
            hill_col = np.clip(
                np.stack([lum * 0.36, lum * 0.56, lum * 0.80], axis=2) * 0.85
                + np.array([0.04, 0.11, 0.19], dtype=np.float32),
                0.0, 1.0
            )
            # 剪影人物（极暗处保持深邃剪影）
            dark_sil = np.clip((0.18 - lum) / 0.12, 0.0, 1.0)[..., None]
            comp = hill_col * (1.0 - sm) + sky_col * sm
            comp = comp * (1.0 - dark_sil * 0.82) + np.array([0.03, 0.035, 0.05], dtype=np.float32) * (dark_sil * 0.82)
            # 开头 0.28s 柔和胶片渐显
            fade_in = F.ease_out(min(1.0, (i + 1) / 8.0))
            comp = comp * (0.15 + 0.85 * fade_in)
            out = F.process_16mm(
                comp, i, grain_amt=0.030, halation_amt=0.16, chroma_shift=0.70,
                softness=0.45, vignette_amt=0.22, lift=(0.020, 0.022, 0.026),
                weave_px=0.38, seed_offset=1,
            )
            yield i, out
    write_plate("s01-ridge-start", gen(), nf)

# ----------------------------------------------------------------------
# S02: 2.80-4.60s (45f) | 100% 真实 4K 大漠沙脊独行（蓝天远山 + 暖金沙丘，零杂物）
# 素材: v3-s02-desert-wide.mp4 (Pexels 8494162, 4096x2160, 23.70s)
# ----------------------------------------------------------------------
def render_s02():
    nf = 45
    src = os.path.join(SRC, "v3-s02-desert-wide.mp4")
    # 4096x2160 取 8.5s 起以 1.0x 电影原速（绝不快进鬼畜！），保留自然从容步态与舒缓航拍呼吸感
    vf = "crop=3648:2052:320:40,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 8.5, vf, nf):
            # 1970s 柯达冷暖反转：提清淡复古钴蓝晴空与远山 + 温润琥珀金大漠沙丘
            r, g, b = raw[..., 0], raw[..., 1], raw[..., 2]
            sky_m = np.clip((380.0 - F.YY) / 260.0, 0.0, 1.0)[..., None]
            l = raw.mean(axis=2, keepdims=True)
            y = l + (raw - l) * 0.84
            # 天空与远山微青蓝复古，沙丘提温暖柯达赭金
            sky_g = np.clip(y * np.array([0.82, 0.94, 1.14], dtype=np.float32) + np.array([-0.01, 0.02, 0.06], dtype=np.float32), 0.0, 1.0)
            sand_g = np.clip(y * np.array([1.06, 0.94, 0.78], dtype=np.float32) + np.array([0.02, 0.00, -0.02], dtype=np.float32), 0.0, 1.0)
            comp = sky_g * sky_m + sand_g * (1.0 - sky_m)
            comp = np.clip((comp - 0.02) * 1.06, 0.0, 1.0)
            out = F.process_16mm(
                comp, i, grain_amt=0.031, halation_amt=0.16, chroma_shift=0.72,
                softness=0.44, vignette_amt=0.22, lift=(0.020, 0.020, 0.022),
                weave_px=0.38, seed_offset=20,
            )
            yield i, out
    write_plate("s02-desert-ridge", gen(), nf)

# ----------------------------------------------------------------------
# S03: 4.60-6.00s (35f) | 极简海平面金色日出（100% 一眼看懂的真实地平线破晓）
# 素材: v3-s03-ocean-sunrise.mp4 (Pexels 31673762, 1920x1080, 24.06s)
# ----------------------------------------------------------------------
def render_s03():
    nf = 35
    src = os.path.join(SRC, "v3-s03-ocean-sunrise.mp4")
    # 轻微加速 4x 让海面波光与朝阳微光鲜活流动，海平线天然落在画面 ~58% 与全片地平线神同步
    vf = "setpts=PTS/4.0,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 3.0, vf, nf):
            # 16mm 柯达温润日出调色：柔和青蓝天顶 -> 暖杏琥珀海天交界，压制过度现代高饱和橙
            l = raw.mean(axis=2, keepdims=True)
            y = l + (raw - l) * 0.74
            r, g, b = y[..., 0], y[..., 1], y[..., 2]
            r2 = r * 1.02 + g * 0.04
            g2 = g * 0.96 + r * 0.03
            b2 = b * 0.92 + g * 0.06
            comp = np.clip(np.stack([r2, g2, b2], axis=2) * 1.02, 0.0, 1.0)
            out = F.process_16mm(
                comp, i, grain_amt=0.029, halation_amt=0.22, chroma_shift=0.75,
                softness=0.42, vignette_amt=0.22, lift=(0.018, 0.018, 0.020),
                weave_px=0.36, seed_offset=30,
            )
            yield i, out
    write_plate("s03-ocean-sunrise", gen(), nf)

# ----------------------------------------------------------------------
# S04: 6.00-7.20s (30f) | 英国皇家学会牛顿《原理 Principia》手稿真迹微距（焦点 32% -> 46%）
# 素材: Public Domain Royal Society Newton Principia manuscript 6 (3456x5184)
# ----------------------------------------------------------------------
def render_s04():
    nf = 30
    im = Image.open(os.path.join(SRC, "newton-principia-ms6.jpg")).convert("RGB")
    # 精准截取纯手稿满幅区域（避开底部展台与木桌，保留拉丁手迹、亲笔竖式演算与右侧古籍厚页边）
    # 原图 3456x5184 -> 取 y=900..3200, x=40..3340 (3300x2300)，微旋 -2.2° 增加实拍微距镜头呼吸感
    sub = im.crop((40, 880, 3340, 3180)).rotate(-2.2, resample=Image.BICUBIC, expand=False)
    # 裁去旋转黑边，留足 2560x1440 用于丝滑微推右移运镜
    sw, sh = sub.size
    sub = sub.crop((140, 140, sw - 140, sh - 140)).resize((2560, 1440), Image.LANCZOS)
    sharp_big = np.asarray(sub, dtype=np.float32) / 255.0
    soft_big = np.asarray(sub.filter(ImageFilter.GaussianBlur(7.5)), dtype=np.float32) / 255.0

    def gen():
        for i in range(nf):
            u = i / max(nf - 1, 1)
            # 电影感慢推 + 微微向右扫视手稿演算行（从左中拉丁文推向右侧亲笔竖式算稿）
            zoom = 1.0 + 0.055 * F.ease_in_out(u)
            cw = int(round(2200 / zoom))
            ch = int(round(cw * H / W))
            cx = int(round(1210 + 135 * F.ease_in_out(u)))
            cy = int(round(725 - 12 * u))
            x0 = max(0, min(2560 - cw, cx - cw // 2))
            y0 = max(0, min(1440 - ch, cy - ch // 2))

            s_im = Image.fromarray((sharp_big[y0:y0 + ch, x0:x0 + cw] * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
            b_im = Image.fromarray((soft_big[y0:y0 + ch, x0:x0 + cw] * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
            sh_a = np.asarray(s_im, dtype=np.float32) / 255.0
            so_a = np.asarray(b_im, dtype=np.float32) / 255.0

            # 真实微距浅景深：焦点精准落在 y≈560-640（与下一镜铅笔笔尖高度无缝对齐！）
            dof = np.clip((np.abs(F.YY - 595.0) - 105.0) / 340.0, 0.0, 1.0)[..., None]
            frame = sh_a * (1.0 - dof) + so_a * dof

            # 16mm 柯达暖古纸调色 + 温暖窗边斜光从左向右滑过牛顿演算行
            l = frame.mean(axis=2, keepdims=True)
            frame = l + (frame - l) * 0.72
            frame = np.clip((frame - 0.04) * 1.08, 0.0, 1.0)
            frame = frame * np.array([1.02, 0.94, 0.78], dtype=np.float32)

            beam_x = 580.0 + 460.0 * F.ease_in_out(u)
            beam = np.exp(-(((F.XX - beam_x) / 560.0) ** 2 + ((F.YY - 580.0) / 340.0) ** 2))
            frame = frame * (0.76 + 0.34 * beam[..., None]) + beam[..., None] * np.array([0.055, 0.038, 0.012], dtype=np.float32)

            out = F.process_16mm(
                np.clip(frame, 0.0, 1.0), i,
                grain_amt=0.032, halation_amt=0.16, chroma_shift=0.78,
                softness=0.44, vignette_amt=0.28, lift=(0.024, 0.020, 0.015),
                weave_px=0.40, seed_offset=44,
            )
            yield i, out
    write_plate("s04-newton-manuscript", gen(), nf)

# ----------------------------------------------------------------------
# S05: 7.20-8.32s (28f) | 4K 复古蘸水钢笔在泛黄旧纸上落墨（1.0x 电影原速，无缝衔接牛顿手稿与古籍翻页）
# 素材: v4-s05-vintage-nib.mp4 (Pexels 9388054, 3840x2160, 原生 25fps)
# ----------------------------------------------------------------------
def render_s05():
    nf = 28
    src = os.path.join(SRC, "v4-s05-vintage-nib.mp4")
    # 1.0x 原生 25fps，精准构图使复古蘸水笔尖与墨迹稳稳落在画面中下 65% 处，与前后古纸完全同色系！
    vf = "scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 11.2, vf, nf):
            l = raw.mean(axis=2, keepdims=True)
            y = l + (raw - l) * 0.78
            # 略提亮并统一至 S04 牛顿手稿 & S06 古籍的 16mm 暖象牙古纸色温
            y = np.clip((y - 0.01) * 1.18, 0.0, 1.0)
            y = y * np.array([1.05, 0.96, 0.80], dtype=np.float32) + np.array([0.02, 0.012, 0.0], dtype=np.float32)
            out = F.process_16mm(
                np.clip(y, 0.0, 1.0), i, grain_amt=0.032, halation_amt=0.16, chroma_shift=0.76,
                softness=0.44, vignette_amt=0.26, lift=(0.022, 0.019, 0.014),
                weave_px=0.40, seed_offset=50,
            )
            yield i, out
    write_plate("s05-vintage-nib", gen(), nf)

# ----------------------------------------------------------------------
# S06: 8.32-9.52s (30f) | 4K 复古泛黄旧书页微距翻动（无缝接续 S04 牛顿手稿 + S05 铅笔）
# 素材: v3-s06-vintage-book.mp4 (Pexels 13617608, 3840x2160, 5.01s)
# ----------------------------------------------------------------------
def render_s06():
    nf = 30
    src = os.path.join(SRC, "v3-s06-vintage-book.mp4")
    # 0.8s 起以 2.2x 优雅微快翻页，与 S04/S05 同属暖象牙古籍胶片色系！
    vf = "setpts=PTS/2.2,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 0.85, vf, nf):
            l = raw.mean(axis=2, keepdims=True)
            y = l + (raw - l) * 0.72
            y = np.clip((y - 0.03) * 1.08, 0.0, 1.0)
            y = y * np.array([1.04, 0.95, 0.79], dtype=np.float32)
            out = F.process_16mm(
                np.clip(y, 0.0, 1.0), i, grain_amt=0.032, halation_amt=0.16, chroma_shift=0.76,
                softness=0.45, vignette_amt=0.28, lift=(0.022, 0.019, 0.015),
                weave_px=0.40, seed_offset=60,
            )
            yield i, out
    write_plate("s06-vintage-book", gen(), nf)

# ----------------------------------------------------------------------
# S07: 9.52-10.72s (30f) | 鲜活微距生命：拱叶蜗牛攀爬（锚点 62% -> 74%）
# 素材: snail-leaf-8225191.mp4 (2560x1440, 30fps, 水平翻转向右攀爬)
# ----------------------------------------------------------------------
def render_s07():
    nf = 30
    src = os.path.join(SRC, "snail-leaf-8225191.mp4")
    # 13s -> 29s 以 12x 延时加速成 1.2s，蜗牛正好在拱形叶脊上优雅向前挪动！水平翻转使其向右攀爬
    # 裁切使叶脊弧顶刚好位于 y~600，上方是深暗虚化焦外暗林
    vf = "setpts=PTS/12.0,hflip,crop=2240:1260:160:0,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 13.5, vf, nf):
            # 1970s 柯达自然纪录片微距苔绿调色（压暗背景散景、让琥珀蜗牛与叶弧温润发光）
            r, g, b = raw[..., 0], raw[..., 1], raw[..., 2]
            r2 = r * 1.02 + g * 0.06
            g2 = g * 0.92 + r * 0.04
            b2 = b * 0.72 + g * 0.04
            y = np.clip(np.stack([r2, g2, b2], axis=2), 0.0, 1.0)
            l = y.mean(axis=2, keepdims=True)
            y = l + (y - l) * 0.72
            # 压暗上半部分焦外暗林，突出拱形叶脊和透明蜗牛
            top_dark = np.clip((520.0 - F.YY) / 520.0, 0.0, 1.0)[..., None]
            y = y * (1.0 - top_dark * 0.48)
            y = np.clip(y ** 1.15 * 1.06, 0.0, 1.0)
            out = F.process_16mm(
                y, i, grain_amt=0.032, halation_amt=0.18, chroma_shift=0.75,
                softness=0.45, vignette_amt=0.28, lift=(0.018, 0.022, 0.016),
                weave_px=0.40, seed_offset=7,
            )
            yield i, out
    write_plate("s07-snail-climb", gen(), nf)

# ----------------------------------------------------------------------
# S08: 10.72-11.84s (28f) | 暖琥珀微距叶片露珠（锚点 72% -> 82%）
# 素材: dewdrop-leaf-5210313.mp4 (3840x2160, 24fps, 垂直翻转使叶弧在下、露珠在弧顶偏右)
# ----------------------------------------------------------------------
def render_s08():
    nf = 28
    src = os.path.join(SRC, "dewdrop-leaf-5210313.mp4")
    # 垂直翻转 180°，让大露珠位于拱形叶缘之上，靠右偏心裁切使水珠落在 x≈74% 处！
    vf = "setpts=PTS/16.0,vflip,crop=2880:1620:220:540,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 22.0, vf, nf):
            # 转为柯达暖琥珀微距光影（衔接前面的苔绿蜗牛，带出温暖晶莹的水珠折射）
            r, g, b = raw[..., 0], raw[..., 1], raw[..., 2]
            r2 = r * 1.18 + g * 0.14
            g2 = g * 0.96 + r * 0.06
            b2 = b * 0.62 + g * 0.05
            y = np.clip(np.stack([r2, g2, b2], axis=2), 0.0, 1.0)
            l = y.mean(axis=2, keepdims=True)
            y = l + (y - l) * 0.72
            y = np.clip(y ** 1.12 * 1.04, 0.0, 1.0)
            out = F.process_16mm(
                y, i, grain_amt=0.032, halation_amt=0.22, chroma_shift=0.80,
                softness=0.46, vignette_amt=0.26, lift=(0.022, 0.019, 0.014),
                weave_px=0.40, seed_offset=8,
            )
            yield i, out
    write_plate("s08-amber-dew", gen(), nf)

# ----------------------------------------------------------------------
# S09: 11.84-13.32s (37f) | 暖色暮光结伴飞鸟掠过海平线（0.85x 电影丝滑慢镜，呼应 Never climb alone. 并无缝衔接 S10 晚霞拱丘）
# 素材: v4-s09-sunset-birds.mp4 (Pexels 15445355, Rafal Cho, 1920x1080, 原生 50fps)
# ----------------------------------------------------------------------
def render_s09():
    nf = 37
    src = os.path.join(SRC, "v4-s09-sunset-birds.mp4")
    # 6.8s 起原片 50fps 转为 0.85x 梦幻电影缓飞，1.05x 轻裁去除边缘杂物，地平线稳稳对齐前后镜弧线高度
    vf = "setpts=PTS/0.85,crop=1824:1026:60:24,scale=1920:1080:flags=lanczos,fps=25"
    def gen():
        for i, raw in stream_video_frames(src, 6.8, vf, nf):
            # 16mm 柯达暖杏暮色调色：柔化落日高光为琥珀杏桃色 + 暗部水面沉静蓝灰，直接衔接 S08 琥珀与 S10 晚霞
            lum = raw[..., 0] * 0.299 + raw[..., 1] * 0.587 + raw[..., 2] * 0.114
            l = raw.mean(axis=2, keepdims=True)
            y = l + (raw - l) * 0.82
            sh = np.clip((0.40 - lum) / 0.40, 0.0, 1.0)[..., None]
            hi = np.clip((lum - 0.36) / 0.64, 0.0, 1.0)[..., None]
            # 暗部水面给微凉炭蓝，高光天际给暖杏金红
            y = y * np.array([1.02, 0.96, 0.88], dtype=np.float32)
            y = y + sh * np.array([-0.008, 0.014, 0.042], dtype=np.float32)
            y = y + hi * np.array([0.068, 0.032, 0.004], dtype=np.float32)
            # 轻微压住最亮太阳核心，保留 16mm 柔光红晕且不抢白字
            comp = np.clip(y ** 1.08 * 0.97, 0.0, 1.0)
            out = F.process_16mm(
                comp, i, grain_amt=0.030, halation_amt=0.24, chroma_shift=0.72,
                softness=0.44, vignette_amt=0.25, lift=(0.018, 0.020, 0.024),
                weave_px=0.38, seed_offset=92,
            )
            yield i, out
    write_plate("s09-sunset-birds", gen(), nf)

# ----------------------------------------------------------------------
# S10: 13.32-18.52s (130f) | 16mm 暖沙杏桃拱形沙丘破晓闭环（无字底片 + 带字直出版）
# 素材: dune-silhouette-6398499.mp4 (4096x2160, 30fps)
# ----------------------------------------------------------------------
def make_clean_title_layer(text, font_size, cy=430):
    """纯极简无图标落版层（Libre Baskerville，柔和空气衬底，无生硬阴影）。"""
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = ImageFont.truetype(SERIF_FONT, font_size * S)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (W * S - tw) // 2 - bbox[0]
    ty = int(cy * S) - th // 2 - bbox[1]

    halo = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    ImageDraw.Draw(halo).text((tx, ty), text, font=font, fill=(38, 28, 22, 92))
    halo = halo.filter(ImageFilter.GaussianBlur(14 * S))
    ov = Image.alpha_composite(ov, halo)
    ImageDraw.Draw(ov).text((tx, ty), text, font=font, fill=(252, 245, 232, 244))
    return np.asarray(ov.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0

def render_s10():
    nf = 130  # 5.20s
    src = os.path.join(SRC, "dune-silhouette-6398499.mp4")
    # 4096x2160 -> 精确 16:9 裁切，保留最纯净拱形沙丘弧线与右侧独行剪影
    vf = "crop=3648:2052:160:40,scale=1920:1080:flags=lanczos,fps=25"

    # 同时产出：1) 无字 16mm 底片 s10-dune-end-clean.mp4（供 OpenMotion 工程自由改字）
    #          2) 胶片原生融字母带 s10-dune-end-titled.mp4（文字先合入 16mm 光学管线，成片质感拉满！）
    t_brand = make_clean_title_layer("kgbuddy", 72, cy=430)
    t_sub = make_clean_title_layer("For the long climb.", 48, cy=430)

    mp4_clean = os.path.join(PLATES, "s10-dune-end-clean.mp4")
    mp4_titled = os.path.join(PLATES, "s10-dune-end-titled.mp4")
    def open_enc(path):
        return subprocess.Popen([
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
            "-crf", "18", "-maxrate", "16M", "-bufsize", "24M", "-g", "10",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart", path,
        ], stdin=subprocess.PIPE)

    e_clean = open_enc(mp4_clean)
    e_titled = open_enc(mp4_titled)

    for i, raw in stream_video_frames(src, 0.25, vf, nf):
        graded = kodak_warm_sky_cool_ridge(raw, sky_boost=1.12)
        t = i / FPS

        # 无字底片
        out_clean = F.process_16mm(
            graded, i, grain_amt=0.030, halation_amt=0.20, chroma_shift=0.70,
            softness=0.42, vignette_amt=0.22, lift=(0.020, 0.021, 0.025),
            weave_px=0.38, seed_offset=10,
        )
        u_clean = (np.clip(out_clean, 0, 1) * 255 + 0.5).astype(np.uint8)
        e_clean.stdin.write(u_clean.tobytes())

        # 原生融字母带（0.56s->2.86s kgbuddy | 2.96s->4.56s For the long climb. | 4.56s->5.20s 留空镜余韵）
        op_b = 0.0
        if 0.56 <= t < 2.86:
            if t < 1.04: op_b = F.ease_in_out((t - 0.56) / 0.48)
            elif t < 2.38: op_b = 1.0
            else: op_b = 1.0 - F.ease_in_out((t - 2.38) / 0.48)

        op_s = 0.0
        if 2.96 <= t < 4.56:
            if t < 3.44: op_s = F.ease_in_out((t - 2.96) / 0.48)
            elif t < 4.08: op_s = 1.0
            else: op_s = 1.0 - F.ease_in_out((t - 4.08) / 0.48)

        comp = graded
        if op_b > 0.001:
            a = t_brand[..., 3:4] * op_b
            comp = comp * (1.0 - a) + t_brand[..., :3] * a
        if op_s > 0.001:
            a = t_sub[..., 3:4] * op_s
            comp = comp * (1.0 - a) + t_sub[..., :3] * a

        out_titled = F.process_16mm(
            comp, i, grain_amt=0.030, halation_amt=0.20, chroma_shift=0.70,
            softness=0.42, vignette_amt=0.22, lift=(0.020, 0.021, 0.025),
            weave_px=0.38, seed_offset=10,
        )
        u_titled = (np.clip(out_titled, 0, 1) * 255 + 0.5).astype(np.uint8)
        e_titled.stdin.write(u_titled.tobytes())

        if i == 42:
            Image.fromarray(u_titled).resize((640, 360), Image.LANCZOS).save(os.path.join(PLATES, "s10-brand_mid.jpg"), quality=90)
        if i == 92:
            Image.fromarray(u_titled).resize((640, 360), Image.LANCZOS).save(os.path.join(PLATES, "s10-sub_mid.jpg"), quality=90)

    e_clean.stdin.close(); e_clean.wait()
    e_titled.stdin.close(); e_titled.wait()
    print(f"BUILT s10-dune-end-clean.mp4 & s10-dune-end-titled.mp4 ({nf}f / {nf/FPS:.2f}s)", flush=True)

SHOTS = {
    "s01": render_s01,
    "s02": render_s02,
    "s03": render_s03,
    "s04": render_s04,
    "s05": render_s05,
    "s06": render_s06,
    "s07": render_s07,
    "s08": render_s08,
    "s09": render_s09,
    "s10": render_s10,
}

if __name__ == "__main__":
    targets = sys.argv[1:] or list(SHOTS.keys())
    for k in targets:
        SHOTS[k]()
