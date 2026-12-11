"""组装 kgbuddy · 16mm 复古胶片版（方案 B 四段跨镜定帧字幕版）：
1. 读取 10 镜无字 16mm 底片，在全片时间轴上叠加 2x 超采样 16mm 融字字幕层（跨镜稳态定帧、零跳动），
   输出高码率母带 (kgbuddy-16mm-高码母带.mp4) 与全平台秒开版 (kgbuddy-16mm.mp4, <10MB)；
2. 构建完整可编辑的 OpenMotion / HyperFrames 工程目录（主时间轴独立文字轨，4 段文字均可直接在 Studio 修改）；
3. 按 openmotion.project-archive v1 规范打包可导入的 kgbuddy-16mm.openmotion.zip。
"""
import hashlib, json, os, shutil, subprocess, uuid, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ROOT))
PLATES = os.path.join(ROOT, "试片")
ENG = os.path.join(ROOT, "工程")
ASSETS = os.path.join(ENG, "assets")
COMPS = os.path.join(ENG, "compositions")
SCENES = os.path.join(ENG, "scenes")
SERIF_FONT = os.path.join(REPO, "GPT-6.2", "工程", "assets", "LibreBaskerville.ttf")
for d in (ASSETS, COMPS, SCENES):
    os.makedirs(d, exist_ok=True)

W, H, FPS = 1920, 1080, 25
S = 2

SHOTS = [
    ("s01-ridge-start",       "01 山脊独行",   70,  "s01-ridge-start.mp4"),
    ("s02-desert-ridge",      "02 大漠沙脊",   45,  "s02-desert-ridge.mp4"),
    ("s03-ocean-sunrise",     "03 海平破晓",   35,  "s03-ocean-sunrise.mp4"),
    ("s04-newton-manuscript", "04 牛顿手稿",   30,  "s04-newton-manuscript.mp4"),
    ("s05-vintage-nib",       "05 复古蘸水笔", 28,  "s05-vintage-nib.mp4"),
    ("s06-vintage-book",      "06 古籍翻页",   30,  "s06-vintage-book.mp4"),
    ("s07-snail-climb",       "07 拱叶蜗牛",   30,  "s07-snail-climb.mp4"),
    ("s08-amber-dew",         "08 琥珀露珠",   28,  "s08-amber-dew.mp4"),
    ("s09-sunset-birds",      "09 暮光飞鸟",   37,  "s09-sunset-birds.mp4"),
    ("s10-dune-end",          "10 拱丘落版",  130,  "s10-dune-end-clean.mp4"),
]

# 方案 B：四段式极简跨镜定帧字幕 (id, var_name, text, size, cy, t_in, t_hold_start, t_hold_end, t_out, halo_alpha, scrim_alpha)
TITLES = [
    ("t-line1",   "line1",   "The road is long.",        46, 395,  0.44,  0.88,  2.04,  2.48, 155, 0.09),
    ("t-line2",   "line2",   "Every page, with clarity.",46, 540,  6.20,  6.64,  8.76,  9.20, 195, 0.24),
    ("t-line3",   "line3",   "Never climb alone.",       46, 415,  9.76, 10.20, 12.52, 12.96, 170, 0.14),
    ("t-brand",   "brand",   "kgbuddy",                  72, 430, 13.88, 14.36, 15.70, 16.18, 115, 0.00),
    ("t-tagline", "tagline", "Your study companion.",    48, 430, 16.28, 16.76, 17.40, 17.88, 118, 0.00),
]

def sec(fr):
    return f"{fr / FPS:.2f}"

def ease_io(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)

def title_opacity(t, t_in, t_hs, t_he, t_out):
    if t < t_in or t > t_out:
        return 0.0
    if t < t_hs:
        return ease_io((t - t_in) / max(t_hs - t_in, 1e-6))
    if t <= t_he:
        return 1.0
    return 1.0 - ease_io((t - t_he) / max(t_out - t_he, 1e-6))

def make_title_rgba(text, font_size, cy, halo_alpha=110, scrim_alpha=0.0):
    """2x 超采样抗锯齿 + 柔和暖棕光学空气衬底 + 轻微胶片柔焦，使文字自然融进 16mm 画面。"""
    ov = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    font = ImageFont.truetype(SERIF_FONT, font_size * S)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (W * S - tw) // 2 - bbox[0]
    ty = int(cy * S) - th // 2 - bbox[1]

    # 极轻椭圆羽化暗褐光学压光（仅在亮纸/亮云底片上启用，完全无边界感，自然拉升白字易读性）
    if scrim_alpha > 0.001:
        scrim_lo = Image.new("RGBA", (W // 2, H // 2), (0, 0, 0, 0))
        sd = ImageDraw.Draw(scrim_lo)
        cx_l, cy_l = W // 4, int(cy) // 2
        rx_l, ry_l = (tw // (2 * S) + 120) // 2, (th // (2 * S) + 54) // 2
        sd.ellipse((cx_l - rx_l, cy_l - ry_l, cx_l + rx_l, cy_l + ry_l), fill=(24, 17, 12, int(255 * scrim_alpha)))
        scrim = scrim_lo.filter(ImageFilter.GaussianBlur(29)).resize((W * S, H * S), Image.BILINEAR)
        ov = Image.alpha_composite(ov, scrim)

    # 两层柔和空气底（宽暗柔光 + 紧贴字缘微托），确保亮云/浅纸/古籍上都极度清晰优雅，无生硬投影
    halo_wide = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    ImageDraw.Draw(halo_wide).text((tx, ty), text, font=font, fill=(26, 18, 13, halo_alpha))
    halo_wide = halo_wide.filter(ImageFilter.GaussianBlur(18 * S))

    halo_tight = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    ImageDraw.Draw(halo_tight).text((tx, ty), text, font=font, fill=(30, 20, 14, int(halo_alpha * 0.78)))
    halo_tight = halo_tight.filter(ImageFilter.GaussianBlur(6 * S))

    ov = Image.alpha_composite(ov, halo_wide)
    ov = Image.alpha_composite(ov, halo_tight)

    # 文字本体做 0.4px 极轻胶片光学柔化（避免生硬像素感）
    txt_layer = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    ImageDraw.Draw(txt_layer).text((tx, ty), text, font=font, fill=(252, 245, 232, 246))
    txt_layer = txt_layer.filter(ImageFilter.GaussianBlur(0.60))
    ov = Image.alpha_composite(ov, txt_layer)

    return np.asarray(ov.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def build_master_mp4():
    """读取 10 镜干净 16mm 底片，实时合入跨镜定帧 16mm 光学融字字幕，输出双版本成片。"""
    concat_list = os.path.join(PLATES, "concat_clean.txt")
    with open(concat_list, "w", encoding="utf-8") as f:
        for _, _, _, fname in SHOTS:
            f.write(f"file '{os.path.join(PLATES, fname)}'\n")

    total_frames = sum(fr for _, _, fr, _ in SHOTS)
    score_wav = os.path.join(HERE, "long-climb-score.wav")
    master_mp4 = os.path.join(ROOT, "kgbuddy-16mm-高码母带.mp4")
    out_mp4 = os.path.join(ROOT, "kgbuddy-16mm.mp4")

    # 预渲染 5 个 2x 超采样融字层
    layers = [(spec, make_title_rgba(spec[2], spec[3], spec[4], spec[9], spec[10])) for spec in TITLES]
    rng = np.random.default_rng(20261210)

    dec = subprocess.Popen([
        "ffmpeg", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_list,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    ], stdout=subprocess.PIPE)

    enc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", score_wav,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
        "-crf", "18", "-maxrate", "12M", "-bufsize", "18M", "-g", "25",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        master_mp4,
    ], stdin=subprocess.PIPE)

    check_frames = {36: "sub1_road.jpg", 168: "sub2_newton.jpg", 188: "sub2_clarity.jpg", 278: "sub3_alone.jpg", 308: "sub3_birds.jpg", 374: "sub4_brand.jpg", 426: "sub5_companion.jpg"}
    for i in range(total_frames):
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        t = i / FPS
        active = []
        for spec, rgba in layers:
            op = title_opacity(t, spec[5], spec[6], spec[7], spec[8])
            if op > 0.002:
                active.append((op, rgba))

        if not active:
            enc.stdin.write(buf)
        else:
            fr = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3).astype(np.float32) / 255.0
            # 为文字叠一点极细微的动态 16mm 银盐颗粒，让字完全像冲印在胶片里
            g_small = rng.normal(0.0, 0.024, (H // 2, W // 2)).astype(np.float32)
            g_up = np.asarray(
                Image.fromarray(np.clip(g_small * 2000 + 128, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR),
                dtype=np.float32
            )
            grain = ((g_up - 128.0) / 2000.0)[..., None]
            for op, rgba in active:
                a = rgba[..., 3:4] * op
                txt_rgb = np.clip(rgba[..., :3] + grain, 0.0, 1.0)
                fr = fr * (1.0 - a) + txt_rgb * a
            u8 = (np.clip(fr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            enc.stdin.write(u8.tobytes())
            if i in check_frames:
                Image.fromarray(u8).resize((640, 360), Image.LANCZOS).save(os.path.join(PLATES, check_frames[i]), quality=90)

    dec.stdout.close(); dec.wait()
    enc.stdin.close(); enc.wait()
    os.remove(concat_list)

    # 压制全平台秒开版 (~9MB, 保留 16mm 胶片颗粒且兼容 10MB 预览器上限)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", master_mp4,
        "-c:v", "libx264", "-preset", "slow", "-tune", "film", "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
        "-b:v", "3900k", "-maxrate", "4500k", "-bufsize", "8000k", "-g", "25",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
        out_mp4,
    ], check=True)
    print("MASTER MP4 BUILT:", out_mp4, "&", master_mp4)
    return out_mp4

def build_openmotion_project():
    """生成完整可编辑 OpenMotion 工程（主时间轴含跨镜定帧文字轨，每句均可直接编辑）。"""
    shutil.copy(os.path.join(REPO, "GPT-6.2", "天体版", "工程", "assets", "gsap.min.js"), os.path.join(ASSETS, "gsap.min.js"))
    shutil.copy(os.path.join(REPO, "GPT-6.2", "工程", "assets", "LibreBaskerville.ttf"), os.path.join(ASSETS, "LibreBaskerville.ttf"))
    shutil.copy(os.path.join(REPO, "GPT-6.2", "工程", "assets", "LibreBaskerville-LICENSE.txt"), os.path.join(ASSETS, "LibreBaskerville-LICENSE.txt"))
    shutil.copy(os.path.join(REPO, "GPT-6.2", "天体版", "工程", "hyperframes.json"), os.path.join(ENG, "hyperframes.json"))
    shutil.copy(os.path.join(HERE, "long-climb-score.wav"), os.path.join(ASSETS, "long-climb-score.wav"))

    g = np.random.default_rng(1616).normal(0, 1, (540, 960))
    rgba = np.zeros((540, 960, 4), np.uint8)
    rgba[..., 3] = np.clip(np.abs(g) * 14, 0, 48).astype(np.uint8)
    rgba[..., :3] = np.where(g[..., None] > 0, 250, 48)
    Image.fromarray(rgba).save(os.path.join(ASSETS, "grain.png"))

    for key, _, _, fname in SHOTS:
        src = os.path.join(PLATES, fname)
        dst = os.path.join(ASSETS, f"{key}.mp4")
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", src,
            "-an", "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
            "-crf", "20", "-maxrate", "10M", "-bufsize", "15M", "-g", "5",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart", dst,
        ], check=True)

    # 10 个干净镜头 composition
    for key, label, dur_fr, _ in SHOTS:
        html = f"""<template id="k-{key}-template">
  <div class="frame" data-composition-id="k-{key}" data-width="1920" data-height="1080" data-duration="{sec(dur_fr)}">
    <video id="k-{key}-plate" class="plate clip" src="assets/{key}.mp4" data-start="0" data-duration="{sec(dur_fr)}" data-track-index="0" playsinline muted preload="auto"></video>
  </div>
  <script>
    (() => {{
      const tl = gsap.timeline({{ paused: true }});
      tl.set({{}}, {{}}, {sec(dur_fr)});
      window.__timelines = window.__timelines || {{}};
      window.__timelines["k-{key}"] = tl;
    }})();
  </script>
</template>
"""
        with open(os.path.join(COMPS, f"k-{key}.html"), "w", encoding="utf-8") as f:
            f.write(html)

    # 跨镜定帧全局字幕 composition（独立置顶轨道，可在 Studio 随时改字和调时）
    total_fr = sum(fr for _, _, fr, _ in SHOTS)
    total_s = sec(total_fr)
    title_divs = []
    title_anim = []
    for tid, var_name, text, size, cy, t_in, t_hs, t_he, t_out, _, _ in TITLES:
        top_px = cy - 80
        title_divs.append(
            f'    <div class="titleline" id="{tid}" data-var-text="{var_name}" '
            f'style="top:{top_px}px;font-size:{size}px">{text}</div>'
        )
        title_anim.append(f'      tl.fromTo("#{tid}", {{ opacity: 0 }}, {{ opacity: 1, duration: {t_hs - t_in:.2f}, ease: "sine.inOut" }}, {t_in:.2f});')
        title_anim.append(f'      tl.to("#{tid}", {{ opacity: 0, duration: {t_out - t_he:.2f}, ease: "sine.inOut" }}, {t_he:.2f});')

    titles_comp = f"""<template id="k-titles-template">
  <div class="frame" data-composition-id="k-titles" data-width="1920" data-height="1080" data-duration="{total_s}">
{chr(10).join(title_divs)}
    <img class="plate filmgrain" src="assets/grain.png" alt="" />
  </div>
  <script>
    (() => {{
      const tl = gsap.timeline({{ paused: true }});
{chr(10).join(title_anim)}
      tl.set({{}}, {{}}, {total_s});
      window.__timelines = window.__timelines || {{}};
      window.__timelines["k-titles"] = tl;
    }})();
  </script>
</template>
"""
    with open(os.path.join(COMPS, "k-titles.html"), "w", encoding="utf-8") as f:
        f.write(titles_comp)

    rows = []
    cur = 0
    for key, label, dur_fr, _ in SHOTS:
        rows.append(
            f'<div class="clip" id="shot-k-{key}" data-composition-id="k-{key}" '
            f'data-composition-src="compositions/k-{key}.html" data-start="{sec(cur)}" '
            f'data-duration="{sec(dur_fr)}" data-track-index="0" data-track-kind="graphics" data-label="{label}"></div>'
        )
        cur += dur_fr
    rows.append(
        f'<div class="clip" id="shot-k-titles" data-composition-id="k-titles" '
        f'data-composition-src="compositions/k-titles.html" data-start="0.00" '
        f'data-duration="{total_s}" data-track-index="2" data-track-kind="graphics" data-label="四段跨镜字幕与落版"></div>'
    )

    index_html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=1920,height=1080">
<title>kgbuddy · 16mm Film</title><script src="assets/gsap.min.js"></script>
<style>
@font-face{{font-family:LibreBaskerville;src:url('assets/LibreBaskerville.ttf') format('truetype');font-weight:400;font-style:normal;font-display:block}}
*{{box-sizing:border-box}}html,body{{margin:0;width:1920px;height:1080px;overflow:hidden;background:#09090b}}
#film,.frame{{position:relative;overflow:hidden;width:1920px;height:1080px}}
#film>.clip:not(audio),.plate{{position:absolute;inset:0;width:1920px;height:1080px}}
.plate{{display:block;object-fit:cover}}
.titleline{{position:absolute;left:0;width:1920px;height:160px;line-height:160px;text-align:center;color:#fcf5e8;opacity:0;font-family:LibreBaskerville,Georgia,serif;letter-spacing:0.01em;white-space:nowrap;pointer-events:none;text-shadow:0 0 38px rgba(24,17,12,0.72),0 0 12px rgba(26,18,13,0.52);filter:blur(0.32px)}}
.filmgrain{{pointer-events:none;opacity:0.20;mix-blend-mode:overlay}}
</style></head><body><main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-fps="25" data-start="0" data-duration="{total_s}">
{chr(10).join(rows)}
<audio class="clip" id="score" src="assets/long-climb-score.wav" data-start="0" data-duration="{total_s}" data-track-index="1" data-label="Long Climb (16mm Tape)" data-volume="1" preload="auto"></audio>
</main><script>window.__timelines=window.__timelines||{{}};const sequence=gsap.timeline({{paused:true}});sequence.set({{}},{{}},{total_s});window.__timelines.main=sequence;</script></body></html>
"""
    with open(os.path.join(ENG, "index.html"), "w", encoding="utf-8") as f:
        f.write(index_html)
    print("OPENMOTION PROJECT BUILT:", ENG, "total:", total_s)

def pack_openmotion_zip():
    proj_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "kgbuddy-16mm-film-v2"))
    root_prefix = f"projects/{proj_id}"
    files_meta = []
    abs_list = []

    for dirpath, _, filenames in os.walk(ENG):
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, ENG).replace(os.sep, "/")
            files_meta.append({
                "path": rel,
                "bytes": os.path.getsize(full),
                "sha256": sha256_file(full),
            })
            abs_list.append((full, f"{root_prefix}/{rel}"))

    files_meta.sort(key=lambda x: x["path"])
    rev_src = "\n".join(f"{m['path']}:{m['sha256']}" for m in files_meta).encode("utf-8")
    revision = hashlib.sha256(rev_src).hexdigest()
    manifest = {
        "format": "openmotion.project-archive",
        "version": 1,
        "projects": [{
            "title": "kgbuddy · 16mm 胶片版",
            "root": root_prefix,
            "revision": revision,
            "files": files_meta,
        }],
    }

    out_zip = os.path.join(ROOT, "kgbuddy-16mm.openmotion.zip")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("openmotion-projects.json", json.dumps(manifest, ensure_ascii=False))
        for full, arc in sorted(abs_list, key=lambda x: x[1]):
            zf.write(full, arc)
    print("OPENMOTION ZIP PACKED:", out_zip, f"({os.path.getsize(out_zip)/1048576:.1f} MB, {len(files_meta)} files)")
    return out_zip

if __name__ == "__main__":
    build_master_mp4()
    build_openmotion_project()
    pack_openmotion_zip()
