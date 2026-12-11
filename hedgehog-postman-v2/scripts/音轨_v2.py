"""《刺猬邮差 v2》24.5 秒原创纸剧场配乐与拟音。
包含：八音盒拨弦主旋律、兔子俏皮木琴、袋鼠温暖和弦、大灰狼亮相低音弦反差+受惊颤音、
温柔摸头回暖旋律、车铃、木门轻开、纸封与三只折纸鸟扑翅落月风铃。"""
import math
import wave
import numpy as np

RATE = 48000


def make_audio_v2(path, length=27.5):
    rng = np.random.default_rng(2026)
    mix = np.zeros((round(RATE * length), 2), dtype=np.float64)

    def place(buf, start, pan=0.0):
        idx = round(RATE * start)
        if idx < 0:
            buf = buf[-idx:]
            idx = 0
        count = min(len(buf), len(mix) - idx)
        if count <= 0:
            return
        mix[idx:idx + count, 0] += buf[:count] * math.sqrt((1 - pan) * 0.5)
        mix[idx:idx + count, 1] += buf[:count] * math.sqrt((1 + pan) * 0.5)

    def pluck(midi, start, volume=0.14, dur=1.25, pan=0.0, soft=False):
        t = np.arange(round(RATE * dur)) / RATE
        f = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        env = (1 - np.exp(-t * 92)) * np.exp(-t * (2.8 if soft else 4.2))
        wav = (np.sin(2 * np.pi * f * t)
               + 0.34 * np.sin(2 * np.pi * f * 2 * t + 0.21) * np.exp(-t * 4)
               + 0.18 * np.sin(2 * np.pi * f * 3.005 * t + 0.11) * np.exp(-t * 5))
        sig = wav * env * volume
        place(sig, start, pan)
        place(sig * 0.14, start + 0.135, -pan)

    def marimba(midi, start, volume=0.11, dur=0.45, pan=0.12):
        t = np.arange(round(RATE * dur)) / RATE
        f = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        env = (1 - np.exp(-t * 240)) * np.exp(-t * 9.5)
        wav = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * f * 4.0 * t) * np.exp(-t * 22)
        place(wav * env * volume, start, pan)

    def cello_swell(midi, start, dur=1.15, volume=0.17, pan=0.18):
        """大灰狼亮相瞬间低沉温暖的大提琴拉弦，制造反差喜感。"""
        t = np.arange(round(RATE * dur)) / RATE
        f = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        vib = 1.0 + 0.004 * np.sin(2 * np.pi * 4.8 * t)
        phase = 2 * np.pi * np.cumsum(f * vib) / RATE
        wav = (0.65 * np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.16 * np.sin(3 * phase) + 0.07 * np.sin(4 * phase))
        env = (1 - np.exp(-t * 14)) * np.exp(-np.maximum(0, t - dur * 0.55) * 4.2)
        place(wav * env * volume, start, pan)

    def boing(start, volume=0.075, pan=-0.18):
        """小刺猬邮差帽吓得弹起时的轻微卡通纸簧音效。"""
        dur = 0.36
        t = np.arange(round(RATE * dur)) / RATE
        f = 290 + 260 * np.exp(-t * 8) * np.sin(2 * np.pi * 13 * t)
        phase = 2 * np.pi * np.cumsum(f) / RATE
        env = (1 - np.exp(-t * 180)) * np.exp(-t * 9.0)
        place(np.sin(phase) * env * volume, start, pan)

    def bell(at, base=1290, volume=0.075, pan=-0.14):
        t = np.arange(int(RATE * 1.35)) / RATE
        snd = sum(a * np.sin(2 * np.pi * base * ratio * t) * np.exp(-t / d)
                  for ratio, a, d in [(1, .64, .34), (2.41, .33, .21), (3.83, .20, .16), (5.29, .08, .09)])
        place(volume * snd * (1 - np.exp(-t * 1800)), at, pan)

    def paper(at, timespan, volume, pan=0.0):
        n = int(RATE * timespan)
        t = np.arange(n) / RATE
        noise = rng.normal(size=n)
        band = np.convolve(noise, np.ones(7) / 7, mode='same') - np.convolve(noise, np.ones(53) / 53, mode='same')
        place(band * volume * np.sin(np.pi * t / timespan) ** 2, at, pan)

    def wood_creak(at, volume=0.065, pan=0.12):
        dur = 0.32
        t = np.arange(round(RATE * dur)) / RATE
        f = 210 + 70 * (t / dur) + 18 * np.sin(2 * np.pi * 24 * t)
        phase = 2 * np.pi * np.cumsum(f) / RATE
        env = np.sin(np.pi * t / dur) ** 1.4
        place((0.7 * np.sin(phase) + 0.3 * np.sin(2.3 * phase)) * env * volume, at, pan)

    # 1) 温暖伴奏分解和弦（15.1s–16.45s 故意留白悬停，让给大灰狼惊喜反差！）
    chords = [
        (0.10, (55, 62, 66, 71)),
        (1.98, (52, 59, 64, 67)),
        (3.86, (48, 55, 60, 64)),
        (5.74, (50, 57, 62, 66)),
        (7.62, (55, 62, 66, 71)),
        (9.50, (52, 59, 64, 67)),
        (11.38, (48, 55, 60, 64)),
        (13.26, (50, 57, 62, 66)),
        # 15.14s–16.55s 戏剧停顿，随后大灰狼摸头瞬间温柔重起！
        (16.65, (48, 55, 60, 64)),
        (18.53, (50, 57, 62, 66)),
        # 20.15s–23.10s 驶离小镇骑入开阔月夜的抒情骑行乐段
        (20.41, (55, 62, 66, 71)),
        (22.29, (52, 59, 64, 67)),
        # 23.35s–27.50s 三只折纸白鸽飞上弯月 + 落月收尾
        (24.17, (48, 55, 60, 64)),
        (26.05, (55, 62, 66, 71)),
    ]
    for at, chord in chords:
        for k, (delay, vol) in enumerate([(0, .072), (.47, .045), (.94, .048), (1.41, .040)]):
            if 15.25 <= at + delay <= 16.55:
                continue
            pluck(chord[k], at + delay, vol, 1.55, -0.35 + k * 0.12, soft=True)

    # 2) 主旋律：第一段明朗骑行 + 兔子欢快木琴 + 袋鼠柔和拨弦 + 摸头治愈高音 + 驶离小镇月夜骑行 + 三鸽落月
    melody = [
        # 开场出发
        (0.45, 74, .11), (0.92, 71, .085), (1.44, 69, .08), (2.10, 67, .09),
        # 兔子段（轻快）
        (4.25, 76, .095), (4.75, 74, .085), (5.30, 71, .085),
        # 骑向袋鼠
        (6.45, 69, .09), (6.95, 71, .095), (7.45, 74, .10), (7.95, 76, .09),
        # 袋鼠温暖掏信
        (9.75, 74, .09), (10.35, 71, .085), (10.95, 74, .095), (11.55, 76, .085),
        # 骑向暮蓝紫屋
        (12.65, 74, .085), (13.20, 71, .08), (13.80, 69, .075), (14.40, 67, .07),
        # 摸头治愈回暖！（高音区晶莹温柔）
        (16.75, 76, .105), (17.25, 79, .115), (17.80, 81, .11), (18.45, 79, .10),
        (19.05, 76, .095), (19.65, 74, .09),
        # 告别小镇、独自骑入开阔静谧月夜的温暖抒情骑行段（20.2–23.0s）
        (20.30, 71, .09), (20.82, 74, .095), (21.35, 76, .10), (21.92, 74, .09),
        (22.48, 71, .085), (22.95, 74, .08),
        # 停稳放飞三只折纸白鸽飞向弯月（23.35–27.0s）
        (23.50, 76, .105), (23.95, 78, .105), (24.42, 79, .115),
        (24.98, 83, .110), (25.52, 81, .095), (26.05, 79, .110), (26.62, 83, .090),
    ]
    for at, note, vol in melody:
        pluck(note, at, vol, 1.55, 0.22)

    # 3) 兔子出场俏皮木琴跳音
    for at, note in [(3.15, 79), (3.34, 83), (3.54, 86), (4.95, 83), (5.12, 86)]:
        marimba(note, at, 0.085, 0.35, 0.18)

    # 4) 骑行车轮纸面轻沙声（四段真实行驶：含结尾驶离小镇的 2.8 秒抒情月夜骑行！）
    for seg_start, seg_end in [(0.18, 2.65), (6.25, 8.45), (12.35, 14.65), (20.15, 22.90)]:
        for at in np.arange(seg_start, seg_end, 0.21):
            paper(at, 0.028, 0.036, -0.35)

    # 5) 三次停站车铃 + 三次推门木响 + 收信纸张沙沙 + 驶离紫屋告别轻铃
    bell(2.32, 1290, 0.075); bell(2.49, 1350, 0.048)
    wood_creak(2.88, 0.06, 0.14)
    paper(4.05, 0.18, 0.11, 0.05); paper(4.85, 0.16, 0.09, -0.08)

    bell(8.12, 1260, 0.072); bell(8.29, 1320, 0.045)
    wood_creak(8.70, 0.065, 0.14)
    paper(9.65, 0.24, 0.10, 0.10); paper(10.85, 0.18, 0.10, -0.06)

    bell(14.32, 1220, 0.065)
    wood_creak(14.92, 0.08, 0.16)

    # 6) 大灰狼亮相反差 + 刺猬惊吓弹帽 + 摸头轻拍两下
    cello_swell(43, 15.22, dur=1.20, volume=0.18, pan=0.16)
    boing(15.48, volume=0.075, pan=-0.20)
    paper(16.92, 0.16, 0.085, -0.05)
    paper(17.52, 0.16, 0.085, -0.05)
    paper(18.65, 0.20, 0.11, 0.02)
    bell(20.10, 1360, 0.048, -0.10)  # 离开大灰狼家时的温暖告别轻铃

    # 7) 骑入月夜停稳后：三封信浮空魔法琶音 (23.02/23.16/23.30s) -> 三只白鸽依次展翅 -> 三声晶莹落月风铃！
    for at, note in [(23.02, 79), (23.16, 83), (23.30, 86), (23.42, 91)]:
        pluck(note, at, 0.088, 1.35, -0.10 + (at - 23.02) * 0.5, soft=False)
    for bird_start, pan0 in [(23.45, -0.05), (23.85, 0.02), (24.25, 0.08)]:
        for k, dt in enumerate(np.arange(0.0, 2.05, 0.21)):
            paper(bird_start + dt, 0.12, 0.078 * (1 - 0.035 * k), min(0.45, pan0 + k * 0.04))
    bell(25.55, 1580, 0.048, 0.28)
    bell(25.90, 1760, 0.052, 0.32)
    bell(26.25, 1980, 0.056, 0.35)

    # 首尾平滑淡入淡出
    fade_in = int(0.06 * RATE)
    fade_out = int(0.55 * RATE)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    gain = 0.74 / max(float(np.max(np.abs(mix))), 0.01)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(mix * gain, -0.99, 0.99) * 32767).astype('<i2').tobytes())
