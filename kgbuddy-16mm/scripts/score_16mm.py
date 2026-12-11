"""18.52 秒原创复古磁带氛围配乐《Long Climb (16mm Tape)》
48kHz 立体声，完全模拟温暖低通合成弦乐垫 + 磁带微颤 (wow & flutter) + 毛毡钢琴呼吸单音 + 柔和自然微风。
彻底去除电子钟声与噪音踩雪，所有呼吸与情绪推进精确对齐 10 镜切点。
"""
import math, os, wave
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
DUR = 18.52
N = round(SR * DUR)
t = np.arange(N, dtype=np.float64) / SR
tau = 2.0 * np.pi
rng = np.random.default_rng(20261210)

# 10 镜精确切点 (对应 463 帧 @ 25fps)
CUTS = [0.00, 2.80, 4.60, 6.00, 7.20, 8.32, 9.52, 10.72, 11.84, 13.32]

def band(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    g = ((f / lo) ** 2 / (1.0 + (f / lo) ** 2)) / (1.0 + (f / hi) ** 4)
    return np.fft.irfft(X * g, len(x))

def interp(ts, vs):
    return np.interp(t, ts, vs)

L = np.zeros(N, dtype=np.float64)
R = np.zeros(N, dtype=np.float64)

def add_stereo(sig, at, pan=0.0, g=1.0):
    i0 = round(at * SR)
    ln = min(len(sig), N - i0)
    if ln <= 0:
        return
    L[i0:i0 + ln] += sig[:ln] * g * math.cos((pan + 1.0) * math.pi / 4.0)
    R[i0:i0 + ln] += sig[:ln] * g * math.sin((pan + 1.0) * math.pi / 4.0)

# 1. 全局模拟磁带音高微颤 (Wow & Flutter)
wow = 1.0 + 0.0020 * np.sin(tau * 0.44 * t) + 0.0007 * np.sin(tau * 2.85 * t + 0.7)
pt = np.cumsum(wow) / SR

# 2. 两段式温暖模拟弦乐/风琴垫：
#    0.00-13.32s: D minor 9 沉静蓄力逐渐打开
#    13.32-18.52s: 切到明朗温暖的 F major 9 辽阔释放
env_a = interp([0.0, 0.9, 4.6, 8.3, 11.8, 13.15, 13.45, 18.52],
               [0.0, 0.34, 0.48, 0.62, 0.82, 0.90, 0.06, 0.0])
voices_a = [
    (73.42,  0.22, -0.15),  # D2
    (110.00, 0.14,  0.20),  # A2
    (146.83, 0.16, -0.22),  # D3
    (174.61, 0.11,  0.25),  # F3
    (220.00, 0.09, -0.30),  # A3
    (261.63, 0.06,  0.34),  # C4
    (329.63, 0.045,-0.38),  # E4
]
for freq, amp, pan in voices_a:
    # 温暖泛音混合 + 随时间慢慢打开的音色呼吸
    s = (np.sin(tau * freq * pt)
         + 0.24 * np.sin(tau * freq * 2.0 * pt + 0.35)
         + 0.09 * np.sin(tau * freq * 3.0 * pt + 0.8))
    s = band(s, 42, 760) * amp * env_a * (1.0 + 0.08 * np.sin(tau * 0.27 * t + freq))
    L += s * math.cos((pan + 1.0) * math.pi / 4.0)
    R += s * math.sin((pan + 1.0) * math.pi / 4.0)

#    13.32s 之后：辽阔明朗的 Fmaj9 收尾温暖铺底（与 Sample B 同样高级治愈的声场）
env_b = interp([0.0, 13.18, 13.52, 15.8, 17.6, 18.52],
               [0.0, 0.0,   0.78,  0.86, 0.42, 0.0])
voices_b = [
    (87.31,  0.23, -0.14),  # F2
    (130.81, 0.16,  0.18),  # C3
    (174.61, 0.14, -0.22),  # F3
    (220.00, 0.10,  0.24),  # A3
    (261.63, 0.08, -0.30),  # C4
    (329.63, 0.06,  0.34),  # E4
]
for freq, amp, pan in voices_b:
    s = (np.sin(tau * freq * pt)
         + 0.22 * np.sin(tau * freq * 2.0 * pt + 0.25)
         + 0.07 * np.sin(tau * freq * 3.0 * pt + 0.5))
    s = band(s, 42, 740) * amp * env_b
    L += s * math.cos((pan + 1.0) * math.pi / 4.0)
    R += s * math.sin((pan + 1.0) * math.pi / 4.0)

# 3. 温暖毛毡钢琴单音（Felt Piano，低通柔和、绝非电子钟声）
def felt_note(freq, at, g=0.22, pan=0.0, dec=1.15):
    ln = int(SR * (dec * 2.6))
    x = np.arange(ln) / SR
    # 柔软的毛毡锤击包络（18-24ms 起音，无尖刺）
    env = np.minimum(1.0, x / 0.020) * np.exp(-x / dec)
    # 细微失谐双弦增强真实原声感
    s = (0.65 * np.sin(tau * freq * x)
         + 0.35 * np.sin(tau * (freq * 1.0014) * x + 0.2)
         + 0.26 * np.sin(tau * freq * 2.0 * x) * np.exp(-x / (dec * 0.28))
         + 0.08 * np.sin(tau * freq * 3.0 * x) * np.exp(-x / (dec * 0.14))) * env
    # 极轻微木质锤击闷响
    thump = band(rng.normal(size=ln), 70, 320) * np.minimum(1.0, x / 0.004) * np.exp(-x / 0.035) * 0.14
    s = band(s + thump, 55, 1300)
    add_stereo(s, at, pan, g)

# 随 10 镜推进的克制旋律线条（留白呼吸，不机械每拍乱敲）
notes = [
    (293.66, 0.25, 0.20, -0.20, 1.45),  # S01 D4
    (220.00, 1.65, 0.13,  0.15, 1.30),  # S01 A3
    (329.63, 2.80, 0.21,  0.18, 1.25),  # S02 E4
    (349.23, 4.60, 0.22, -0.18, 1.20),  # S03 F4
    (293.66, 6.00, 0.22, -0.22, 0.95),  # S04 D4 (测绘镜)
    (329.63, 7.20, 0.23,  0.12, 0.95),  # S05 E4 (落笔镜)
    (392.00, 8.32, 0.24,  0.22, 0.95),  # S06 G4 (星图镜)
    (440.00, 9.52, 0.25, -0.14, 1.05),  # S07 A4 (蜗牛呼吸位)
    (392.00, 10.72, 0.21, 0.18, 1.00),  # S08 G4 (露珠)
    (440.00, 11.84, 0.27, -0.10, 1.35), # S09 A4 (极光推升)
    (523.25, 12.60, 0.17, 0.22, 1.10),  # S09 C5 (铺垫高点)
    # S10 落版闭环：13.32 画面释放 -> 13.88 kgbuddy -> 16.28 For the long climb.
    (349.23, 13.34, 0.26, -0.16, 1.60), # F4 (归位)
    (261.63, 13.38, 0.15,  0.18, 1.65), # C4
    (440.00, 13.88, 0.24,  0.12, 1.55), # A4 (kgbuddy)
    (329.63, 16.28, 0.24, -0.14, 1.85), # E4 (For the long climb.)
    (220.00, 16.32, 0.16,  0.18, 1.90), # A3
]
for f, at, g, pan, dec in notes:
    felt_note(f, at, g, pan, dec)

# 4. 极克制的温暖低频模拟脉动（仅在中段 4.60-13.20s 轻轻托起节奏，无高频刺耳滴答）
def soft_pulse(at, g):
    ln = int(SR * 0.45)
    x = np.arange(ln) / SR
    f_sweep = 52.0 + 22.0 * np.exp(-x / 0.04)
    s = np.sin(tau * np.cumsum(f_sweep) / SR) * np.minimum(1.0, x / 0.012) * np.exp(-x / 0.16)
    s = band(s, 36, 180)
    add_stereo(s, at, 0.0, g)

for a in np.arange(4.60, 13.20, 0.56):
    prog = (a - 4.60) / (13.20 - 4.60)
    soft_pulse(a, 0.11 + 0.14 * prog)
# 13.32s 收束处一个深沉柔和的大低音落地
soft_pulse(13.32, 0.30)

# 5. 柔和自然微风与 16mm 复古磁带温暖空气底噪
wind_env = interp([0.0, 0.5, 4.6, 11.8, 13.3, 17.8, 18.52],
                  [0.0, 0.018, 0.012, 0.022, 0.016, 0.014, 0.0])
wL = band(rng.normal(size=N), 140, 880)
wR = band(rng.normal(size=N), 140, 1020)
wL /= (wL.std() + 1e-9)
wR /= (wR.std() + 1e-9)
L += wL * wind_env * (1.0 + 0.25 * np.sin(tau * 0.19 * t))
R += wR * wind_env * (1.0 + 0.25 * np.sin(tau * 0.23 * t + 1.1))

hiss_env = interp([0.0, 0.2, 18.2, 18.52], [0.0, 0.0055, 0.0055, 0.0])
L += band(rng.normal(size=N), 320, 3400) * hiss_env
R += band(rng.normal(size=N), 320, 3400) * hiss_env

# 6. 温暖复古大厅/磁带板式混响
imp_len = int(SR * 1.8)
ix = np.arange(imp_len) / SR
def reverb(sig, seed):
    ir = np.random.default_rng(seed).normal(size=imp_len) * np.exp(-ix / 0.58)
    ir = band(ir, 160, 3200)
    ir /= (np.sqrt((ir ** 2).sum()) + 1e-9)
    m = N + imp_len
    return np.fft.irfft(np.fft.rfft(sig, m) * np.fft.rfft(ir, m), m)[:N]

L = L + reverb(L, 101) * 0.22
R = R + reverb(R, 202) * 0.22

fade = interp([0.0, 0.06, 17.95, 18.52], [0.0, 1.0, 1.0, 0.0])
S = np.stack([L, R], axis=1) * fade[:, None]
S = np.tanh(S * 1.18) / 1.18
S *= (10 ** (-1.8 / 20.0)) / (np.abs(S).max() + 1e-9)

out_wav = os.path.join(ROOT, "制作", "long-climb-score.wav")
with wave.open(out_wav, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((S * 32767).astype("<i2").tobytes())

print("SCORE WRITTEN:", out_wav, f"dur={DUR}s")
