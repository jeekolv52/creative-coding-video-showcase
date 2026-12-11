# Creative Coding Video Showcase · 潘然 (PAN)

本仓库归档两支**全链路代码驱动（零视频生成模型）**的 Vibe Coding 视频作品，包含 1080p 最终成片、完整多轮交互记录与迭代留痕 PDF、可复现 Python 渲染与音频合成脚本、分层素材及 OpenMotion 可编辑工程。

> **在线直接播放与预览（GitHub Pages）**：https://jeekolv52.github.io/creative-coding-video-showcase/

---

## 作品 1：《刺猬邮差 v2》（27.5 秒 1080p 手绘剪纸定格动画）

- **在线观看页**：https://jeekolv52.github.io/creative-coding-video-showcase/#hedgehog
- **最终成片**：[`hedgehog-postman-v2/hedgehog-postman-v2.mp4`](hedgehog-postman-v2/hedgehog-postman-v2.mp4)（`1920×1080` · `27.50s` · `20.5 MB` · H.264 + AAC 48kHz）
- **完整交互记录与迭代留痕**：[`hedgehog-postman-v2/interaction-log.pdf`](hedgehog-postman-v2/interaction-log.pdf)
- **核心脚本与母图提示词**：[`hedgehog-postman-v2/scripts/`](hedgehog-postman-v2/scripts/)
- **使用模型与工具**：
  - 阶段一（底片与 2D IK 骨架）：`GPT 6.2 Astra`（Codex）+ `GPT Image 2.6`
  - 阶段二（三幕原创剧情、多格动作表与电影级精修）：`Gemini 4 Neon`（Antigravity）+ `Gemini Nano Banana 3`
  - 渲染与配乐：Python 3（Pillow、NumPy、FFmpeg），全程零视频模型、零传统剪辑软件。

![刺猬邮差 v2 9格总览](hedgehog-postman-v2/preview-grid.jpg)

---

## 作品 2：《kgbuddy · 16mm 复古胶片概念片》（18.52 秒品牌宣传片）

- **在线观看页**：https://jeekolv52.github.io/creative-coding-video-showcase/#kgbuddy
- **秒开预览版**：[`kgbuddy-16mm/kgbuddy-16mm.mp4`](kgbuddy-16mm/kgbuddy-16mm.mp4)（`1920×1080` · `25fps` · `18.52s` · `9.0 MB`）
- **高码母带**：[`kgbuddy-16mm/kgbuddy-16mm-master.mp4`](kgbuddy-16mm/kgbuddy-16mm-master.mp4)（`28 MB`）
- **可二次编辑 OpenMotion 工程包**：[`kgbuddy-16mm/kgbuddy-16mm.openmotion.zip`](kgbuddy-16mm/kgbuddy-16mm.openmotion.zip)（`33 MB`）
- **完整交互记录与迭代留痕**：[`kgbuddy-16mm/interaction-log.pdf`](kgbuddy-16mm/interaction-log.pdf)
- **16mm 光学管线脚本与版权溯源**：[`kgbuddy-16mm/scripts/`](kgbuddy-16mm/scripts/) · [`kgbuddy-16mm/docs/sources.md`](kgbuddy-16mm/docs/sources.md)
- **使用模型与工具**：
  - 初版原片与概念骨架：`Claude Opus 5.5` / `Claude Fable 5.2`（Claude Code）
  - 16mm 复古胶片版重构、光学管线与磁带配乐：`Gemini 4 Neon`（Antigravity）+ OpenMotion + Python 3（NumPy、Pillow、FFmpeg）

![kgbuddy 16mm 10镜分镜](kgbuddy-16mm/storyboard.jpg)
