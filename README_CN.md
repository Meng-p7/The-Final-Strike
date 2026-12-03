<p align="right">
  <a href="README.md"><img src="https://img.shields.io/badge/English-切换-blue" alt="English"></a>
  <img src="https://img.shields.io/badge/中文-当前-red" alt="中文">
</p>

# The Final Strike（最后一击）

一个隔离的具身物理推理基准：智能体在红线后方进行 3 次试探性推击，推断隐藏的冰面摩擦，然后只做一次冰壶投递。

v2 分支已迁移到 **OpenUSD + Isaac Lab 3.0 + Newton/MuJoCo Warp**。默认运行路径不依赖 Kit；独立版 MuJoCo 仅保留在 `sim-audit/` 中用于跨仿真器审计。

![cover.gif](cover.gif)

## 任务

一台固定底座的 `i2rt_yam` 机械臂，用浅 U 形槽推杆完成「推—放」击球。智能体有 **3 次练习推击**和 **1 次最终推击**。隐藏物理参数随 seed 变化。

- 目标中心：`(1.65, 0.0)` m；通过半径：`0.08` m。
- 红线：`x = 0.0` m。机械臂或推杆前端越过红线即判犯规。
- 智能体接口：只能用 `env/curling_cli.py`。
- 物理与评分：完全隔离在 `verifier/` 中。

## v2 技术栈

| 组件 | 版本 |
| --- | --- |
| Isaac Lab | `3.0.0` |
| Newton | `1.6.1` |
| Warp | `1.17.0` |
| MuJoCo Warp | `3.12.0` |
| MuJoCo USD 转换器 | `0.6.0` |
| Python | `3.12` |

版本组合遵循 Isaac Lab 3.0.0 GA 官方清单，没有混用更新的 Newton 或 MuJoCo Warp。

运行时使用的标准资产位于 [`assets/usd/the_final_strike`](assets/usd/the_final_strike)。[`assets/source`](assets/source) 中的 MJCF/STL 仅用于可复现地重新生成 USD。

## 环境安装

推荐使用 Ubuntu 22.04 + NVIDIA GPU 运行默认 CUDA 路径：

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync --frozen
```

`ffmpeg` 只用于 MP4 编码。修改源几何后，可重新生成标准 USD 资产：

```bash
uv sync --frozen --extra assets
uv run python tools/build_usd_assets.py
```

## 时钟与渲染模式

`paused` 是默认的确定性模式：只有执行推击命令时物理才前进。

`realtime` 会在每次推击期间按单调墙钟 pacing 同一个 Newton 步进循环：

```bash
uv run python env/curling_cli.py init \
  --seed 42 --session-dir /tmp/tfs-session \
  --clock realtime --renderer warp_gl --device cuda:0
```

渲染与物理解耦：

- `warp_gl`：用于闭环控制和 RL 的轻量 Newton OpenGL；
- `warp_camera`：Newton Warp 相机渲染；
- `ovrtx`：可选的无 Kit OVRTX 照片级渲染；
- `none`：无画面输出的 headless 物理。

## 本地校准

```bash
uv run python run_calibration.py --device cuda:0
```

该命令会在五个 seed 上运行参考解和两个反例，写入 `results/check-report.json`，并生成 `results/cover.png`。

仅物理回归探针可在 CPU 上运行，不需要 Isaac Lab：

```bash
uv run python -m verifier.probes --device cpu
```

## 运行模型试跑

`run_trials.py` 支持 OpenAI 兼容的 Chat Completions API 和 Anthropic 原生 Messages API。先设置 API Key，然后运行：

```bash
export DEEPSEEK_API_KEY="..."
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --seeds 10 11 12 \
  --video-dir results/videos
```

加 `--viewer` 可在每次推击时启用 Newton GL 可视化。视频使用所选渲染器生成；如果要求的视频录制失败，本次试跑不会判为通过。

## 验证

Windows/Ubuntu/CUDA 验证矩阵见 [`docs/validation.md`](docs/validation.md)，迁移架构见 [`docs/v2-architecture.md`](docs/v2-architecture.md)。
