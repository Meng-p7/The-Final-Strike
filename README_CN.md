<p align="right">
  <a href="README.md"><img src="https://img.shields.io/badge/English-切换-blue" alt="English"></a>
  <img src="https://img.shields.io/badge/中文-当前-red" alt="中文">
</p>

# The Final Strike（最后一击）

一个隔离的 MuJoCo 物理推理基准：智能体在红线后方进行 3 次试探性推击，推断隐藏的冰面摩擦，然后只做一次冰壶投递。

本题是为 [http://agentfrontierlab.org/agents-physical-gaokao/](http://agentfrontierlab.org/agents-physical-gaokao/) 投稿的基准问题，通过评审后将合并进官方仓库。

![cover.gif](cover.gif)

## 任务

一台固定底座的 `i2rt_yam` 机械臂，用浅 U 形槽推杆完成「推—放」击球。智能体有 **3 次练习推击**和 **1 次最终推击**。隐藏物理参数随 seed 变化。

- 目标中心：`(1.65, 0.0)` m；通过半径：`0.08` m。
- 红线：`x = 0.0` m。机械臂或推杆前端越过红线即判犯规。
- 智能体接口：只能用 `env/curling_cli.py`。
- 物理与评分：完全隔离在 `verifier/` 中。

## 环境安装

```bash
sudo apt update && sudo apt install -y ffmpeg
uv sync
```

`ffmpeg` 只用于 MP4 编码；Python 评测端不额外安装依赖。

## 本地校准

```bash
uv run python run_calibration.py
```

该命令会在五个 seed 上运行参考解法（oracle）和两个反例，然后写入 `results/check-report.json`。基准封面图是仓库根目录的 `cover.gif`。

## 运行模型试跑

`run_trials.py` 只依赖 Python 标准库，同时支持 OpenAI 兼容的 Chat Completions API 和 Anthropic 原生 Messages API。先设置对应服务商的 API Key 环境变量（OpenAI 兼容服务商用 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`，Anthropic 用 `ANTHROPIC_API_KEY`），然后运行：

```bash
export DEEPSEEK_API_KEY="..."
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --api-key "$DEEPSEEK_API_KEY" \
  --seeds 10 11 12 \
  --video-dir results/videos
```

不同服务商之间只需要改 `--base-url` 和 `--api-format`：

| 服务商 | `--base-url` | `--api-format` |
| :--- | :--- | :--- |
| DeepSeek | `https://api.deepseek.com` | `openai`（默认） |
| OpenAI | `https://api.openai.com/v1` | `openai` |
| OpenAI 兼容中转站 | `https://<relay-host>/v1` | `openai` |
| Anthropic | `https://api.anthropic.com/v1` | `anthropic` |

`--api-format` 默认是 `openai`；当 `--base-url` 指向 `api.anthropic.com` 时会自动识别为 `anthropic`；`--base-url` 末尾多余的 `/` 会被自动去掉。OpenAI 兼容服务商使用 `POST /chat/completions` 和 Bearer 认证；Anthropic 使用 `POST /messages`，请求头带 `x-api-key` 和 `anthropic-version`。如果省略 `--api-key`，脚本会先读取所选服务商的环境变量，再回退到 `OPENAI_API_KEY`。

### 实时可视化窗口（可选）

加 `--viewer` 后，每次推击仿真时会打开一个 MuJoCo 窗口，方便在 API 试跑过程中直接看机械臂和冰壶的动作：

```bash
uv run python run_trials.py \
  --api-format openai \
  --model deepseek-flash \
  --base-url https://api.deepseek.com \
  --seeds 10 11 12 \
  --viewer
```

每次推击会开一个窗口，按接近真实速度播放，推击结束后自动关闭。它需要图形桌面环境（X11 / Wayland）；在无图形界面的机器上窗口会被静默跳过，试跑照常进行，视频录制不受影响。

### 自动录制视频

任何进入仿真器的练习推击或最终推击都会被录制，无论结果通过还是失败。如果一次试跑在任何推击完成前就结束了（例如 API 报错、超时、动作非法或轮数用尽），脚本会尝试录制一段静止的兜底视频。

`results/summary.json` 中每个 seed 的 `videos` 字段记录了生成的视频路径。如果系统里没有 `ffmpeg`，或者录制失败，这次试跑不会被判为通过。
