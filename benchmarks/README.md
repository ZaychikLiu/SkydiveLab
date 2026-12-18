# ScreenSpot-v2 单步定位

在 [OS-Copilot 的固定版本](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) 上测量一个问题。给出完整截图和自然语言指令，冻结的 [SigLIP](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) 能否将一个预测点落入目标框？原始 ScreenSpot 任务见 [Cheng 等，2024-01-17](https://arxiv.org/abs/2401.10935)。

## 运行

将 `benchmarks/screenspot.py` 和上级目录的 `tpu_model.py` 一起放入作业包。下列命令在已调度、预装 JAX 和 NumPy 的单主机 TPU 作业内运行。从 SkydiveLab 目录启动，采用本地缓存。首次运行需下载约 1.33 GB 公开数据和 813 MB 公开权重，已有的同版本 SigLIP 可直接复用。

```bash
python3 -m pip install --target /tmp/skydive-deps --no-deps \
    pillow==11.3.0 safetensors==0.6.2 tokenizers==0.22.2
export PYTHONPATH="/tmp/skydive-deps:${PYTHONPATH:-}"
python3 -B benchmarks/screenspot.py --cache /tmp/skydive-siglip \
    --per-group 8 --seed 1218 > screenspot-sample.json
```

将 `--per-group` 设为 0 可评估全量。加 `--data-only` 只校验数据和解码所选截图，不加载模型，也不输出得分。脚本按提交与 SHA-256 锁定下载文件，读取 ZIP 内的图像，不释放归档中的文件。

## 分母与输入边界

| 平台 | 文本 | 图标 | 指令数 |
| --- | ---: | ---: | ---: |
| 桌面 | 194 | 140 | 334 |
| 移动 | 290 | 211 | 501 |
| 网页 | 234 | 203 | 437 |
| 合计 | 718 | 554 | 1272 |

全量有 730 张不同截图。同一截图可对应多条独立指令，每条均进入分母。按平台和类型分六组，组内按 `SHA256(seed/domain:index)` 排序，index 为对应 JSON 数组下标，从 0 开始。默认种子 1218，每组取前八条，得到 48 条指令和 44 张截图。该子集的组别比例与全量不同。不要将其写为全量分数。丢失输出、数据损坏或运算异常会中止整次评估，禁止跳过样本。

预测函数仅接收截图像素和指令。每张图生成固定 16×16 网格，各格取整数中心点，裁剪边长为长边的 1.6/16，超出图像时向内平移。SigLIP 逐图文对评分，取最高分对应的网格中心点。所有位置由截图尺寸生成。模型看不到真值框、元素类型、数据源、文件名和 DOM。批处理只复用同一图像的视觉计算，文本间没有联合选择。目标框仅用于评分，按原图像素 `[x, y, w, h]` 计算，边界采用闭区间。

- `overall.n` 是指令条数，`hit` 是单次点中条数，`accuracy = hit / n`。各组另报相同统计。
- `generic_hit` 使用固定提示词 `a user interface element`，`center_hit` 总选屏幕中心，`random_grid_expected` 是从网格均匀随机选点时的期望命中总数。
- `grid_covered` 是至少有一个候选点落入真值框的条数。它仅用于诊断几何限制，不能计作模型得分。
- `elapsed_s` 包含截图解码、裁剪、编译、推理、回传和评分，排除权重加载与数据下载。此批处理时间不能推导实时闭环反应延迟。

## 交互测试的边界

ScreenSpot-v2 没有动作执行和页面演变，也没有缺失目标拒答测试。完整工作流可另测 [OSWorld 2.0](https://osworld-v2.xlang.ai/) 的动态环境与流式交互任务。测试实时性时，[Realtime-Bench，2026-10-15](https://arxiv.org/abs/2610.22155) 将实际时钟、暂停和按 token 推进的环境分开，[LiveWorldBench，2026-12-05](https://arxiv.org/abs/2612.08593) 用统一时钟记录观察、动作和环境事件，并以任务专用验证器验收。这里的定位脚本不执行这些交互测试。

## 冻结预测的局部修正

从项目根目录运行 `python benchmarks/refine.py --cache /tmp/screenspot-data`。输入只用已保存的坐标和对应截图。局部权重来自亮度梯度，抑制长直分隔线后以递减带宽迭代求中心。模型无须重跑。真值只参与评分。首次全量结果已知后设计的后处理属于探索性结果，仍需独立数据验证。

[同样本对照](../results/screenspot-refine.json)中，冻结模型原先命中 385/1,272，修正后 529/1,272。新增命中 162，丢失 18。六个分组均有净提升。此次处理只读取原始落点和公开截图，分组、目标框与成功标志不输入修正函数。

## OSWorld 2.1 release checks

[OpenAI](https://openai.com/index/meet-skydive/) reports whole-task time on OSWorld 2.1. Our browser response times, IDLE edits and ScreenSpot localization scores do not measure that quantity. No official OSWorld score is claimed.

Use the [upstream release instructions](https://github.com/xlang-ai/OSWorld-V2/tree/osworld-v2.1) for the matching virtual machine, websites, task classes and assets. The [release manifest](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/benchmark_releases/osworld-v2.1.json) identifies a regenerated task hash list in the code repository. We check its digest and all 108 entries. Public browser assets alone cannot replace the gated task assets.

Run from the repository root with Python 3.10 or newer.

```sh
python -m pip install huggingface_hub==2.7.0
python benchmarks/osworld_release.py
python benchmarks/osworld_release.py --tasks /path/to/evaluation_examples/task_class
```

The first command after installation checks the pinned GitHub manifest and task index, four dataset revisions and Hub access. The optional directory check also rejects missing, extra, symlinked or modified task files without importing them. A null local count means no directory was checked. Exit code 2 indicates missing Hub access. A passing check does not verify the installed VM, website deployments, complete asset bytes or evaluator isolation. Keep task files, credentials and reference assets outside this repository and outside the agent context.
