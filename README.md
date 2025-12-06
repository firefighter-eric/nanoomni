# NanoOmni - Whisper 实时语音识别

基于 OpenAI Whisper 的实时语音识别 Gradio 应用。

## 功能特性

- 🎤 **实时录音识别**: 支持浏览器麦克风录音
- 📁 **文件上传识别**: 支持多种音频格式（mp3, wav, m4a 等）
- 🌍 **多语言支持**: 支持中文、英文、日文、韩文等多种语言
- ⏱️ **时间戳显示**: 显示每个分段的时间戳信息
- 🚀 **易于使用**: 简洁的 Web 界面

## 快速开始

### 安装依赖

```bash
uv sync
```

### 运行应用

```bash
uv run python main.py
```

或者使用 uv run:

```bash
uv run main.py
```

应用将在 http://localhost:7860 启动。

## 使用说明

1. **实时录音**
   - 点击"实时录音"标签页
   - 点击麦克风图标开始录音
   - 再次点击停止录音
   - 点击"转录录音"按钮获取结果

2. **上传文件**
   - 点击"上传文件"标签页
   - 上传音频文件
   - 点击"转录文件"按钮获取结果

3. **语言选择**
   - 在下拉菜单中选择语言
   - 或使用"自动检测"让模型自动识别语言

## 模型说明

当前使用 `base` 模型，平衡了速度和准确度。

可用的 Whisper 模型（按精度递增）：
- `tiny`: 最快，精度最低
- `base`: 速度和精度平衡（默认）
- `small`: 更高精度
- `medium`: 高精度
- `large`: 最高精度，速度最慢

修改模型：在 `nanoomni/asr/asr_api.py` 中的 `WhisperASR(model_name="base")` 更改模型名称。

## 项目结构

```
nanoomni/
├── nanoomni/
│   ├── __init__.py
│   └── asr/
│       ├── __init__.py
│       └── asr_api.py      # Whisper ASR 核心实现
├── main.py                 # 应用入口
├── pyproject.toml          # 项目配置
└── README.md
```

## 依赖项

- Python >= 3.11
- openai-whisper
- gradio
- torch
- numpy
- soundfile

## 许可证

请查看 LICENSE 文件。