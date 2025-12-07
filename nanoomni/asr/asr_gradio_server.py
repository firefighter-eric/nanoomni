"""
实时语音识别 (ASR) API，基于 OpenAI Whisper (Transformers)
"""

import os
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import gradio as gr


def get_device_and_dtype():
    """
    获取最佳设备和数据类型
    优先级: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        return "cuda:0", torch.float16
    elif torch.backends.mps.is_available():
        # MPS 对 float16 支持有限，使用 float32 更稳定
        return "mps", torch.float32
    else:
        return "cpu", torch.float32


class WhisperASR:
    """Whisper ASR 封装类（使用 Transformers）"""

    def __init__(self, model_id: str = "data/models/openai/whisper-large-v3-turbo"):
        """
        初始化 Whisper 模型

        Args:
            model_id: 模型路径或 HuggingFace 模型 ID
        """
        self.device, self.dtype = get_device_and_dtype()

        print(f"正在加载 Whisper 模型从 {model_id}...")
        print(f"设备: {self.device}, 数据类型: {self.dtype}")

        # 加载模型
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        print("模型加载完成")

        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(model_id)

        # 创建 pipeline
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            dtype=self.dtype,
            device=self.device,
        )
        print("ASR Pipeline 初始化完成")

    def transcribe(self, audio_path: str) -> str:
        """
        转录音频并返回文本

        Args:
            audio_path: 音频文件路径

        Returns:
            转录文本
        """
        result = self.pipe(audio_path)
        return result["text"]

    def transcribe_with_timestamps(self, audio_path: str) -> str:
        """
        转录音频并返回带时间戳的文本

        Args:
            audio_path: 音频文件路径

        Returns:
            带时间戳的转录文本
        """
        result = self.pipe(audio_path, return_timestamps=True)

        # output = f"完整文本:\n{result['text']}\n\n"
        output = ""

        # 如果有详细的时间戳信息
        if "chunks" in result and result["chunks"]:
            output += "分段转录:\n" + "=" * 50 + "\n"
            for chunk in result["chunks"]:
                timestamp = chunk["timestamp"]
                text = chunk["text"]
                if isinstance(timestamp, tuple) and len(timestamp) == 2:
                    start, end = timestamp
                    if start is not None and end is not None:
                        output += f"[{start:.2f}s - {end:.2f}s] {text}\n"
                    elif start is not None:
                        output += f"[{start:.2f}s - ] {text}\n"
                    else:
                        output += f"{text}\n"
                else:
                    output += f"[{timestamp}] {text}\n"

        return output


def create_gradio_interface():
    """创建 Gradio 界面"""

    # 初始化 ASR 模型
    asr = WhisperASR(model_id="data/models/openai/whisper-large-v3-turbo")

    def process_audio(audio_input):
        """
        处理音频输入

        Args:
            audio_input: 音频文件路径

        Returns:
            转录文本
        """
        if audio_input is None:
            return "Please record or upload audio first"

        # 验证路径
        if not os.path.exists(audio_input):
            return f"Error: Audio file path does not exist: {audio_input}"

        try:
            result = asr.transcribe_with_timestamps(audio_input)
            return result
        except Exception as e:
            error_msg = str(e)
            return f"Error: {error_msg}"

    def process_streaming_audio(audio_stream, state):
        """
        处理流式音频输入（实时 ASR）

        Args:
            audio_stream: 音频流数据 (sample_rate, audio_data)
            state: 累积的转录状态

        Returns:
            (更新后的状态, 转录文本)
        """
        if audio_stream is None:
            return state, state or "等待语音输入..."

        sample_rate, audio_data = audio_stream

        # 确保音频数据是正确的格式
        if audio_data is None or len(audio_data) == 0:
            return state, state or "等待语音输入..."

        # 将音频数据转换为 float32 并归一化
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        elif audio_data.dtype == np.int32:
            audio_data = audio_data.astype(np.float32) / 2147483648.0

        # 如果是立体声，转换为单声道
        if len(audio_data.shape) > 1:
            audio_data = audio_data.mean(axis=1)

        try:
            # 使用 pipeline 直接处理音频数据
            result = asr.pipe(
                {"raw": audio_data, "sampling_rate": sample_rate},
                return_timestamps=False,
            )
            transcribed_text = result["text"].strip()

            if transcribed_text:
                # 累积转录结果
                if state:
                    new_state = state + " " + transcribed_text
                else:
                    new_state = transcribed_text
                return new_state, new_state
            else:
                return state, state or "等待语音输入..."

        except Exception as e:
            error_msg = f"识别错误: {str(e)}"
            return state, error_msg

    def clear_streaming_state():
        """清除流式识别状态"""
        return "", "等待语音输入..."

    # 创建界面
    with gr.Blocks(title="Whisper Real-time Speech Recognition") as demo:
        gr.Markdown(
            """
            # 🎙️ Whisper Real-time Speech Recognition
            
            Using OpenAI Whisper Large V3 Turbo model for speech recognition
            """
        )

        with gr.Row():
            with gr.Column():
                # 音频输入选项卡
                with gr.Tab("🎤 实时录音"):
                    audio_mic = gr.Audio(
                        sources=["microphone"], type="filepath", label="点击录音"
                    )
                    transcribe_mic_btn = gr.Button("转录录音", variant="primary")

                with gr.Tab("📁 上传文件"):
                    audio_file = gr.Audio(
                        sources=["upload"], type="filepath", label="上传音频文件"
                    )
                    transcribe_file_btn = gr.Button("转录文件", variant="primary")

                with gr.Tab("🔴 实时识别"):
                    gr.Markdown("**边说边识别** - 开始说话即可实时看到识别结果")
                    audio_streaming = gr.Audio(
                        sources=["microphone"],
                        type="numpy",
                        label="点击开始实时识别",
                        streaming=True,
                    )
                    streaming_state = gr.State("")
                    clear_btn = gr.Button("清除结果", variant="secondary")

            with gr.Column(scale=2):
                output = gr.Textbox(
                    label="转录结果", lines=20, placeholder="转录结果将显示在这里..."
                )

        # 绑定事件
        transcribe_mic_btn.click(fn=process_audio, inputs=[audio_mic], outputs=output)

        transcribe_file_btn.click(fn=process_audio, inputs=[audio_file], outputs=output)

        # 绑定实时识别事件
        audio_streaming.stream(
            fn=process_streaming_audio,
            inputs=[audio_streaming, streaming_state],
            outputs=[streaming_state, output],
        )

        clear_btn.click(
            fn=clear_streaming_state, inputs=[], outputs=[streaming_state, output]
        )

        gr.Markdown(
            """
            ### 使用说明
            - **实时录音**: 点击麦克风图标开始录音，再次点击停止，然后点击"转录录音"按钮
            - **上传文件**: 上传音频文件（支持 mp3, wav, m4a 等格式），然后点击"转录文件"按钮
            - **实时识别**: 点击麦克风开始说话，识别结果会实时显示（边说边识别）
            
            ### 当前模型
            使用 `whisper-large-v3-turbo` 模型（高精度且速度优化）
            """
        )

    return demo


if __name__ == "__main__":
    # 创建并启动 Gradio 应用
    demo = create_gradio_interface()
    demo.launch(server_name="127.0.0.1", server_port=8080, share=False)
