# -*- coding: utf-8 -*-
"""
实时语音识别 (ASR) API，基于 OpenAI Whisper (Transformers)
"""
import sys
import os
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import gradio as gr


class WhisperASR:
    """Whisper ASR 封装类（使用 Transformers）"""
    
    def __init__(self, model_id: str = "data/models/openai/whisper-large-v3-turbo"):
        """
        初始化 Whisper 模型
        
        Args:
            model_id: 模型路径或 HuggingFace 模型 ID
        """
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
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
        output = ''
        
        # 如果有详细的时间戳信息
        if "chunks" in result and result["chunks"]:
            output += "分段转录:\n" + "="*50 + "\n"
            for chunk in result["chunks"]:
                timestamp = chunk['timestamp']
                text = chunk['text']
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
                        sources=["microphone"],
                        type="filepath",
                        label="点击录音"
                    )
                    transcribe_mic_btn = gr.Button("转录录音", variant="primary")
                
                with gr.Tab("📁 上传文件"):
                    audio_file = gr.Audio(
                        sources=["upload"],
                        type="filepath",
                        label="上传音频文件"
                    )
                    transcribe_file_btn = gr.Button("转录文件", variant="primary")
            
            with gr.Column(scale=2):
                output = gr.Textbox(
                    label="转录结果",
                    lines=20,
                    placeholder="转录结果将显示在这里..."
                )
        
        # 绑定事件
        transcribe_mic_btn.click(
            fn=process_audio,
            inputs=[audio_mic],
            outputs=output
        )
        
        transcribe_file_btn.click(
            fn=process_audio,
            inputs=[audio_file],
            outputs=output
        )
        
        gr.Markdown(
            """
            ### 使用说明
            - **实时录音**: 点击麦克风图标开始录音，再次点击停止，然后点击"转录录音"按钮
            - **上传文件**: 上传音频文件（支持 mp3, wav, m4a 等格式），然后点击"转录文件"按钮
            
            ### 当前模型
            使用 `whisper-large-v3-turbo` 模型（高精度且速度优化）
            """
        )
    
    return demo


if __name__ == "__main__":
    # 创建并启动 Gradio 应用
    demo = create_gradio_interface()
    demo.launch(
        server_name="127.0.0.1",
        server_port=8080,
        share=False
    )
