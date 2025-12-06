"""
实时语音识别 (ASR) API，基于 OpenAI Whisper
"""
import whisper
import numpy as np
import gradio as gr
from typing import Optional, Tuple
import torch
import os


class WhisperASR:
    """Whisper ASR 封装类"""
    
    def __init__(self, model_name: str = "base"):
        """
        初始化 Whisper 模型
        
        Args:
            model_name: 模型名称，可选 'tiny', 'base', 'small', 'medium', 'large'
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"正在加载 Whisper {model_name} 模型到 {self.device}...")
        self.model = whisper.load_model(model_name, download_root='data/models', device=self.device)
        print(f"模型已成功加载到 {self.device}")
    
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> dict:
        """
        转录音频文件
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码（如 'zh', 'en'），None 表示自动检测
        
        Returns:
            包含转录结果的字典
        """
        options = {
            'fp16': torch.cuda.is_available()  # 仅在 GPU 上使用 FP16
        }
        if language:
            options['language'] = language
        
        result = self.model.transcribe(audio_path, **options)
        return result
    
    def transcribe_with_timestamps(self, audio_path: str, language: Optional[str] = None) -> str:
        """
        转录音频并返回带时间戳的文本
        
        Args:
            audio_path: 音频文件路径
            language: 语言代码
        
        Returns:
            带时间戳的转录文本
        """
        result = self.transcribe(audio_path, language)
        
        output = f"检测到的语言: {result.get('language', 'unknown')}\n\n"
        output += f"完整文本:\n{result['text']}\n\n"
        output += "分段转录:\n" + "="*50 + "\n"
        
        for segment in result['segments']:
            start = segment['start']
            end = segment['end']
            text = segment['text']
            output += f"[{start:.2f}s - {end:.2f}s] {text}\n"
        
        return output


def create_gradio_interface():
    """创建 Gradio 界面"""
    
    # 初始化 ASR 模型
    asr = WhisperASR(model_name="base")
    
    def process_audio(audio_input, language_choice):
        """
        处理音频输入
        
        Args:
            audio_input: 音频文件路径或 (sample_rate, audio_data) 元组
            language_choice: 用户选择的语言
        
        Returns:
            转录文本
        """
        if audio_input is None:
            return "请先录制或上传音频"
                
        # 验证路径
        if not os.path.exists(audio_input):
            return f"错误: 音频文件路径不存在: {audio_input}"
        
        # 设置语言参数
        lang = None if language_choice == "自动检测" else language_choice
        
        try:
            result = asr.transcribe_with_timestamps(audio_input, language=lang)
            return result
        except Exception as e:
            error_msg = str(e)
            if "ffmpeg" in error_msg.lower():
                return f"转录出错: {error_msg}\n\n请确保 ffmpeg 已安装并重启应用"
            return f"转录出错: {error_msg}"
    
    # 创建界面
    with gr.Blocks(title="Whisper 实时语音识别") as demo:
        gr.Markdown(
            """
            # 🎙️ Whisper 实时语音识别
            
            使用 OpenAI Whisper 模型进行语音识别，支持多种语言
            """
        )
        
        with gr.Row():
            with gr.Column():
                # 语言选择
                language = gr.Dropdown(
                    choices=["自动检测", "zh", "en", "ja", "ko", "fr", "de", "es", "ru"],
                    value="自动检测",
                    label="语言选择"
                )
                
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
            
            with gr.Column():
                output = gr.Textbox(
                    label="转录结果",
                    lines=20,
                    placeholder="转录结果将显示在这里..."
                )
        
        # 绑定事件
        transcribe_mic_btn.click(
            fn=process_audio,
            inputs=[audio_mic, language],
            outputs=output
        )
        
        transcribe_file_btn.click(
            fn=process_audio,
            inputs=[audio_file, language],
            outputs=output
        )
        
        gr.Markdown(
            """
            ### 使用说明
            - **实时录音**: 点击麦克风图标开始录音，再次点击停止，然后点击"转录录音"按钮
            - **上传文件**: 上传音频文件（支持 mp3, wav, m4a 等格式），然后点击"转录文件"按钮
            - **语言选择**: 可以指定语言或使用自动检测
            
            ### 支持的模型
            当前使用: `base` 模型（平衡速度和准确度）
            
            可选模型: tiny < base < small < medium < large（精度递增，速度递减）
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
