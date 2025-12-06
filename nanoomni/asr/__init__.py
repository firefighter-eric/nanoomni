"""
ASR (自动语音识别) 模块
"""

from .asr_api import WhisperASR, create_gradio_interface

__all__ = ['WhisperASR', 'create_gradio_interface']
