"""
NanoOmni - Whisper 实时语音识别应用入口
"""

from nanoomni.asr import create_gradio_interface


def main():
    """启动 Gradio 应用"""
    print("启动 Whisper 实时语音识别应用...")
    demo = create_gradio_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()
