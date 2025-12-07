import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from datasets import load_dataset, config

# 使用 soundfile 作为音频解码后端，避免 torchcodec 的 FFmpeg 版本兼容问题
config.AUDIO_DECODER = "soundfile"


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


device, dtype = get_device_and_dtype()
print(f"使用设备: {device}, 数据类型: {dtype}")

model_id = "data/models/openai/whisper-large-v3-turbo"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    dtype=dtype,
    low_cpu_mem_usage=True,
)
model.to(device)
print("Model loaded")

processor = AutoProcessor.from_pretrained(model_id)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    dtype=dtype,
    device=device,
)

dataset = load_dataset("distil-whisper/librispeech_long", "clean", split="validation")
sample = dataset[0]["audio"]

result = pipe(sample, generate_kwargs={"task": "transcribe"}, return_timestamps=True)
print(result["text"])

# 如果想看详细的时间戳信息
if "chunks" in result:
    for chunk in result["chunks"]:
        print(f"[{chunk['timestamp']}] {chunk['text']}")
