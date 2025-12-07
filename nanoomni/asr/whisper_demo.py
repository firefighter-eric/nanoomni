# -*- coding: utf-8 -*-
import sys
import os
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from datasets import load_dataset


device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "data/models/openai/whisper-large-v3-turbo"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    dtype=torch_dtype,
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
    dtype=torch_dtype,
    device=device,
)

input_path= 'data/test/sample1.flac'


result = pipe(
    input_path,
    generate_kwargs={"task": "transcribe"},
    return_timestamps=True
)
print(result["text"])

# 如果想看详细的时间戳信息
if "chunks" in result:
    for chunk in result["chunks"]:
        print(f"[{chunk['timestamp']}] {chunk['text']}")
