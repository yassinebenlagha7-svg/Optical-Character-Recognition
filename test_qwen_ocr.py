import time
import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
print("1 - Loading Qwen...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
processor = AutoProcessor.from_pretrained(
    MODEL_NAME
)
print("Loading model...")
if device == "cuda":
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        max_memory={
            0: "3.5GiB",
            "cpu": "8GiB",
        },
    )
else:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
model.eval()
print("2 - Qwen initialized")
ocr_text = """
igil
17980320
1979
30
"""
prompt = f"""
You are an expert Tunisian identity document extraction system.
The following text was extracted from a Tunisian National Identity Card
using OCR.
OCR TEXT:
{ocr_text}
Extract the useful information.
Return ONLY valid JSON.
Use exactly this structure:
{{
  "document_type": null,
  "cin_number": null,
  "first_name": null,
  "last_name": null,
  "date_of_birth": null,
  "place_of_birth": null,
  "nationality": null,
  "gender": null,
  "expiry_date": null
}}
Rules:
- Do not invent information.
- Do not guess missing information.
- If information is not present, return null.
- Correct obvious OCR errors only when strongly supported.
- Return JSON only.
"""
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": prompt,
            }
        ],
    }
]
text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = processor(
    text=[text],
    padding=True,
    return_tensors="pt",
)
if device == "cuda":
    inputs = {
        key: value.to("cuda")
        if hasattr(value, "to")
        else value
        for key, value in inputs.items()
    }
print("3 - Running Qwen OCR-only...")
start = time.perf_counter()
with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
        use_cache=True,
    )
elapsed = time.perf_counter() - start
generated_ids_trimmed = [
    output_ids[len(input_ids):]
    for input_ids, output_ids
    in zip(
        inputs["input_ids"],
        generated_ids,
    )
]
output = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)[0]
print()
print("QWEN OCR RESULT")
print(output)
print()
print(
    f"Inference time: {elapsed:.2f} seconds"
)
if device == "cuda":
    allocated = (
        torch.cuda.memory_allocated(0)
        / 1024**3
    )
    reserved = (
        torch.cuda.memory_reserved(0)
        / 1024**3
    )
    print(
        f"GPU memory: "
        f"{allocated:.2f} GB allocated / "
        f"{reserved:.2f} GB reserved"
    )