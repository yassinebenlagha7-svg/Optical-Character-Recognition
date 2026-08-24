from app.pipeline.qwen import QwenPipeline
import time



print("1 - Starting Qwen")
qwen = QwenPipeline()
print("2 - Qwen initialized")
with open("data/input/test.jpg", "rb") as f:
    image = f.read()
print(f"3 - Image loaded: {len(image)} bytes")
result = qwen.extract(image)
print("\nQWEN RESULT:")
print(result)
print("\nEND")
start = time.perf_counter()
result = qwen.extract(image)
elapsed = time.perf_counter() - start
print(f"Qwen inference time: {elapsed:.2f}s")