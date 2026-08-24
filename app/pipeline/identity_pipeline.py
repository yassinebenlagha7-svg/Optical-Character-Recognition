import time

from app.pipeline.ocr import OCRPipeline
from app.pipeline.qwen import QwenPipeline


class IdentityPipeline:

    def __init__(self):
        print("Initializing Identity Pipeline...")
        self.ocr = OCRPipeline()
        self.qwen = QwenPipeline()
        print("Identity Pipeline ready")
    def process(self, image_bytes: bytes):
        total_start = time.perf_counter()
        # 1. OCR
        ocr_start = time.perf_counter()
        ocr_texts = self.ocr.extract(image_bytes)
        ocr_time = time.perf_counter() - ocr_start
        print(f"OCR time: {ocr_time:.2f}s")
        print(f"OCR texts: {ocr_texts}")
        # 2. Qwen
        qwen_start = time.perf_counter()
        result = self.qwen.extract(
            image_bytes=image_bytes,
            ocr_texts=ocr_texts
        )
        qwen_time = time.perf_counter() - qwen_start
        total_time = time.perf_counter() - total_start
        print(f"Qwen time: {qwen_time:.2f}s")
        print(f"Total time: {total_time:.2f}s")
        return {
            "data": result,
            "ocr_texts": ocr_texts,
            "performance": {
                "ocr_time": round(ocr_time, 3),
                "qwen_time": round(qwen_time, 3),
                "total_time": round(total_time, 3)
            }
        }