import re  
import time

from app.pipeline.ocr import OCRPipeline
from app.pipeline.qwen import QwenPipeline
from app.pipeline.validator import DocumentValidator


class DocumentPipeline:
    def __init__(self):
        print("Initializing Document Pipeline...")
        self.ocr = OCRPipeline()
        self.qwen = QwenPipeline()
        self.validator = DocumentValidator()
        print("Document Pipeline initialized")
    def _ocr_is_sufficient(self, ocr_texts):
        """
        Decide whether OCR alone is sufficient.
        We do NOT rely only on the average confidence.
        We also check whether enough useful information was detected.
        """
        if not ocr_texts:
            return False, 0.0
        reliable = [
            item
            for item in ocr_texts
            if item.get("confidence", 0) >= 0.80
            and item.get("text","").strip()
        ]
        if not reliable:
            return False, 0.0
        # Average confidence
        score = sum(
            item["confidence"]
            for item in reliable
        ) / len(reliable)
        # Combine OCR text
        text = " ".join(
            item.get("text", "")
            for item in reliable
        )
        # Check for 8-digit CIN
        has_cin = any(
            len(
                "".join(
                    c
                    for c in item.get("text", "")
                    if c.isdigit()
                )
            ) == 8
            for item in reliable
        )
        # Check for year
        has_year = any(
            re.search(r"(19/20)\d{2}",
              item.get("text","")
            )
            for item in reliable
        )
        # Check for alphabetic text
        has_text = any(
            any(
                c.isalpha()
                for c in item.get("text", "")
            )
            for item in reliable
        )
        # OCR is considered sufficient only if
        # enough information was detected.
        sufficient = (
            score >= 0.90
            and has_cin
            and has_year
            and has_text
            and len(reliable) >= 4
        )
        return sufficient, score
    def process(self, image_bytes: bytes):
        total_start = time.perf_counter()
        print("STEP 1 - OCR")
        ocr_start = time.perf_counter()
        ocr_texts = self.ocr.extract(image_bytes)
        ocr_time = (
            time.perf_counter()
            - ocr_start
        )
        print(
            f"OCR time: {ocr_time:.3f}s"
        )
        print("\nOCR TEXT:")
        for item in ocr_texts:
            print("-", item)
        ocr_sufficient, ocr_score = (
            self._ocr_is_sufficient(
                ocr_texts
            )
        )
        print("\nOCR RELIABILITY")
        print(
            f"Score: {ocr_score:.3f}"
        )
        if ocr_sufficient:
            print("OCR RELIABLE")
            print("QWEN NOT REQUIRED")
            qwen_result = {
                "document_type": None,
                "cin_number": None,
                "first_name": None,
                "last_name": None,
                "date_of_birth": None,
                "place_of_birth": None,
                "nationality": None,
                "gender": None,
                "expiry_date": None,
            }
            qwen_time = 0.0
            source = "ocr"
        else:
            print("OCR INSUFFICIENT")
            print("QWEN REQUIRED")
            qwen_start = time.perf_counter()
            qwen_result = self.qwen.extract(
                image_bytes
            )
            qwen_time = (
                time.perf_counter()
                - qwen_start
            )
            source = "qwen"
            print(
                f"Qwen time: {qwen_time:.3f}s"
            )
        validation = self.validator.validate(
            qwen_result
        )
        total_time = (
            time.perf_counter()
            - total_start
        )
        print("\nPIPELINE FINISHED")
        print(
            f"OCR time:       {ocr_time:.3f}s"
        )
        print(
            f"OCR score:      {ocr_score:.3f}"
        )
        print(
            f"Qwen time:      {qwen_time:.3f}s"
        )
        print(
            f"Total time:     {total_time:.3f}s"
        )
        print(
            f"Source:         {source.upper()}"
        )
        return {
            "data": validation["data"],
            "valid": validation["valid"],
            "errors": validation["errors"],
            "ocr_text": ocr_texts,
            "source": source,
            "ocr_score": round(
                ocr_score,
                3
            ),
            "performance": {
                "ocr_time": round(
                    ocr_time,
                    3
                ),
                "qwen_time": round(
                    qwen_time,
                    3
                ),
                "total_time": round(
                    total_time,
                    3
                ),
            },
        }