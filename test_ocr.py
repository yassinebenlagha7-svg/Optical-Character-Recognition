from app.pipeline.ocr import OCRPipeline

print("1 - Starting OCR")
ocr = OCRPipeline()
print("2 - OCR initialized")
with open("data/input/test.jpg", "rb") as f:
    image = f.read()
print(f"3 - Image loaded: {len(image)} bytes")
texts = ocr.extract(image)
print("4 - OCR finished")
print(f"Number of texts: {len(texts)}")
print("\nOCR RESULT:")
for item in texts:
    print(
        f"- {item['text']} "
        f"(confidence: {item['confidence']:.3f})"
    )
print("\nEND")