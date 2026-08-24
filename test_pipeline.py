from app.pipeline.document_pipeline import DocumentPipeline

print("Starting full CIN pipeline...")
pipeline = DocumentPipeline()
with open("test_cin.jpg", "rb") as f:
    image_bytes = f.read()
result = pipeline.process(image_bytes)
print("FINAL RESULT")
print(result)