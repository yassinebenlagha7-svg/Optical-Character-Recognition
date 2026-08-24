from fastapi import FastAPI, UploadFile, File, HTTPException
from app.pipeline.document_pipeline import DocumentPipeline

app = FastAPI(
    title="Tunisian CIN AI",
    version="1.0.0"
)
pipeline = None
@app.on_event("startup")
def startup():
    global pipeline
    print("Loading CIN AI pipeline...")
    pipeline = DocumentPipeline()
    print("CIN AI pipeline ready")
@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "Tunisian CIN AI"
    }
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "pipeline_loaded": pipeline is not None
    }
@app.post("/extract")
async def extract_cin(file: UploadFile = File(...)):
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized"
        )
    if not file.content_type:
        raise HTTPException(
            status_code=400,
            detail="Invalid file"
        )
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Only image files are accepted"
        )
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty image"
        )
    try:
        result = pipeline.process(image_bytes)
        return {
            "success": True,
            "result": result
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )