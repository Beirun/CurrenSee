from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import yolo

app = FastAPI()

@app.post("/image")
async def upload_image(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type")

    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        # validate image
        Image.open(io.BytesIO(data)).verify()

        # reopen for actual use
        img = Image.open(io.BytesIO(data)).convert("RGB")

        result = yolo.calculate_total(img)

        return JSONResponse({
            "file_info": {
                "filename": image.filename,
                "content_type": image.content_type,
                "size_bytes": len(data)
            },
            "response": result
        })
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
