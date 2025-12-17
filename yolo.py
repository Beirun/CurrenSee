from ultralytics import YOLO
import re
import numpy as np
from PIL import Image

MODEL_PATH = "models/best.pt"

def calculate_total(image_file):
    """
    image_file: PIL.Image.Image or PIL.ImageFile.ImageFile
    """

    model = YOLO(MODEL_PATH)

    # Ensure RGB and convert to numpy array
    if not isinstance(image_file, Image.Image):
        raise TypeError("image_file must be a PIL Image")

    img = image_file.convert("RGB")
    img_np = np.array(img)

    results = model.predict(img_np, conf=0.25)

    total_pesos = 0.0
    breakdown = []

    result = results[0]

    for box in result.boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]

        numbers = re.findall(r"\d+", label)
        if not numbers:
            continue

        value = int(numbers[0])

        if "ce" in label.lower() or "cent" in label.lower():
            value /= 100.0

        total_pesos += value
        breakdown.append(f"{label} (+{value})")

    result.save("images/output/output_result.jpg")

    return {
        "items": breakdown,
        "total": round(total_pesos, 2),
    }
