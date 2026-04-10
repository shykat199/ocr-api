from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import cv2
import numpy as np
import pytesseract
import re
import uuid
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ==============================
# 🔢 Digit Normalization
# ==============================
def bengali_to_english(text: str) -> str:
    return text.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))


def fix_common_mistakes(text: str) -> str:
    corrections = {
        "O": "0", "o": "0",
        "I": "1", "l": "1", "|": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6",
        "q": "9",
    }
    for k, v in corrections.items():
        text = text.replace(k, v)
    return text


# ==============================
# 🎯 Domain-specific correction
# ==============================
def fix_leading_digit(extracted: str) -> str:
    # Fix known OCR confusion: ৬ → ১
    if len(extracted) == 6 and extracted.startswith("1"):
        return "6" + extracted[1:]
    return extracted


# ==============================
# 🧼 Image Preprocessing
# ==============================
def preprocess(image_path: str):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Invalid image")

    h, w = img.shape[:2]

    # Crop center region (plate area assumption)
    img = img[int(h * 0.45):int(h * 0.75), int(w * 0.25):int(w * 0.75)]

    # Resize for OCR clarity
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise reduction
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # Contrast enhancement
    gray = cv2.convertScaleAbs(gray, alpha=2.5, beta=-80)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 2
    )

    # Break merged digits
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    # Sharpen
    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    thresh = cv2.filter2D(thresh, -1, sharpen_kernel)

    # Invert (important for Tesseract)
    thresh = cv2.bitwise_not(thresh)

    return thresh


# ==============================
# 🔍 OCR Core Logic
# ==============================
def run_ocr(processed_img):
    config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789০১২৩৪৫৬৭৮৯'

    text1 = pytesseract.image_to_string(
        processed_img,
        lang="eng+ben",
        config=config
    )

    text2 = pytesseract.image_to_string(
        cv2.bitwise_not(processed_img),
        lang="eng+ben",
        config=config
    )

    return text1 + " " + text2


def extract_digits(text: str) -> str:
    text = fix_common_mistakes(text)
    text = bengali_to_english(text)

    digits = re.findall(r'\d', text)
    return "".join(digits)


# ==============================
# 🌐 API Endpoint
# ==============================
@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, file_id + ".jpg")

    try:
        # Save file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Preprocess
        processed = preprocess(file_path)

        # OCR
        raw_text = run_ocr(processed)

        # Extract digits
        extracted = extract_digits(raw_text)

        # Validation
        if len(extracted) < 5:
            raise HTTPException(status_code=422, detail="Low OCR confidence")

        # Normalize to 6 digits
        extracted = extracted[:6]

        # Fix domain issue
        extracted = fix_leading_digit(extracted)

        return {
            "success": True,
            "digits": extracted
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)