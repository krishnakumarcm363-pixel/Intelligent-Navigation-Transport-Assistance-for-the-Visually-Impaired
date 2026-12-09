import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from pathlib import Path

from modules.destination import normalize_bus_number, get_exact_voice_announcement
from modules.voice import get_voice_engine

img_path = r"C:\Users\krish\.gemini\antigravity\brain\9e8a6070-ef69-48e3-9571-1ea48efe39dd\.user_uploaded\media_1787503384373.jpg"
img = cv2.imread(img_path)
h, w = img.shape[:2]

model = YOLO("yolo11s.pt")
results = model.predict(img, conf=0.30, verbose=False)

best_bus = None
best_conf = 0.0
for r in results:
    for box in r.boxes:
        cls_name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        if cls_name == "bus" and conf > best_conf:
            best_bus = list(map(int, box.xyxy[0]))
            best_conf = conf

print(f"Detected Bus: {best_bus}, conf={best_conf:.2f}")

if best_bus:
    bx1, by1, bx2, by2 = best_bus
    bus_crop = img[by1:by2, bx1:bx2]
    bh, bw = bus_crop.shape[:2]
    
    # Upper header zone
    header_crop = bus_crop[int(bh*0.03):int(bh*0.35), 0:bw]
    
    reader = easyocr.Reader(["en"], gpu=False)
    ocr_results = reader.readtext(header_crop)
    
    candidates = []
    for bbox, text, conf in ocr_results:
        parsed = normalize_bus_number(text)
        if parsed:
            ntype, num_val = parsed
            candidates.append((ntype, num_val, conf))
            print(f"  -> Valid OCR Match: \"{text}\" -> {ntype}: {num_val} (conf={conf:.2f})")
    
    if candidates:
        candidates.sort(key=lambda x: x[2], reverse=True)
        top = candidates[0]
        exact_speech = get_exact_voice_announcement(top[0], top[1])
        print(f"\n========================================================")
        print(f" WINNING BUS ROUTE: {top[1]} (Confidence: {top[2]:.2f})")
        print(f" EXACT HUMAN VOICE OUTPUT: \"{exact_speech}\"")
        print(f"========================================================\n")
