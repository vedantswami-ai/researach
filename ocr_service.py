import json
from paddleocr import PaddleOCR
from PIL import Image

ocr = PaddleOCR(lang="en")

def normalize_bbox(box, w, h):
    x0 = int(box[0][0] / w * 1000)
    y0 = int(box[0][1] / h * 1000)
    x1 = int(box[2][0] / w * 1000)
    y1 = int(box[2][1] / h * 1000)
    return [x0,y0,x1,y1]


def run_ocr(image_path):

    image = Image.open(image_path)
    w,h = image.size

    result = ocr.ocr(image_path)

    words = []
    boxes = []

    for line in result[0]:
        box = line[0]
        text = line[1][0]

        words.append(text)
        boxes.append(normalize_bbox(box,w,h))

    return {
        "words": words,
        "boxes": boxes
    }
