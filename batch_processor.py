#!/usr/bin/env python3
"""
BATCH INVOICE PROCESSOR WITH INTEGRATED OCR
User uploads folder, OCR is extracted automatically, gets JSON results
"""

import json
import sys
from pathlib import Path
from datetime import datetime
import torch
from PIL import Image

# Import OCR service
try:
    from paddleocr import PaddleOCR
except ImportError:
    print("❌ PaddleOCR not installed. Install with:")
    print("   pip install paddleocr")
    sys.exit(1)

print("=" * 70)
print("BATCH INVOICE PROCESSOR WITH INTEGRATED OCR")
print("=" * 70)

# Initialize OCR
print("\n0. Initializing OCR engine...")
try:
    ocr = PaddleOCR(lang="en")
    print("✓ PaddleOCR initialized")
except Exception as e:
    print(f"❌ OCR initialization failed: {e}")
    sys.exit(1)

def normalize_bbox(box, w, h):
    """Normalize bounding box to 0-1000 scale"""
    x0 = int(box[0][0] / w * 1000)
    y0 = int(box[0][1] / h * 1000)
    x1 = int(box[2][0] / w * 1000)
    y1 = int(box[2][1] / h * 1000)
    return [x0, y0, x1, y1]

def extract_ocr(image_path):
    """Extract OCR from image"""
    image = Image.open(image_path)
    w, h = image.size
    
    result = ocr.ocr(image_path)
    
    words = []
    boxes = []
    
    for line in result[0]:
        box = line[0]
        text = line[1][0]
        
        words.append(text)
        boxes.append(normalize_bbox(box, w, h))
    
    return {
        "words": words,
        "boxes": boxes
    }

# Step 1: Get input folder
print("\n1. Getting input folder...")
input_folder = input("Enter folder path with invoice images: ").strip()

input_path = Path(input_folder)
if not input_path.exists():
    print(f"❌ Folder not found: {input_folder}")
    sys.exit(1)

# Get all images
image_files = list(input_path.glob('*.png')) + list(input_path.glob('*.jpg')) + list(input_path.glob('*.jpeg'))
image_files = sorted(image_files)

if not image_files:
    print(f"❌ No images found in {input_folder}")
    sys.exit(1)

print(f"✓ Found {len(image_files)} images")

# Step 2: Get output folder
print("\n2. Setting up output folder...")
output_folder = input("Enter output folder (or press Enter for './results'): ").strip()
if not output_folder:
    output_folder = './results'

output_path = Path(output_folder)
output_path.mkdir(exist_ok=True)
print(f"✓ Output folder: {output_path}")

# Step 3: Check model
print("\n3. Checking model...")
model_path = Path('checkpoints/model_best.pt')
if not model_path.exists():
    print(f"❌ Model not found: {model_path}")
    sys.exit(1)
print(f"✓ Model found")

# Step 4: Check GPU
print("\n4. Checking GPU...")
if torch.cuda.is_available():
    print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
else:
    print(f"⚠ GPU not available, using CPU (slower)")

# Step 5: Process images
print("\n5. Processing images...")
print("=" * 70)

try:
    from table_extractor import RobustTableExtractor
    from exact_schema_extractor import ExactSchemaExtractor
except ImportError as e:
    print(f"❌ Missing module: {e}")
    sys.exit(1)

results = {
    "processed_at": datetime.now().isoformat(),
    "total_images": len(image_files),
    "results": [],
    "summary": {
        "successful": 0,
        "failed": 0,
        "skipped": 0
    }
}

exact_extractor = ExactSchemaExtractor()

for idx, image_file in enumerate(image_files, 1):
    print(f"\n[{idx}/{len(image_files)}] Processing: {image_file.name}")
    
    try:
        # Check if image is valid
        try:
            img = Image.open(image_file)
            img.verify()
        except Exception as e:
            print(f"  ⚠ Invalid image: {e}")
            results["summary"]["skipped"] += 1
            continue
        
        # Extract OCR
        print(f"  → Extracting OCR...")
        try:
            ocr_data = extract_ocr(str(image_file))
            print(f"  ✓ OCR extracted ({len(ocr_data['words'])} words)")
        except Exception as e:
            print(f"  ❌ OCR extraction failed: {e}")
            results["results"].append({
                "filename": image_file.name,
                "status": "failed",
                "error": f"OCR extraction failed: {str(e)}"
            })
            results["summary"]["failed"] += 1
            continue
        
        # Extract line items
        print(f"  → Extracting line items...")
        items = []
        try:
            table_extractor = RobustTableExtractor(str(image_file), ocr_data)
            # Manually specify table region (adjust if needed)
            table_region = (60, 350, 950, 500)
            items = table_extractor.extract_invoice_items(table_region=table_region)
            print(f"  ✓ Extracted {len(items)} line items")
        except Exception as e:
            print(f"  ⚠ Table extraction warning: {e}")
            items = []
        
        # Generate output
        print(f"  → Generating JSON output...")
        result = exact_extractor.extract_from_table(items, image_file.name)
        
        output_dict = {
            "filename": result.filename,
            "document_type": result.document_type,
            "classifier_confidence": result.classifier_confidence,
            "ocr_result": result.ocr_result.to_dict()
        }
        
        results["results"].append({
            "filename": image_file.name,
            "status": "success",
            "data": output_dict
        })
        results["summary"]["successful"] += 1
        
        # Save individual file
        individual_output = output_path / f"{image_file.stem}_output.json"
        with open(individual_output, 'w') as f:
            json.dump(output_dict, f, indent=2)
        
        print(f"  ✓ Complete!")
    
    except Exception as e:
        print(f"  ❌ Error: {e}")
        results["results"].append({
            "filename": image_file.name,
            "status": "failed",
            "error": str(e)
        })
        results["summary"]["failed"] += 1

# Step 6: Save batch results
print("\n" + "=" * 70)
print("6. Saving results...")

batch_output = output_path / "batch_results.json"
with open(batch_output, 'w') as f:
    json.dump(results, f, indent=2)

print(f"✓ Batch results saved to: {batch_output}")

# Summary
print("\n" + "=" * 70)
print("PROCESSING COMPLETE")
print("=" * 70)
print(f"\nResults Summary:")
print(f"  Total processed: {len(image_files)}")
print(f"  ✓ Successful:    {results['summary']['successful']}")
print(f"  ❌ Failed:       {results['summary']['failed']}")
print(f"  ⊘ Skipped:      {results['summary']['skipped']}")
print(f"\nOutput folder: {output_path}")
print(f"  - batch_results.json (all results)")
print(f"  - *_output.json (individual results)")
print("\n" + "=" * 70)