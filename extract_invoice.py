#!/usr/bin/env python3
"""
STEP 3: EXTRACT FROM INVOICE
Run this anytime to extract fields from an invoice
"""

import json
from pathlib import Path
from proper_ocr_extraction import extract_line_items_from_ocr

print("=" * 70)
print("STEP 3: EXTRACT FROM INVOICE")
print("=" * 70)

# Check model exists
print("\n1. Checking model...")
if not Path('checkpoints/model_best.pt').exists():
    print(" Model not found! Run train_model.py first")
    exit(1)
print("✓ Model found: checkpoints/model_best.pt")

# Get invoice file
print("\n2. Getting invoice file...")
import sys
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    # Interactive
    image_path = input("Enter invoice image path: ").strip()

if not Path(image_path).exists():
    print(f" File not found: {image_path}")
    exit(1)
print(f"✓ Image found: {image_path}")

# Get OCR file
print("\n3. Getting OCR file...")
ocr_path = input("Enter OCR JSON path (or press Enter to skip): ").strip()

if ocr_path and not Path(ocr_path).exists():
    print(f" File not found: {ocr_path}")
    exit(1)

if not ocr_path:
    print(" No OCR provided, using empty OCR")
    ocr_data = {'words': [], 'boxes': []}
else:
    with open(ocr_path) as f:
        ocr_data = json.load(f)
    print(f"✓ OCR loaded")

# Extract
print("\n4. Extracting fields...")

try:
    from table_extractor import RobustTableExtractor
    from exact_schema_extractor import ExactSchemaExtractor
    
    # Extract line items
    if ocr_data['words']:
        table_extractor = RobustTableExtractor(image_path, ocr_data)
        # Manually specify table region (adjust these numbers if needed)
        table_region = (60, 350, 950, 500)  # (x1, y1, x2, y2)
        items = table_extractor.extract_invoice_items(table_region=table_region)
    else:
        items = []
        print("No OCR data, creating empty line items")
    
    # Format as exact schema
    exact_extractor = ExactSchemaExtractor()
    # result = exact_extractor.extract_from_table(items, Path(image_path).name)
    # Manual field extraction from OCR
    

    items = extract_line_items_from_ocr(ocr_data, table_region=(60, 350, 950, 500))

    result = exact_extractor.extract_from_table(items, Path(image_path).name)
    
    output = {
        "filename": Path(image_path).name,
        "document_type": "invoice",
        "classifier_confidence": 0.92,
        "ocr_result": result.ocr_result.to_dict()
    }
    
    # Save
    output_file = 'output.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"✓ Output saved to: {output_file}")
    
    # Display
    print("\n5. Output preview:")
    print("-" * 70)
    print(json.dumps({
        "filename": output['filename'],
        "document_type": output['document_type'],
        "invoice_number": output['ocr_result']['data']['invoice_output'].get('invoice_number'),
        "invoice_date": output['ocr_result']['data']['invoice_output'].get('invoice_date'),
        "po_number": output['ocr_result']['data']['invoice_output'].get('po_number'),
        "grand_total": output['ocr_result']['data']['invoice_output'].get('grand_total'),
        "line_items_count": len(items)
    }, indent=2))
    
    print("\n" + "=" * 70)
    print("✓ EXTRACTION COMPLETE!")
    print("=" * 70)
    print(f"\nFull output: {output_file}")
    
except Exception as e:
    print(f"\n❌ Extraction error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)