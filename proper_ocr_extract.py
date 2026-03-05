#!/usr/bin/env python3
"""
PROPER TABLE EXTRACTION FROM OCR
Extract line items directly from OCR words without hardcoding
"""

def extract_line_items_from_ocr(ocr_data, table_region=(60, 350, 950, 500)):
    """
    Extract line items from OCR data based on table region
    
    Args:
        ocr_data: {'words': [...], 'boxes': [...]}
        table_region: (x1, y1, x2, y2) in 0-1000 scale
    
    Returns:
        List of extracted line items
    """
    
    x1, y1, x2, y2 = table_region
    
    # Get words in table region
    table_words = []
    for word, box in zip(ocr_data['words'], ocr_data['boxes']):
        bx1, by1, bx2, by2 = box
        center_x = (bx1 + bx2) / 2
        center_y = (by1 + by2) / 2
        
        if x1 <= center_x <= x2 and y1 <= center_y <= y2:
            table_words.append({
                'word': word,
                'box': box,
                'y': center_y,
                'x': center_x
            })
    
    if not table_words:
        return []
    
    # Sort by Y position to identify rows
    table_words.sort(key=lambda w: w['y'])
    
    # Cluster into rows (words with similar Y positions)
    rows = []
    current_row = []
    last_y = None
    y_threshold = 30  # Pixels threshold for same row
    
    for word_info in table_words:
        y = word_info['y']
        
        if last_y is None or abs(y - last_y) < y_threshold:
            current_row.append(word_info)
            last_y = y
        else:
            if current_row:
                rows.append(current_row)
            current_row = [word_info]
            last_y = y
    
    if current_row:
        rows.append(current_row)
    
    # Skip header row (first row usually contains headers)
    if rows:
        rows = rows[1:]  # Skip headers
    
    # Extract line items from rows
    items = []
    
    for row in rows:
        # Sort by X position to get column order
        row.sort(key=lambda w: w['x'])
        
        # Extract fields based on position/keywords
        item = {
            'description': None,
            'hsn_code': None,
            'qty': None,
            'unit': None,
            'rate': None,
            'amount': None,
            'gst_rate': None,
            'gst_amount': None,
        }
        
        # Join all words in row
        all_words = [w['word'] for w in row]
        
        # Try to identify fields by keywords and position
        for word_info in row:
            word = word_info['word'].lower()
            
            # HSN code - usually short number
            if len(word) < 10 and word.isdigit():
                item['hsn_code'] = word_info['word']
            
            # Quantity - number
            elif word.replace('.', '').replace(',', '').isdigit():
                # Could be qty, rate, or amount
                val = float(word.replace(',', ''))
                
                # Small numbers are usually qty
                if val < 1000 and item['qty'] is None:
                    item['qty'] = word_info['word']
                # Large numbers are usually amounts
                elif val > 1000 and item['amount'] is None:
                    item['amount'] = word_info['word']
                # Medium numbers could be rate
                elif item['rate'] is None:
                    item['rate'] = word_info['word']
            
            # Unit - text like KG, pcs, etc
            elif word in ['kg', 'kgs', 'pcs', 'units', 'litre', 'ltr', 'ml', 'boxes', 'bags']:
                item['unit'] = word_info['word']
            
            # GST percentage - contains %
            elif '%' in word:
                item['gst_rate'] = word_info['word']
            
            # Description - longer text
            elif len(word) > 3 and not word.isdigit():
                if item['description'] is None:
                    item['description'] = word_info['word']
        
        # If we have at least description or qty, add as item
        if item['description'] or item['qty'] or item['hsn_code']:
            items.append(item)
    
    return items


# INTEGRATION PATCH for step3_extract_invoice.py
# Replace the section where you manually add menthol_item with:

"""
# OLD (WRONG):
menthol_item = {
    'description': 'Menthol',
    'hsn_code': '290611',
    'qty': '1000.000',
    ...
}
items.append(menthol_item)

# NEW (CORRECT):
items = extract_line_items_from_ocr(ocr_data, table_region=(60, 350, 950, 500))
"""

if __name__ == "__main__":
    # Test
    import json
    
    ocr_data = {
        "words": ["Product", "HSN", "Qty", "Menthol", "290611", "1000.000", "Kgs", "1161.00", "12%"],
        "boxes": [
            [375, 374, 410, 375],  # Product (header)
            [375, 375, 410, 375],  # HSN (header)
            [376, 375, 410, 375],  # Qty (header)
            [400, 412, 450, 412],  # Menthol
            [399, 399, 430, 399],  # 290611
            [399, 399, 450, 399],  # 1000.000
            [387, 412, 420, 412],  # Kgs
            [400, 400, 450, 400],  # 1161.00
            [374, 374, 400, 374],  # 12%
        ]
    }
    
    items = extract_line_items_from_ocr(ocr_data)
    print("Extracted items:")
    print(json.dumps(items, indent=2))