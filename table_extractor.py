import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
import cv2
from PIL import Image
import re
from scipy.cluster.hierarchy import fclusterdata
from scipy.spatial.distance import pdist, squareform


@dataclass
class Cell:
    """Table cell representation"""
    text: str
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    row_idx: int = -1
    col_idx: int = -1
    confidence: float = 1.0


@dataclass
class TableRow:
    """Table row representation"""
    cells: List[Cell]
    row_idx: int
    
    def to_dict(self) -> Dict:
        return {
            'row_index': self.row_idx,
            'cells': [
                {
                    'col_index': cell.col_idx,
                    'text': cell.text,
                    'bbox': cell.bbox,
                    'confidence': cell.confidence
                } for cell in self.cells
            ]
        }


@dataclass
class Table:
    """Table representation"""
    rows: List[TableRow]
    headers: Optional[List[str]] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    
    def to_dict(self) -> Dict:
        return {
            'headers': self.headers,
            'bbox': self.bbox,
            'rows': [row.to_dict() for row in self.rows],
            'num_rows': len(self.rows),
            'num_cols': len(self.headers) if self.headers else 0
        }
    
    def to_dataframe(self):
        """Convert to pandas DataFrame"""
        try:
            import pandas as pd
            data = []
            for row in self.rows:
                row_data = {cell.col_idx: cell.text for cell in row.cells}
                data.append(row_data)
            df = pd.DataFrame(data)
            if self.headers:
                df.columns = self.headers
            return df
        except ImportError:
            raise ImportError("pandas required for to_dataframe()")


class OCRBoxParser:
    """Parse OCR output with bounding boxes"""
    
    def __init__(self, ocr_data: Dict):
        """
        Initialize with OCR output format:
        {
            'words': [text1, text2, ...],
            'boxes': [[x1, y1, x2, y2], ...]
        }
        """
        self.words = ocr_data.get('words', [])
        self.boxes = ocr_data.get('boxes', [])
        
        if len(self.words) != len(self.boxes):
            raise ValueError("Words and boxes length mismatch")
        
        self.cells = [
            Cell(
                text=word,
                bbox=tuple(box),
                confidence=1.0
            )
            for word, box in zip(self.words, self.boxes)
        ]
    
    def filter_region(self, region_bbox: Tuple[int, int, int, int]) -> List[Cell]:
        """Filter cells within a region"""
        x1, y1, x2, y2 = region_bbox
        filtered = []
        
        for cell in self.cells:
            cx1, cy1, cx2, cy2 = cell.bbox
            # Check if cell center is within region
            center_x = (cx1 + cx2) / 2
            center_y = (cy1 + cy2) / 2
            
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                filtered.append(cell)
        
        return filtered


class TableDetector:
    """Detect and extract tables from invoice image"""
    
    def __init__(self, image_path: str, ocr_data: Dict):
        self.image = cv2.imread(image_path)
        self.ocr_parser = OCRBoxParser(ocr_data)
        self.image_h, self.image_w = self.image.shape[:2]
    
    def detect_table_regions(self, min_cells: int = 5) -> List[Tuple]:
        """
        Detect table regions based on cell clustering
        Returns list of table bounding boxes
        """
        if len(self.ocr_parser.cells) < min_cells:
            return []
        
        # Get cell centers and y-coordinates
        cell_positions = []
        for cell in self.ocr_parser.cells:
            x1, y1, x2, y2 = cell.bbox
            center_y = (y1 + y2) / 2
            cell_positions.append([center_y])
        
        cell_positions = np.array(cell_positions)
        
        # Cluster cells by vertical position (rows)
        if len(cell_positions) > 1:
            row_clusters = fclusterdata(
                cell_positions,
                t=30,  # Distance threshold for row clustering
                criterion='distance',
                method='complete'
            )
        else:
            row_clusters = np.array([1])
        
        # Find table boundaries
        tables = []
        unique_rows = np.unique(row_clusters)
        
        for row_id in sorted(unique_rows):
            row_cells = [
                cell for i, cell in enumerate(self.ocr_parser.cells)
                if row_clusters[i] == row_id
            ]
            
            if len(row_cells) >= min_cells:
                y_coords = [cell.bbox[1] for cell in row_cells]
                x_coords = [cell.bbox[0] for cell in row_cells]
                
                table_bbox = (
                    min(x_coords),
                    min(y_coords),
                    max([cell.bbox[2] for cell in row_cells]),
                    max([cell.bbox[3] for cell in row_cells])
                )
                tables.append(table_bbox)
        
        return tables
    
    def visualize_tables(self, output_path: str = 'tables_detected.png'):
        """Visualize detected tables on image"""
        img_copy = self.image.copy()
        tables = self.detect_table_regions()
        
        for i, table_bbox in enumerate(tables):
            x1, y1, x2, y2 = table_bbox
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_copy, f"Table {i+1}", (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imwrite(output_path, img_copy)


class TableStructureAnalyzer:
    """Analyze and extract table structure"""
    
    @staticmethod
    def cluster_columns(cells: List[Cell], x_threshold: int = 50) -> Dict[int, List[Cell]]:
        """
        Cluster cells into columns based on x-coordinate
        
        Returns:
            {col_idx: [cells in column]}
        """
        if not cells:
            return {}
        
        # Get unique x positions
        x_positions = []
        for cell in cells:
            x_center = (cell.bbox[0] + cell.bbox[2]) / 2
            x_positions.append(x_center)
        
        x_positions = np.array(x_positions).reshape(-1, 1)
        
        # Cluster x positions
        if len(x_positions) > 1:
            col_clusters = fclusterdata(
                x_positions,
                t=x_threshold,
                criterion='distance',
                method='complete'
            )
        else:
            col_clusters = np.array([1])
        
        # Group cells by column
        columns = {}
        for col_id in sorted(np.unique(col_clusters)):
            col_cells = [
                cell for i, cell in enumerate(cells)
                if col_clusters[i] == col_id
            ]
            # Sort by y coordinate
            col_cells.sort(key=lambda c: c.bbox[1])
            columns[int(col_id)] = col_cells
        
        return columns
    
    @staticmethod
    def cluster_rows(cells: List[Cell], y_threshold: int = 30) -> Dict[int, List[Cell]]:
        """
        Cluster cells into rows based on y-coordinate
        
        Returns:
            {row_idx: [cells in row]}
        """
        if not cells:
            return {}
        
        # Get unique y positions
        y_positions = []
        for cell in cells:
            y_center = (cell.bbox[1] + cell.bbox[3]) / 2
            y_positions.append(y_center)
        
        y_positions = np.array(y_positions).reshape(-1, 1)
        
        # Cluster y positions
        if len(y_positions) > 1:
            row_clusters = fclusterdata(
                y_positions,
                t=y_threshold,
                criterion='distance',
                method='complete'
            )
        else:
            row_clusters = np.array([1])
        
        # Group cells by row
        rows = {}
        for row_id in sorted(np.unique(row_clusters)):
            row_cells = [
                cell for i, cell in enumerate(cells)
                if row_clusters[i] == row_id
            ]
            # Sort by x coordinate
            row_cells.sort(key=lambda c: c.bbox[0])
            rows[int(row_id)] = row_cells
        
        return rows


class InvoiceLineItemExtractor:
    """Extract structured line items from invoice table"""
    
    HEADER_KEYWORDS = {
        'item_no': ['s', 'no', 's.no', 'sno', 'item', 'line'],
        'description': ['product', 'description', 'desc', 'item'],
        'item_hsn_code': ['hsn', 'code'],
        'item_qty': ['qty', 'quantity', 'qnty'],
        'item_unit_of_measure': ['unit', 'uom', 'u.o.m', 'kgs'],
        'item_unit_price': ['rate', 'price', 'per unit', 'unit price'],
        'item_gst_rate': ['rate', 'tax', 'gst%', '%'],
        'item_cgst_rate': ['cgst', 'rate'],
        'item_sgst_rate': ['sgst', 'rate'],
        'item_igst_rate': ['igst', 'rate'],
        'item_gst_price': ['gst', 'amount'],
        'item_cgst_price': ['cgst', 'price'],
        'item_sgst_price': ['sgst', 'price'],
        'item_igst_price': ['igst', 'price'],
        'item_amount': ['amount', 'value', 'total'],
        'item_total_amount': ['total', 'amount'],
        'item_total_tax_item': ['tax', 'total'],
        'item_discount': ['discount'],
        'item_po_number': ['po', 'number'],
    }
    
    def __init__(self, table: Table):
        self.table = table
        self.headers = table.headers or []
        self.line_items = []
    
    def extract_line_items(self) -> List[Dict]:
        """Extract structured line items from table"""
        
        # Auto-detect headers if not provided
        if not self.headers and self.table.rows:
            self.headers = self._detect_headers(self.table.rows[0])
        
        # Map headers to field types
        header_mapping = self._map_headers_to_fields()
        
        # Extract line items (skip header row)
        line_items = []
        for row_idx, row in enumerate(self.table.rows[1:], start=1):  # Skip header
            item = {}
            
            for cell in row.cells:
                col_idx = cell.col_idx
                if col_idx in header_mapping:
                    field_type = header_mapping[col_idx]
                    value = cell.text.strip()
                    item[field_type] = self._parse_field(field_type, value)
            
            if item:  # Only add non-empty rows
                line_items.append(item)
        
        self.line_items = line_items
        return line_items
    
    def _detect_headers(self, header_row: TableRow) -> List[str]:
        """Auto-detect header names from first row"""
        headers = []
        for cell in sorted(header_row.cells, key=lambda c: c.col_idx):
            headers.append(cell.text.lower())
        return headers
    
    def _map_headers_to_fields(self) -> Dict[int, str]:
        """Map header texts to field types"""
        mapping = {}
        
        for col_idx, header in enumerate(self.headers):
            header_lower = header.lower()
            
            for field_type, keywords in self.HEADER_KEYWORDS.items():
                if any(kw in header_lower for kw in keywords):
                    mapping[col_idx] = field_type
                    break
        
        return mapping
    
    @staticmethod
    def _parse_field(field_type: str, value: str) -> str:
        """Parse and clean field value"""
        
        value = value.strip()
        
        if field_type in ['qty', 'rate', 'amount', 'tax_amount']:
            # Extract numeric value
            numeric = re.sub(r'[^\d.,]', '', value)
            return numeric.replace(',', '') if numeric else value
        
        elif field_type == 'tax_rate':
            # Extract percentage
            numeric = re.sub(r'[^\d.]', '', value)
            return numeric + '%' if numeric else value
        
        return value
    
    def to_dict(self) -> Dict:
        """Export as dictionary"""
        return {
            'headers': self.headers,
            'num_items': len(self.line_items),
            'line_items': self.line_items
        }
    
    def to_dataframe(self):
        """Convert to pandas DataFrame"""
        try:
            import pandas as pd
            return pd.DataFrame(self.line_items)
        except ImportError:
            raise ImportError("pandas required for to_dataframe()")


class RobustTableExtractor:
    """Robust table extraction combining multiple approaches"""
    
    def __init__(self, image_path: str, ocr_data: Dict):
        self.detector = TableDetector(image_path, ocr_data)
        self.analyzer = TableStructureAnalyzer()
        self.ocr_data = ocr_data
    
    def extract_all_tables(self, table_region: Optional[Tuple] = None) -> List[Table]:
        """
        Extract all tables from invoice
        
        Args:
            table_region: Optional manual table region (x1, y1, x2, y2)
        
        Returns:
            List of Table objects
        """
        tables = []
        
        # If region specified, use it; otherwise auto-detect
        if table_region:
            table_regions = [table_region]
        else:
            table_regions = self.detector.detect_table_regions()
        
        for region_bbox in table_regions:
            table = self._extract_table(region_bbox)
            if table and len(table.rows) > 0:
                tables.append(table)
        
        return tables
    
    def _extract_table(self, region_bbox: Tuple) -> Optional[Table]:
        """Extract single table from region"""
        
        # Filter cells in region
        cells = self.detector.ocr_parser.filter_region(region_bbox)
        
        if len(cells) < 2:
            return None
        
        # Cluster into rows and columns
        rows_dict = self.analyzer.cluster_rows(cells, y_threshold=40)
        
        if not rows_dict:
            return None
        
        # Build table
        table_rows = []
        for row_idx, row_cells in enumerate(sorted(rows_dict.items())):
            row_id, cells_in_row = row_cells
            
            # Cluster columns within row
            cols_dict = self.analyzer.cluster_columns(cells_in_row, x_threshold=60)
            
            # Sort cells by column position
            sorted_cells = []
            for col_id, col_cells in enumerate(sorted(cols_dict.items())):
                col_idx, cells_in_col = col_cells
                if cells_in_col:
                    # Take first cell (top-most) in column
                    cell = cells_in_col[0]
                    cell.row_idx = row_idx
                    cell.col_idx = col_id
                    sorted_cells.append(cell)
            
            if sorted_cells:
                table_rows.append(TableRow(sorted_cells, row_idx))
        
        # Extract headers from first row
        headers = None
        if table_rows:
            first_row = table_rows[0]
            headers = [cell.text for cell in sorted(first_row.cells, 
                                                    key=lambda c: c.col_idx)]
        
        return Table(table_rows, headers=headers, bbox=region_bbox)
    
    def extract_invoice_items(self, table_region: Optional[Tuple] = None) -> List[Dict]:
        """Extract line items from invoice table"""
        
        tables = self.extract_all_tables(table_region)
        
        if not tables:
            return []
        
        # Process largest table (likely item table)
        main_table = max(tables, key=lambda t: len(t.rows))
        
        extractor = InvoiceLineItemExtractor(main_table)
        return extractor.extract_line_items()


class TableValidator:
    """Validate extracted table quality"""
    
    @staticmethod
    def validate_table(table: Table) -> Dict:
        """Validate table structure and data"""
        
        issues = []
        
        if not table.rows:
            issues.append("Table has no rows")
            return {'valid': False, 'issues': issues}
        
        if not table.headers:
            issues.append("Table has no headers")
        
        # Check row consistency
        num_cols = len(table.headers) if table.headers else len(table.rows[0].cells)
        for row_idx, row in enumerate(table.rows):
            if len(row.cells) != num_cols:
                issues.append(
                    f"Row {row_idx}: expected {num_cols} cols, got {len(row.cells)}"
                )
        
        # Check for empty cells
        empty_cells = sum(
            1 for row in table.rows
            for cell in row.cells
            if not cell.text.strip()
        )
        
        if empty_cells > len(table.rows):
            issues.append(f"Too many empty cells: {empty_cells}")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'num_rows': len(table.rows),
            'num_cols': num_cols,
            'empty_cells': empty_cells
        }
    
    @staticmethod
    def validate_line_items(items: List[Dict]) -> Dict:
        """Validate extracted line items"""
        
        issues = []
        
        required_fields = ['description', 'qty', 'rate', 'amount']
        
        for idx, item in enumerate(items):
            for field in required_fields:
                if field not in item or not item[field]:
                    issues.append(f"Item {idx}: missing {field}")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'num_items': len(items)
        }


if __name__ == "__main__":
    # Example usage
    image_path = "/mnt/user-data/uploads/1772604596402_2324RH70313_1_0_0.png"
    
    with open("/mnt/user-data/uploads/ocr_output.json", 'r') as f:
        ocr_data = json.load(f)
    
    # Extract tables
    extractor = RobustTableExtractor(image_path, ocr_data)
    tables = extractor.extract_all_tables()
    
    print(f"Found {len(tables)} tables")
    
    # Extract line items
    items = extractor.extract_invoice_items()
    print(f"Found {len(items)} line items")
    
    for item in items:
        print(item)