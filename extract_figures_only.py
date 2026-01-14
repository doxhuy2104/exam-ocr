
import os
import io
import json
import logging
from pathlib import Path
from typing import List, Optional

import fitz  
from PIL import Image

from pix2text.doc_yolo_layout_parser import DocYoloLayoutParser
from pix2text.layout_parser import ElementType
from pix2text.utils import select_device, box2list

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FigureExtractor:
    
    def __init__(self, device: str = None):
        self.layout_parser = DocYoloLayoutParser.from_config({}, device=device or 'cuda:0')
    
    def extract_from_pdf(
        self,
        pdf_path: str,
        output_dir: str,
        page_numbers: Optional[List[int]] = None,
        dpi: int = 300,
    ) -> dict:
        extract_types = ['figure']
        
        type_mapping = {
            'figure': ElementType.FIGURE,
        }
        target_types = {type_mapping[t] for t in extract_types if t in type_mapping}
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        figures_dir = output_dir / 'figures'
        figures_dir.mkdir(exist_ok=True)
        
        save_debug = False
        if save_debug:
            debug_dir = output_dir / 'debug'
            debug_dir.mkdir(exist_ok=True)
        
        doc = fitz.open(pdf_path, filetype='pdf')
        if page_numbers is None:
            page_numbers = list(range(len(doc)))
        
        results = {
            'pdf_path': str(pdf_path),
            'total_pages': len(doc),
            'processed_pages': page_numbers,
            'extracted_elements': [],
        }
        
        for page_num in page_numbers:
            if page_num >= len(doc):
                logger.warning(f"Page {page_num} does not exist, skipping")
                continue
                
            logger.info(f"Processing page {page_num + 1}/{len(doc)}")
            
            page = doc.load_page(page_num)
            pix = page.get_pixmap(dpi=dpi)
            img_data = pix.tobytes(output='jpg', jpg_quality=95)
            image = Image.open(io.BytesIO(img_data)).convert('RGB')
                        
            layout_out, column_meta = self.layout_parser.parse(
                image.copy(),
                table_as_image=False,
            )
            
            for idx, box_info in enumerate(layout_out):
                element_type = box_info['type']
                
                if element_type not in target_types:
                    continue
                
                box = box2list(box_info['position'])
                score = box_info['score']
                
                crop_img = image.crop(box)
                
                type_name = element_type.name
                filename = f'page{page_num}_{idx}_{type_name}.jpg'
                save_path = figures_dir / filename
                crop_img.save(str(save_path), quality=95)
                
                element_info = {
                    'page': page_num,
                    'index': idx,
                    'type': type_name,
                    'box': list(box),
                    'score': float(score),
                    'file': str(save_path.relative_to(output_dir)),
                }
                results['extracted_elements'].append(element_info)
                logger.info(f"  Saved {type_name}: {filename} (score: {score:.3f})")
        
        results_path = output_dir / 'extraction_results.json'
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\nExtraction complete!")
        logger.info(f"  Total elements extracted: {len(results['extracted_elements'])}")
        logger.info(f"  Results saved to: {output_dir}")
        
        return results
    
def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Extract figures from PDF/images using layout detection only (no OCR)'
    )
    parser.add_argument('-i', '--input', required=True, help='Input PDF or image file')
    parser.add_argument('-o', '--output', default='output-figures', help='Output directory')
    parser.add_argument('--device', default=None, help='Device to use (e.g., cuda:0, cpu)')
    
    args = parser.parse_args()
    
    extractor = FigureExtractor(device=args.device)
    
    input_path = Path(args.input)
    if input_path.suffix.lower() == '.pdf':
        extractor.extract_from_pdf(
            pdf_path=args.input,
            output_dir=args.output,
        )


if __name__ == '__main__':
    main()
