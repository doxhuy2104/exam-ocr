#!/usr/bin/env python3
"""
Script để cắt ảnh từ PDF dựa trên thông tin từ file JSONL của olmocr.

QUAN TRỌNG: olmocr render PDF thành PNG với target_longest_image_dim,
sau đó model tạo tọa độ dựa trên ảnh render đó.

Định dạng tên ảnh: page_X_Y_W_H.png
- X, Y: tọa độ góc trên trái trên ảnh RENDER (đơn vị pixels)
- W, H: chiều rộng và chiều cao trên ảnh RENDER (đơn vị pixels)

pdf_page_numbers: [[start_char, end_char, page_num], ...]
- Dùng để xác định ảnh thuộc trang nào dựa vào vị trí trong text

Script này sẽ tự động phát hiện target_longest_image_dim phù hợp dựa trên tọa độ ảnh.
"""

import json
import re
import sys
import subprocess
from pathlib import Path
from io import BytesIO
from PIL import Image


# Các giá trị target_longest_image_dim phổ biến trong olmocr
COMMON_TARGET_DIMS = [2048, 1288, 1600, 1024]


def get_pdf_media_box_width_height(local_pdf_path: str, page_num: int) -> tuple[float, float]:
    """
    Lấy kích thước MediaBox của một trang PDF sử dụng pdfinfo.
    Giống hệt olmocr/data/renderpdf.py
    """
    command = ["pdfinfo", "-f", str(page_num), "-l", str(page_num), "-box", "-enc", "UTF-8", local_pdf_path]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    
    if result.returncode != 0:
        raise ValueError(f"Error running pdfinfo: {result.stderr}")
    
    output = result.stdout
    for line in output.splitlines():
        if "MediaBox" in line:
            media_box_str = line.split(":")[1].strip().split()
            media_box = [float(x) for x in media_box_str]
            return abs(media_box[0] - media_box[2]), abs(media_box[3] - media_box[1])
    
    raise ValueError("MediaBox not found in the PDF info.")


def calculate_rendered_size(pdf_path: str, page_num: int, target_longest_image_dim: int) -> tuple[int, int]:
    """
    Tính kích thước ảnh render mà không cần thực sự render.
    """
    pdf_width, pdf_height = get_pdf_media_box_width_height(pdf_path, page_num)
    longest_dim = max(pdf_width, pdf_height)
    
    scale = target_longest_image_dim / longest_dim
    
    # Kích thước ảnh render (làm tròn như pdftoppm)
    render_width = int(round(pdf_width * scale))
    render_height = int(round(pdf_height * scale))
    
    return render_width, render_height


def render_pdf_to_png(local_pdf_path: str, page_num: int, target_longest_image_dim: int) -> Image.Image:
    """
    Render một trang PDF thành ảnh PNG.
    Giống hệt olmocr/data/renderpdf.py nhưng trả về PIL Image.
    """
    longest_dim = max(get_pdf_media_box_width_height(local_pdf_path, page_num))
    
    # Tính DPI để render - giống hệt olmocr
    render_dpi = target_longest_image_dim * 72 / longest_dim
    
    pdftoppm_result = subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-f", str(page_num),
            "-l", str(page_num),
            "-r", str(render_dpi),
            local_pdf_path,
        ],
        timeout=120,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    
    if pdftoppm_result.returncode != 0:
        raise RuntimeError(f"pdftoppm failed: {pdftoppm_result.stderr.decode()}")
    
    img = Image.open(BytesIO(pdftoppm_result.stdout))
    return img


def parse_image_name(image_name: str) -> dict:
    """
    Parse tên ảnh để lấy tọa độ x, y, width, height.
    """
    name = image_name.replace('.png', '')
    parts = name.split('_')
    
    if len(parts) != 5 or parts[0] != 'page':
        raise ValueError(f"Invalid image name format: {image_name}")
    
    return {
        'x': int(parts[1]),
        'y': int(parts[2]),
        'w': int(parts[3]),
        'h': int(parts[4])
    }


def find_page_for_image(text: str, image_name: str, pdf_page_numbers: list) -> int:
    """
    Tìm trang chứa ảnh dựa vào vị trí trong text.
    """
    pos = text.find(image_name)
    
    if pos == -1:
        raise ValueError(f"Image {image_name} not found in text")
    
    for start, end, page_num in pdf_page_numbers:
        if start <= pos < end:
            return page_num
    
    return pdf_page_numbers[-1][2]


def detect_target_dim(pdf_path: str, images_info: list, pdf_page_numbers: list, text: str) -> int:
    """
    Tự động phát hiện target_longest_image_dim phù hợp dựa trên tọa độ ảnh.
    
    Tìm giá trị nhỏ nhất trong COMMON_TARGET_DIMS mà tất cả tọa độ ảnh đều nằm trong.
    """
    for target_dim in sorted(COMMON_TARGET_DIMS):
        all_fit = True
        
        for image_name in images_info:
            try:
                coords = parse_image_name(image_name)
                page_num = find_page_for_image(text, image_name, pdf_page_numbers)
                
                # Tính kích thước ảnh render
                render_w, render_h = calculate_rendered_size(pdf_path, page_num, target_dim)
                
                # Kiểm tra tọa độ có nằm trong không
                max_x = coords['x'] + coords['w']
                max_y = coords['y'] + coords['h']
                
                if max_x > render_w or max_y > render_h:
                    all_fit = False
                    break
            except Exception:
                continue
        
        if all_fit:
            return target_dim
    
    # Nếu không tìm thấy, dùng giá trị lớn nhất
    return max(COMMON_TARGET_DIMS)


def extract_image_from_pdf(pdf_path: str, page_num: int, x: int, y: int, w: int, h: int, 
                           output_path: str, target_longest_image_dim: int):
    """
    Cắt ảnh từ PDF theo cách giống olmocr.
    """
    # Render trang PDF thành PNG
    rendered_img = render_pdf_to_png(pdf_path, page_num, target_longest_image_dim)
    
    img_width, img_height = rendered_img.size
    print(f"    Rendered: {img_width} x {img_height}")
    
    # Clamp tọa độ
    x1 = max(0, min(x, img_width))
    y1 = max(0, min(y, img_height))
    x2 = max(0, min(x + w, img_width))
    y2 = max(0, min(y + h, img_height))
    
    if x2 <= x1 or y2 <= y1:
        print(f"    Warning: Invalid crop region, skipping")
        return
    
    cropped_img = rendered_img.crop((x1, y1, x2, y2))
    cropped_img.save(output_path, "PNG")
    print(f"    Cropped: ({x1},{y1}) to ({x2},{y2}) → {cropped_img.width} x {cropped_img.height}")


def extract_images_from_jsonl(jsonl_path: str, pdf_dir: str, output_dir: str, 
                               target_longest_image_dim: int = None):
    """
    Đọc file JSONL và cắt tất cả ảnh được tham chiếu.
    Nếu target_longest_image_dim=None, sẽ tự động phát hiện.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
                
            data = json.loads(line)
            text = data.get('text', '')
            metadata = data.get('metadata', {})
            attributes = data.get('attributes', {})
            
            source_file = metadata.get('Source-File', '')
            pdf_page_numbers = attributes.get('pdf_page_numbers', [])
            
            if not source_file:
                print("Warning: No source file found in metadata")
                continue
            
            pdf_path = Path(pdf_dir) / source_file
            if not pdf_path.exists():
                print(f"Warning: PDF file not found: {pdf_path}")
                continue
            
            print(f"\n{'='*60}")
            print(f"Processing: {source_file}")
            
            # Tìm tất cả ảnh
            image_pattern = r'page_\d+_\d+_\d+_\d+\.png'
            images = re.findall(image_pattern, text)
            
            if not images:
                print("No images found in this document")
                continue
            
            print(f"Found {len(images)} image(s): {images}")
            
            # Tự động phát hiện target_dim nếu không được chỉ định
            actual_target_dim = target_longest_image_dim
            if actual_target_dim is None:
                actual_target_dim = detect_target_dim(str(pdf_path), images, pdf_page_numbers, text)
                print(f"Auto-detected target_longest_image_dim: {actual_target_dim}")
            else:
                print(f"Using target_longest_image_dim: {actual_target_dim}")
            
            for image_name in images:
                try:
                    coords = parse_image_name(image_name)
                    page_num = find_page_for_image(text, image_name, pdf_page_numbers)
                    
                    print(f"\n  {image_name}")
                    print(f"    Page {page_num}, coords: ({coords['x']},{coords['y']}) size: {coords['w']}x{coords['h']}")
                    
                    output_image_path = output_path / image_name
                    extract_image_from_pdf(
                        str(pdf_path), 
                        page_num,
                        coords['x'], coords['y'], 
                        coords['w'], coords['h'],
                        str(output_image_path),
                        actual_target_dim
                    )
                    print(f"    Saved: {output_image_path}")
                    
                except Exception as e:
                    print(f"    Error: {e}")


def main():
    jsonl_path = "/root/ocr/localworkspace/results/output_0687860e19c1e4a3af6bd43de4ed15ded4d9e744.jsonl"
    pdf_dir = "/root/ocr"
    output_dir = "/root/ocr/localworkspace/extracted_images"
    target_longest_image_dim = None  # Auto-detect
    
    if len(sys.argv) >= 2:
        jsonl_path = sys.argv[1]
    if len(sys.argv) >= 3:
        pdf_dir = sys.argv[2]
    if len(sys.argv) >= 4:
        output_dir = sys.argv[3]
    if len(sys.argv) >= 5:
        target_longest_image_dim = int(sys.argv[4])
    
    print("="*60)
    print("olmocr Image Extractor")
    print("="*60)
    print(f"JSONL file: {jsonl_path}")
    print(f"PDF directory: {pdf_dir}")
    print(f"Output directory: {output_dir}")
    if target_longest_image_dim:
        print(f"Target longest image dim: {target_longest_image_dim}")
    else:
        print(f"Target longest image dim: AUTO-DETECT")
    
    extract_images_from_jsonl(jsonl_path, pdf_dir, output_dir, target_longest_image_dim)
    
    print("\n" + "="*60)
    print("✅ Done!")


if __name__ == "__main__":
    main()
