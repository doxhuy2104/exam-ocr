from pathlib import Path
import fitz  # PyMuPDF
import numpy as np
import cv2

from cnstd import LayoutAnalyzer

pdf_path = "test1.pdf"
out_dir = Path("fig_crops")
out_dir.mkdir(exist_ok=True)

# Layout analyzer (model name có thể khác tùy bản; nếu lỗi, xem ghi chú bên dưới)
la = LayoutAnalyzer(device="cuda")  # hoặc "cpu" nếu muốn nhẹ

doc = fitz.open(pdf_path)
for pno in range(len(doc)):
    page = doc[pno]
    pix = page.get_pixmap(dpi=200)  # dpi cao hơn -> detect tốt hơn nhưng tốn VRAM
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # detect layout
    items = la.analyze(img)

    # mỗi item thường có: type/label + box
    k = 0
    for it in items:
        label = (it.get("type") or it.get("label") or "").lower()
        if "figure" in label or "fig" == label:
            x1, y1, x2, y2 = it["box"]
            crop = img[y1:y2, x1:x2]
            k += 1
            cv2.imwrite(str(out_dir / f"p{pno+1:03d}_fig{k:02d}.png"), crop)

print("done")
