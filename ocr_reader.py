import cv2
import numpy as np
import easyocr
import re
import time

# --------- CÀI ĐẶT ---------
CAM_ID = 0                    # index camera
MIN_CARD_AREA = 15000         # filter contour: diện tích tối thiểu (tùy camera/zoom)
ASPECT_RATIO_MIN = 1.3        # tỷ lệ chiều rộng/chiều cao tối thiểu (thẻ CCCD ~ 1.4)
ASPECT_RATIO_MAX = 1.9        # tỷ lệ tối đa (tùy ảnh)
DEBUG_SHOW = True             # True để xem các bước debug

# Khởi tạo OCR (EasyOCR) với tiếng Việt
reader = easyocr.Reader(['vi'], gpu=False)  # nếu có GPU set gpu=True

# --------- HÀM HỖ TRỢ ---------
def order_points(pts):
    # sắp xếp 4 điểm theo thứ tự: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    # compute width and height of new image
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))
    # destination points
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warp

def preprocess_for_detection(frame):
    # resize để xử lý nhanh hơn (giữ tỉ lệ)
    h, w = frame.shape[:2]
    scale = 800.0 / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
    orig = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # gaussian blur
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    # Canny edge
    edged = cv2.Canny(blurred, 50, 150)
    # dilate + erode để kết nối cạnh
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    return orig, gray, closed

def find_card_contour(closed):
    contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_CARD_AREA:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            # bounding rect to check aspect ratio
            (x, y, w, h) = cv2.boundingRect(approx)
            ar = float(w) / float(h) if h != 0 else 0
            if ASPECT_RATIO_MIN <= ar <= ASPECT_RATIO_MAX:
                candidates.append((area, approx.reshape(4,2)))
    # chọn contour có area lớn nhất (nhiều khả năng là thẻ)
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def enhance_card_for_ocr(card_img):
    # resize lớn hơn để OCR tốt hơn
    h, w = card_img.shape[:2]
    scale = 800.0 / max(h, w)
    if scale > 1.0:
        card_img = cv2.resize(card_img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    # denoise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    # adaptive threshold
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 15, 10)
    # optional: morphological opening to remove small blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    return th

def extract_fields_from_text(text):
    # Chuẩn hoá
    txt = text.replace("\n", " ").replace("\r", " ")
    txt = re.sub(r"\s+", " ", txt).strip()
    # tìm CCCD: 9-12 chữ số
    cccd_m = re.search(r"\b\d{9,12}\b", txt)
    cccd = cccd_m.group(0) if cccd_m else None
    # tìm Họ tên: cố gắng tìm gần cụm "Họ tên" hoặc "TÊN"
    name = None
    m_name = re.search(r"(?:Họ tên|Họ & tên|HỌ TÊN|TÊN|TEN|Ho ten)[:\s]*([A-ZÀ-Ỹa-zà-ỹ\s\-]+?)\b(?=\s|$)", text)
    if m_name:
        name = m_name.group(1).strip()
    else:
        # fallback heuristic: tìm chuỗi có nhiều chữ (không phải số) dài hơn 4 ký tự
        parts = [p.strip() for p in re.split(r'[\n\r]', text) if p.strip()]
        for p in parts:
            # bỏ những phần nhiều số
            if len(re.sub(r'[^0-9]', '', p)) > len(p)*0.6:
                continue
            if len(p) > 6 and any(ch.isalpha() for ch in p):
                name = p
                break
    return {"cccd": cccd, "name": name, "raw": text}

# --------- MAIN LOOP (camera) ---------
def main():
    cap = cv2.VideoCapture(CAM_ID)
    if not cap.isOpened():
        print("❌ Không mở được camera. Kiểm tra CAM_ID.")
        return

    print("📷 Mở camera. Giữ thẻ CCCD trong khung. Nhấn 'c' để chụp thủ công, 'a' để auto-scan, 'q' để thoát.")
    auto_mode = False
    last_scan = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Lỗi đọc frame.")
            break

        orig, gray, closed = preprocess_for_detection(frame)
        card_pts = find_card_contour(closed)

        display = orig.copy()
        if card_pts is not None:
            # vẽ contour trên màn hình
            cv2.polylines(display, [card_pts.astype(int)], True, (0,255,0), 2)
            # small label
            cv2.putText(display, "Card candidate", (int(card_pts[0][0]), int(card_pts[0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.imshow("Camera - Press 'c' capture, 'a' auto, 'q' quit", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c') or (auto_mode and card_pts is not None and time.time() - last_scan > 1.5):
            # nếu có contour -> warp và OCR
            if card_pts is None:
                print("⚠️ Chưa phát hiện thẻ, thử chụp toàn khung.")
                crop = frame.copy()
            else:
                warp = four_point_transform(frame, card_pts)
                crop = warp

            # xử lý để OCR
            proc = enhance_card_for_ocr(crop)
            # EasyOCR chấp nhận numpy array BGR/gray. Dùng proc (binary) để OCR cũng ổn nhưng đôi khi dùng crop màu tốt hơn.
            try:
                # dùng color crop để OCR (thường tốt hơn)
                ocr_result = reader.readtext(crop, detail=0)
                if not ocr_result or len(" ".join(ocr_result).strip()) < 5:
                    # fallback dùng ảnh xử lý (th)
                    ocr_result = reader.readtext(proc, detail=0)
            except Exception as e:
                print("❌ Lỗi OCR:", e)
                ocr_result = []

            text = "\n".join(ocr_result)
            info = extract_fields_from_text(text)
            print("------ OCR RESULT ------")
            print(text)
            print("------ EXTRACT ------")
            print("CCCD:", info['cccd'])
            print("Họ tên:", info['name'])
            print("------------------------")

            # show cropped card + processed
            h1 = cv2.resize(crop, (600, int(600 * crop.shape[0] / crop.shape[1])))
            h2 = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)
            h2 = cv2.resize(h2, (600, int(600 * h2.shape[0] / h2.shape[1])))
            cv2.imshow("Cropped Card", h1)
            cv2.imshow("For OCR (processed)", h2)

            last_scan = time.time()

        elif key == ord('a'):
            auto_mode = not auto_mode
            print("Auto mode:", auto_mode)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
