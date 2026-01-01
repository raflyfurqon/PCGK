from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename
from datetime import datetime

# ======================= BASE DIR =======================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ======================= FLASK INIT =====================
app = Flask(
    __name__,
    static_folder='static',
    static_url_path='/static'
    
)
print("STATIC FOLDER:", app.static_folder)
print("STATIC URL:", app.static_url_path)

# ======================= CONFIG =========================
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
RESULT_FOLDER = os.path.join(BASE_DIR, 'results')
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ======================= LOAD YOLO SEG ==================
model = YOLO("yolov8n-seg.pt")

# ======================= UTIL ===========================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ======================= YOLO SEG + EDGE =================
def detect_oranges(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (640, 640))
    original = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    results = model(img, conf=0.4)

    result_img = original.copy()
    edge_img = np.zeros_like(gray)
    mask_total = np.zeros(img.shape[:2], dtype=np.uint8)

    fruits = []
    count = 0

    for r in results:
        if r.masks is None:
            continue

        masks = r.masks.data.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()

        for i in range(len(masks)):
            mask = (masks[i] * 255).astype(np.uint8)
            area = cv2.countNonZero(mask)

            if area < 1500:
                continue

            count += 1
            mask_total = cv2.bitwise_or(mask_total, mask)

            # EDGE DETECTION
            masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
            edges = cv2.Canny(masked_gray, 60, 150)
            edge_img = cv2.bitwise_or(edge_img, edges)

            # CONTOUR
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                cv2.drawContours(result_img, [c], -1, (0, 255, 0), 2)

            # VISUALIZATION
            color = np.random.randint(0, 255, size=3).tolist()
            colored_mask = np.zeros_like(img)
            colored_mask[mask > 0] = color
            result_img = cv2.addWeighted(result_img, 1.0, colored_mask, 0.4, 0)

            x1, y1, x2, y2 = map(int, boxes[i])
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                result_img,
                str(count),
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            fruits.append({
                'number': count,
                'area': int(area),
                'confidence': round(float(scores[i]), 2),
                'position': [int(x1), int(y1)]
            })

    # ======================= SAVE RESULTS ==================
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    paths = {
        'original': os.path.join(RESULT_FOLDER, f'original_{ts}.jpg'),
        'mask': os.path.join(RESULT_FOLDER, f'mask_{ts}.jpg'),
        'edges': os.path.join(RESULT_FOLDER, f'edges_{ts}.jpg'),
        'result': os.path.join(RESULT_FOLDER, f'result_{ts}.jpg')
    }

    cv2.imwrite(paths['original'], original)
    cv2.imwrite(paths['mask'], mask_total)
    cv2.imwrite(paths['edges'], edge_img)
    cv2.imwrite(paths['result'], result_img)

    return count, fruits, paths


# ======================= ROUTES =========================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify(success=False, error="File tidak ditemukan")

    file = request.files['file']
    if not allowed_file(file.filename):
        return jsonify(success=False, error="Format file tidak valid")

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    count, fruits, images = detect_oranges(path)

    return jsonify(
        success=True,
        count=count,
        fruits=fruits,
        images={k: f"/results/{os.path.basename(v)}" for k, v in images.items()}
    )


@app.route('/results/<filename>')
def results(filename):
    return send_file(os.path.join(RESULT_FOLDER, filename))


# ======================= MAIN ===========================
if __name__ == '__main__':
    app.run(debug=True)