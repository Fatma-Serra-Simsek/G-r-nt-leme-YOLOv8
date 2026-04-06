import cv2
from ultralytics import YOLO

VIDEO_SOURCE = "sample_video.mp4"

MODEL_PATH = "yolov8n.pt"

VEHICLE_CLASSES = {
    2: "Araba",        # COCO sınıf 2 = car
    3: "Motorsiklet",  # COCO sınıf 3 = motorcycle
    5: "Otobüs",       # COCO sınıf 5 = bus
    7: "Kamyon",       # COCO sınıf 7 = truck
}

CONFIDENCE = 0.4

LINE_RATIO = 0.55

CLR_LINE    = (0, 220, 255)  # Sayım çizgisi rengi   → sarı-cyan
CLR_BOX     = (50, 205, 50)  # Henüz sayılmamış araç → yeşil
CLR_COUNTED = (0, 100, 255)  # Sayılmış araç         → turuncu
CLR_TEXT    = (255, 255, 255) # Yazı rengi            → beyaz
CLR_BG      = (20,  20,  20)  # Panel arka planı      → koyu siyah

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print("HATA: Video/kamera açılamadı!")
    exit()

total_count  = 0    
counted_ids  = set()
prev_centers = {}
mouse_x = 0
mouse_y = 0

def draw_button(frame, label, x, y, w, h, hover=False):
    color = (80, 80, 80) if not hover else (120, 120, 120)

    # İçi dolu dikdörtgen → butonun arka planı (-1 = içi dolu)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)

    # İnce kenarlık (1 piksel kalınlığında gri çerçeve)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 180), 1)

    tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
    tx = x + (w - tw) // 2   
    ty = y + (h + th) // 2   

    cv2.putText(frame, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_TEXT, 1, cv2.LINE_AA)


def in_button(mx, my, x, y, w, h):
    return x <= mx <= x + w and y <= my <= y + h
clicked = False  

def on_mouse(event, x, y, flags, param):
    global mouse_x, mouse_y, clicked
    mouse_x, mouse_y = x, y
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked = True

cv2.namedWindow("Araç Sayma - YOLOv8")
cv2.setMouseCallback("Araç Sayma - YOLOv8", on_mouse)
print("Başladı. [Q] veya ESC = çıkış.")

while True:

    click_this_frame = clicked
    clicked = False

    ret, frame = cap.read()
    if not ret:
        print("Video bitti.")
        break

    H, W = frame.shape[:2]
    line_y = int(H * LINE_RATIO)

    results = model.track(frame, persist=True, verbose=False,
                          conf=CONFIDENCE, classes=list(VEHICLE_CLASSES.keys()))[0]

    if results.boxes is not None:
        boxes = results.boxes  # Tespit edilen tüm kutular

        for box in boxes:

            if box.id is None:
                continue

            track_id = int(box.id[0])               
            cls_id   = int(box.cls[0])               
            label    = VEHICLE_CLASSES.get(cls_id, "Araç")  

            # Bounding box koordinatları: sol-üst (x1,y1) ve sağ-alt (x2,y2) köşeleri
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Kutunun merkez noktasını (centroid) hesapla
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

        
            already_counted = track_id in counted_ids  

            if track_id in prev_centers:
                prev_cy = prev_centers[track_id]  

                if not already_counted:
                    if (prev_cy < line_y <= cy) or (prev_cy > line_y >= cy):
                        counted_ids.add(track_id) 
                        total_count += 1            
                        already_counted = True

            prev_centers[track_id] = cy

            box_color = CLR_COUNTED if already_counted else CLR_BOX

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            tag = label
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), box_color, -1)

            cv2.putText(frame, tag, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_TEXT, 1, cv2.LINE_AA)

            cv2.circle(frame, (cx, cy), 4, box_color, -1)

   
    cv2.line(frame, (0, line_y), (W, line_y), CLR_LINE, 2)
    cv2.putText(frame, "SAYIM CIZGISI", (10, line_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLR_LINE, 1, cv2.LINE_AA)

    panel_w, panel_h = 310, 60

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)


    cv2.putText(frame, "GECEN ARAC SAYISI", (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1, cv2.LINE_AA)

    cv2.putText(frame, str(total_count), (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 200), 3, cv2.LINE_AA)

    btn_w, btn_h = 120, 40
    margin = 12

    btn_exit_x = W - btn_w - margin
    btn_exit_y = H - btn_h - margin

    hover_exit = in_button(mouse_x, mouse_y, btn_exit_x, btn_exit_y, btn_w, btn_h)

    draw_button(frame, "CIKIS  [Q]", btn_exit_x, btn_exit_y, btn_w, btn_h, hover_exit)

    if click_this_frame and hover_exit:
        break
    cv2.imshow("Araç Sayma - YOLOv8", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:  
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nProgram kapatıldı. Toplam geçen araç: {total_count}")
