from ultralytics import YOLO
import cv2
import time
import matplotlib.pyplot as plt
import requests

# ------------------ CONFIG ------------------
PUSHBULLET_API_KEY = "o.808n4pYqINnzephJ0vFZVZL4PvDIqs2t"
DANGEROUS_ANIMALS = ["Tiger"]

# ------------------ PUSHBULLET FUNCTION ------------------
def send_pushbullet_notification(message):
    url = "https://api.pushbullet.com/v2/pushes"
    headers = {
        "Access-Token": PUSHBULLET_API_KEY,
        "Content-Type": "application/json"
    }
    data = {
        "type": "note",
        "title": "⚠️ Animal Alert",
        "body": message
    }

    try:
        r = requests.post(url, json=data, headers=headers)
        if r.status_code == 200:
            print("✅ Pushbullet notification sent")
        else:
            print("❌ Pushbullet failed:", r.text)
    except Exception as e:
        print("❌ Pushbullet error:", e)

# ------------------ YOLO SETUP ------------------
model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

animal_start_time = {}
animal_total_time = {}
tiger_detected = False   # 🔥 IMPORTANT FLAG

# ------------------ DETECTION LOOP ------------------
print("📷 Camera started. Press 'q' to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    results = model(frame)
    boxes = results[0].boxes

    detected_animals = set()

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            detected_animals.add(label)

            if label not in animal_start_time:
                animal_start_time[label] = current_time
                animal_total_time.setdefault(label, 0)

            # 🔥 Detect tiger
            if label in DANGEROUS_ANIMALS:
                tiger_detected = True

    # Update time when animal disappears
    for animal in list(animal_start_time.keys()):
        if animal not in detected_animals:
            animal_total_time[animal] += current_time - animal_start_time[animal]
            del animal_start_time[animal]

    annotated_frame = results[0].plot()
    cv2.imshow("Animal Monitoring System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("🛑 Camera stopped by user")
        break

# ------------------ CLEANUP CAMERA ------------------
cap.release()
cv2.destroyAllWindows()

# ------------------ SEND NOTIFICATION AFTER CAMERA CLOSE ------------------
if tiger_detected:
    send_pushbullet_notification("Dangerous animal detected: TIGER")
else:
    print("ℹ No dangerous animal detected")

# ------------------ FINAL GRAPH ------------------
if animal_total_time:
    animals = list(animal_total_time.keys())
    times = list(animal_total_time.values())

    plt.figure()
    plt.bar(animals, times)
    plt.title("Animal Presence Time (seconds)")
    plt.ylabel("Time (s)")
    plt.xlabel("Animal")
    plt.show()

print("✅ Program finished successfully")
