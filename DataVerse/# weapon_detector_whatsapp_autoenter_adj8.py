# weapon_detector_whatsapp_autoenter_adjusted.py
from ultralytics import YOLO
import cv2
import time
import mysql.connector
import pywhatkit as kit
import datetime
import re
import pyautogui
import os
import threading

# -------------------------
# Config (tweak these)
# -------------------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "user_data_db"
}
YOLO_MODEL_PATH = "yolo11m.pt"
COOLDOWN_SEC = 30                 # ignore new triggers for 30 seconds
WAIT_TIME_WHATSAPP = 8            # increased wait_time so message fully types
POST_SEND_WAIT = 2                # wait after pressing Enter before attempting to close tab
INTER_MESSAGE_PAUSE = 8           # pause between recipients
USE_INSTANT = True                # using sendwhatmsg_instantly (no scheduling)
MAX_CLOSE_ATTEMPTS = 3            # try Ctrl+W up to this many times if tab still open
SEND_IN_THREAD = True             # send messages in background thread (detection continues)

os.makedirs("images", exist_ok=True)

# -------------------------
# Helpers
# -------------------------
def normalize_phone(number: str) -> str:
    s = re.sub(r"[^\d+]", "", number or "")
    digits = re.sub(r"\D", "", s)
    if s.startswith("+"):
        return "+" + digits
    if len(digits) == 10:
        return "+91" + digits
    return s

def fetch_contacts_and_emails():
    contacts = []
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute("SELECT contact, email FROM users")
        for contact, email in cursor.fetchall():
            norm = normalize_phone(contact)
            if norm:
                contacts.append((norm, email or ""))
        conn.close()
    except mysql.connector.Error as e:
        print("DB error:", e)
    return contacts

def build_message(email: str):
    # NOTE: removed snapshot/file path from message as requested
    return (f"There is a person carrying weapons at Kiet Ghaziabad; we send the information about the matter "
            f"involves photo, video to your gmail: {email}")

def robust_close_tab(max_attempts=MAX_CLOSE_ATTEMPTS):
    """
    Try to close current browser tab robustly by sending Ctrl+W multiple times with small sleeps.
    On macOS replace 'ctrl' with 'command' if needed.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            pyautogui.hotkey('ctrl', 'w')
            time.sleep(0.5)  # small sleep to allow tab to close
        except Exception as e:
            print(f"Warning: close tab attempt {attempt} failed: {e}")
        # we can't reliably check if tab closed without checking browser UI; we'll just attempt multiple times

def auto_send_whatsapp(contacts_emails):
    """
    Automatically opens chat, waits WAIT_TIME_WHATSAPP seconds, then presses Enter via pyautogui,
    then closes tab robustly. No snapshot path in message.
    """
    for idx, (phone, email) in enumerate(contacts_emails, start=1):
        msg = build_message(email)
        print(f"[{idx}/{len(contacts_emails)}] Sending to {phone} ...")
        try:
            if not re.match(r"^\+\d{10,15}$", phone):
                print(" -> Invalid phone format, skipping:", phone)
                continue

            # Use pywhatkit to open the chat and type the message (but we won't let it close the tab)
            kit.sendwhatmsg_instantly(phone, msg, wait_time=WAIT_TIME_WHATSAPP, tab_close=False, close_time=3)
            # small buffer then press Enter to send
            time.sleep(1)
            pyautogui.press('enter')
            # wait for message to actually send
            time.sleep(POST_SEND_WAIT)
            # attempt to close tab robustly
            robust_close_tab()
            print(" -> Sent and attempted to close tab.")
        except Exception as e:
            print(" -> Failed for", phone, ":", e)

        # polite pause between recipients so browser and WhatsApp web stabilize
        time.sleep(INTER_MESSAGE_PAUSE)

# -------------------------
# YOLO + detection loop
# -------------------------
print("Loading YOLO model...")
model = YOLO(YOLO_MODEL_PATH)
class_names = model.names
print("Model loaded. Starting webcam...")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("Could not open webcam.")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_alert = 0.0

def notify_contacts_now():
    contacts = fetch_contacts_and_emails()
    if not contacts:
        print("No contacts found in DB to notify.")
        return
    print(f"Notifying {len(contacts)} contacts...")
    auto_send_whatsapp(contacts)
    print("Notification sending finished.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break

        results = model(frame, verbose=False)
        detections = results[0].boxes
        found = False
        classified_name = None

        for box in detections:
            cls_id = int(box.cls[0])
            cls_name = class_names[cls_id].lower()
            if cls_name in ("knife", "gun"):
                found = True
                classified_name = cls_name
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                color = (0,0,255) if cls_name=="knife" else (255,0,0)
                cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)
                cv2.putText(frame, cls_name, (xyxy[0], xyxy[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                break

        now_ts = time.time()
        if found and (now_ts - last_alert) >= COOLDOWN_SEC:
            last_alert = now_ts
            print(f"⚠️ {classified_name} detected! Triggering notifications...")
            # Optionally run sending in background so detection continues
            if SEND_IN_THREAD:
                threading.Thread(target=notify_contacts_now, daemon=True).start()
            else:
                notify_contacts_now()
        elif found:
            remaining = int(COOLDOWN_SEC - (now_ts - last_alert))
            print(f"Detected {classified_name} but cooldown active ({remaining}s left).")

        cv2.imshow("Weapon Detection", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            print("Exit requested by user.")
            break

except KeyboardInterrupt:
    print("Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Program terminated.")
