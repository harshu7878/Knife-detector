import pywhatkit as kit
import datetime

# === Configuration ===
phone_number = "+917599156310"   # 👈 yahan apna number daalna (receiver ka)
message = "Hello from Python! 🐍✨"
delay = 0  # seconds to wait before sending (browser load time)

# === Logic ===
now = datetime.datetime.now()
hour = now.hour
minute = now.minute + 1  # send after 1 minute

# sendwhatmsg parameters:
# (phone_no, message, time_hour, time_min, wait_time, tab_close, close_time)
kit.sendwhatmsg(
    phone_number,
    message,
    hour,
    minute,
    wait_time=delay,   # time to wait before pressing 'Enter'
    tab_close=True,    # tab will close automatically
    close_time=5       # after 5 sec of sending message
)