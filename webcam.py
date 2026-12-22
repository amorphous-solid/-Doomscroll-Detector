
import cv2

# 1. Open laptop webcam
cap = cv2.VideoCapture(0)

# 2. Check webcam availability
if not cap.isOpened():
    print("Error: Could not access webcam!")
    exit()

print("Webcam started successfully!")
print("Press Q or ESC to close the camera.")

# 3. Create a full-screen window
window_name = "Doomscroll Detector"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# 4. Start capturing video
while True:

    # Capture a frame
    ret, frame = cap.read()

    # Check whether frame is captured
    if not ret:
        print("Error: Failed to capture frame!")
        break

    # 5. Flip video horizontally (mirror effect)
    frame = cv2.flip(frame, 1)

    # 6. Display webcam feed
    cv2.imshow(window_name, frame)

    # 7. Check keyboard input
    key = cv2.waitKey(1) & 0xFF

    # Exit when Q or ESC is pressed
    if key == ord('q') or key == 27:
        print("Closing webcam...")
        break

# 8. Release webcam resources
cap.release()

# 9. Close all OpenCV windows
cv2.destroyAllWindows()

print("Webcam closed successfully!")
