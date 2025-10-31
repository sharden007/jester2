import cv2
import os

gesture_classes = ['fist', 'five', 'none', 'okay', 'peace', 'rad', 'straight', 'thumbs']
data_dir = os.path.join('..', 'src', 'data', 'train')
os.makedirs(data_dir, exist_ok=True)

# Create directories for each gesture class
for gesture in gesture_classes:
    gesture_path = os.path.join(data_dir, gesture)
    os.makedirs(gesture_path, exist_ok=True)

print('Press SPACE to capture an image, ESC to quit.')

for gesture in gesture_classes:
    print(f'Collecting images for gesture: {gesture}')
    cap = cv2.VideoCapture(0)
    count = 0
    gesture_path = os.path.join(data_dir, gesture)
    while True:
        ret, frame = cap.read()
        if not ret:
            print('Failed to grab frame')
            break
        # Draw ROI rectangle
        x, y, w, h = 200, 100, 256, 256
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f'Gesture: {gesture} | Image: {count+1}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Collect Gesture Images', frame)
        k = cv2.waitKey(1)
        if k%256 == 27:  # ESC pressed
            print('Escape hit, closing...')
            break
        elif k%256 == 32:  # SPACE pressed
            roi = frame[y:y+h, x:x+w]
            img_name = f'{count+1:04d}.png'
            cv2.imwrite(os.path.join(gesture_path, img_name), roi)
            print(f'{img_name} saved to {gesture_path}')
            count += 1
    cap.release()
    cv2.destroyAllWindows()
    print(f'Finished collecting for {gesture}. Move to the next gesture.')

print('Image collection complete!')
