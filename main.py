import cv2 as cv
import numpy as np
from ultralytics import YOLO

cap = cv.VideoCapture("deerVid.mp4")

dogs = cv.imread("dogs.jpg")
if dogs is None:
    raise SystemExit("Couldn't load dog.jpg, check the path")

model = YOLO("best.pt")
img = np.zeros((512, 512, 3), dtype=np.uint8)
# fps = cap.get(cv.CAP_PROP_FPS) or 30.0
# speed_factor = 0.5

# delay_ms = max(1, int(1000 / (fps * speed_factor)))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

    
    frame = cv.flip(frame, 1)
    
    rect = cv.rectangle(img, (100, 100), (400, 400), (0, 255, 0), 2)

    yolo = model.predict(frame, conf=0.25, verbose=False)
    cv.imshow("yolo", yolo[0].plot())

    cv.imshow("img", img)
    cv.imshow("frame", frame)



    ### double checker thingy
    if cv.waitKey(30) & 0xFF == ord("d"):
        break

cap.release()
cv.destroyAllWindows()