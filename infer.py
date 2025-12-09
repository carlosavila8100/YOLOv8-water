import cv2
import numpy as np
from ultralytics import YOLO

from utils import calculate_fill_percentage, classify_level

MODEL_PATH = "runs/segment/train_liquid_seg/weights/best.pt"


def main():
    print("Cargando modelo...")
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("No se pudo abrir la cámara.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, verbose=False)[0]

        if results.masks is not None:
            masks = results.masks.data.cpu().numpy()
        else:
            masks = []

        if len(masks) > 0:
            areas = [np.sum(m) for m in masks]
            idx = int(np.argmax(areas))
            mask_bottle = masks[idx]

            h = mask_bottle.shape[0]
            w = mask_bottle.shape[1]

            mask_liquid = np.zeros_like(mask_bottle)
            mask_liquid[int(h * 0.45) :, :] = mask_bottle[int(h * 0.45) :, :]

            percent = calculate_fill_percentage(mask_liquid, mask_bottle)
            level = classify_level(percent)

            percent_text = f"{percent * 100:.1f}%  → {level}"
            cv2.putText(
                frame,
                percent_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            mask_vis = (mask_bottle * 255).astype(np.uint8)
            mask_vis = cv2.applyColorMap(mask_vis, cv2.COLORMAP_JET)
            mask_vis = cv2.addWeighted(frame, 0.6, mask_vis, 0.4, 0)

            cv2.imshow("Segmentación", mask_vis)
        else:
            cv2.imshow("Segmentación", frame)

        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
