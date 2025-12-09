from ultralytics import YOLO


def main():
    print("Entrenando modelo YOLOv8-seg...")

    model = YOLO("yolov8n-seg.pt")

    model.train(
        data="/home/cavila/ferxxoproject/data.yaml",
        epochs=80,
        imgsz=640,
        batch=8,
        workers=4,
        device=0,
        name="train_liquid_seg",
        project="runs/segment",
        pretrained=True,
    )

    print("Entrenamiento terminado.")


if __name__ == "__main__":
    main()
