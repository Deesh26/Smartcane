from ultralytics import YOLO

# Load a YOLO11n-pose PyTorch model
model = YOLO("yolov8n.pt")

# Export the model
model.export(format="imx", data="coco8.yaml")  # exports with PTQ quantization by default

# Load the exported model
#imx_model = YOLO("yolo11n-pose_imx_model")

# Run inference
#results = imx_model("https://ultralytics.com/images/bus.jpg")