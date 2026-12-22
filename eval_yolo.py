from ultralytics import YOLO

model = YOLO(r"C:\Users\hp\Desktop\sd-fp\PASTE_YOUR_REAL_BEST_PT_PATH_HERE")
metrics = model.val(data=r"C:\Users\hp\Desktop\sd-fp\PASTE_YOUR_REAL_YAML_PATH_HERE", imgsz=640, plots=True)

print("mAP50-95:", metrics.box.map)
print("mAP50:", metrics.box.map50)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)