from ultralytics import YOLO #ultralytics,YOLOv10的核心库
import torch
import cv2  #图像处理
import os  #寻找文件


model = YOLO(r"D:\AAAZYH\first22222222222222222\my\cat\runs\detect\fruit_train-5\weights\best.pt")                                                  #训练40轮，调整图片的尺寸为480，初始学习率0.02，开启了数据增强，一次学两张图片，训练结果存放在fruit_train里面
#results = model.train(data=r"D:\AAAZYH\first22222222222222222\my\cat\catordog_config.yaml",epochs=30,imgsz=480,lr0=0.02,augment=True,batch=2,name="fruit_train")
#print("正在识别当中")
results = model.predict(source=r"D:\AAAZYH\first22222222222222222\my\cat\prd",save=True,conf=0.3)#开始识别我保存好的测试文件，并将识别度大于0.3的数据结果显示

print("识别完成！")
for cad_result in results:
    for detection in cad_result.boxes:
        cad =cad_result.names[int(detection.cls)]
        confidence =round(detection.conf.item(),2)
        print(f"检测到：{cad},置信度:{confidence}")

result_path = os.path.join(os.getcwd(), 'runs/detect/predict')
print(f"结果图保存在：{result_path}")

