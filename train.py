# 模型配置文件
model_yaml_path = r"E:/Python-Projects/ultralytics-main/ultralytics/cfg/models/11/yolo11.yaml"
# 数据集配置文件
data_yaml_path = r'E:/Python-Projects/ultralytics-main/yolov11_dataset/dataset.yaml'

import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(model_yaml_path)
    # 类似某个改进的yaml文件名称为yolov11-XXX.yaml那么如果想使用其它版本就把上面的名称改为yolov11l-XXX.yaml即可（改的是上面YOLO中间的名字不是配置文件的）！
    model.train(data=data_yaml_path,
                # 如果大家任务是其它的'ultralytics/cfg/default.yaml'找到这里修改task可以改成detect, segment, classify, pose
                cache=False,
                imgsz=640,
                epochs=50,
                batch=32,
                workers=1,
                device='0',
                optimizer='SGD',                 
                amp=True,  
                project='runs/train',
                name='train_result',
                )

