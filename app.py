import torch
import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
import os

# 加载预训练模型
model = YOLO("E:/Python-Projects/ultralytics-main/runs/train/train_result3/weights/best.pt")

def detect_image(image):
    if image is None:
        return None
    
    # 使用YOLO模型进行预测
    results = model(image)
    
    # 在图像上绘制预测框
    return results[0].plot()

def detect_video(video_path):
    if video_path is None:
        return None
        
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    # 获取视频信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # 创建临时输出视频文件
    temp_output = "output_temp.mp4"
    out = cv2.VideoWriter(temp_output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        # 使用YOLO进行检测
        results = model(frame)
        annotated_frame = results[0].plot()
        
        # 写入帧
        out.write(annotated_frame)
        
    # 释放资源
    cap.release()
    out.release()
    
    return temp_output

# 创建Gradio界面
with gr.Blocks(title="基于YOLOv11的交通信号标志类识别检测系统") as demo:
    gr.Markdown("""
    # 🔍 基于YOLOv11的交通信号标志类识别检测系统
    
    ## 使用说明：
    1. 选择"图片检测"或"视频检测"标签页
    2. 上传图片或视频文件
    3. 点击"开始检测"按钮
    4. 等待系统处理并显示结果
    """)
    
    with gr.Tabs():
        with gr.Tab("图片检测"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(type="numpy", label="上传图片")
                    image_button = gr.Button("开始检测", variant="primary")
                with gr.Column():
                    image_output = gr.Image(type="numpy", label="检测结果")
            image_button.click(
                fn=detect_image,
                inputs=image_input,
                outputs=image_output
            )
            
        with gr.Tab("视频检测"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="上传视频")
                    video_button = gr.Button("开始检测", variant="primary")
                with gr.Column():
                    video_output = gr.Video(label="检测结果")
            video_button.click(
                fn=detect_video,
                inputs=video_input,
                outputs=video_output
            )

if __name__ == "__main__":
    demo.launch(share=True) 