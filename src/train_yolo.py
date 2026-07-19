import argparse
import os
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description='Train a YOLO model')
    parser.add_argument('model', help='Path to initial weights (e.g., yolov8m.pt or path to your baseline best.pt)')
    parser.add_argument('data', help='Path to data yaml (e.g., ../configs/ultralytics/ua_detrac_data.yaml)')
    parser.add_argument('--project', help='Project output directory', default='../outputs/ultralytics')
    parser.add_argument('--name', help='Name of this experiment run (e.g., yolov8m_ua_baseline)', required=True)
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"[-] Loading YOLO model from: {args.model}")
    model = YOLO(args.model)
    
    print(f"[-] Starting training with data: {args.data}")
    # 让 YOLO 引擎接管，强制指定输出路径以对齐你的架构
    model.train(
        data=args.data,
        epochs=args.epochs,
        project=args.project,
        name=args.name,
        exist_ok=True # 允许覆盖以方便反复调试
    )

if __name__ == '__main__':
    main()