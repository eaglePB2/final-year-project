import argparse
import os
from mmengine.config import Config
from mmengine.runner import Runner

def parse_args():
    parser = argparse.ArgumentParser(description='Train an MMDetection model')
    parser.add_argument('config', help='Path to the train config file (e.g., ../configs/mmdetection/cascade-rcnn_ua_baseline.py)')
    parser.add_argument('--work-dir', help='Directory to save logs and models', default='../outputs/mmdetection')
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"[-] Loading MMDetection configuration from: {args.config}")
    cfg = Config.fromfile(args.config)
    
    # 动态拼接输出目录：outputs/mmdetection/配置文件名
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    cfg.work_dir = os.path.join(args.work_dir, config_name)
    
    print(f"[-] Initializing Runner. Output directory set to: {cfg.work_dir}")
    # 框架引擎接管一切
    runner = Runner.from_cfg(cfg)
    
    print("[*] Starting training...")
    runner.train()

if __name__ == '__main__':
    main()