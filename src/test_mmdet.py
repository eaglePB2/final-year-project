# /workspace/src/test_mmdet.py
import argparse
import os

from ultralytics import cfg
from mmengine.config import Config
from mmengine.runner import Runner

def parse_args():
    parser = argparse.ArgumentParser(description='MMDet Pure Testing Pipeline')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('--work-dir', help='Directory to save logs and models', default='../outputs/mmdetection')
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"[-] Loading MMDetection configuration from: {args.config}")
    cfg = Config.fromfile(args.config)
    
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    cfg.work_dir = os.path.join(args.work_dir, config_name)

    print(f"[-] Initializing Runner. Output directory set to: {cfg.work_dir}")

    runner = Runner.from_cfg(cfg)

    print("[*] Starting testing...")
    runner.test()

if __name__ == '__main__':
    main()