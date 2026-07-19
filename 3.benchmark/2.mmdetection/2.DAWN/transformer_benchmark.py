from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules

# 1. 初始化模块 (这是必须的，否则模型读不到配置)
register_all_modules()

def run_training(config_path):
    # 读取你之前写的那些配置文件
    cfg = Config.fromfile(config_path)
    
    # 2. 这里的 work_dir 是为了防止不同模型训练权重互相覆盖
    # 给模型名称加个标记
    model_name = config_path.split('/')[-1].split('.')[0]
    cfg.work_dir = f'./work_dirs/{model_name}'
    
    # 3. 强制覆盖/确认关键的硬件资源分配 (再次确保 Windows 稳健性)
    # 不要在配置文件里写死路径，在这里动态注入，代码更健壮
    cfg.train_dataloader.num_workers = 1
    cfg.val_dataloader.num_workers = 1
    cfg.test_dataloader.num_workers = 1

    # # --- 新增断点续训逻辑 ---
    # cfg.resume = True
    # # 强制指定它去读取你刚刚跑完的 30 epoch 的权重
    # cfg.load_from = f'./work_dirs/{model_name}/epoch_30.pth' 
    # ------------------------
    
    # 4. 构建 Runner 并启动
    runner = Runner.from_cfg(cfg)
    runner.train()

# 执行测试
if __name__ == '__main__':
    # 替换为你正在跑的那个模型的配置文件路径
    run_training('dino_ua.py')