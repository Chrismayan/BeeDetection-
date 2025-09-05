import torch
print(f"CUDA是否可用: {torch.cuda.is_available()}") # 输出应为True
print(f"可用的GPU数量: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"当前GPU设备: {torch.cuda.current_device()}")
    print(f"GPU设备名称: {torch.cuda.get_device_name(0)}")