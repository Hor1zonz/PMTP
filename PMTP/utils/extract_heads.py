import os
import torch
from safetensors.torch import save_file, load_file
from transformers import AutoConfig

def split_qwen3vl_mtp_heads(model_path, dir_a, dir_b):
    """
    精准拆分Qwen3VL模型参数：
    - A文件夹：保存除mtp_heads外的所有参数（model、lm_head等）
    - B文件夹：仅保存mtp_heads的参数（重命名为lm_heads.0/1/2）
    """
    # 1. 创建目标文件夹
    os.makedirs(dir_a, exist_ok=True)
    os.makedirs(dir_b, exist_ok=True)
    
    # 2. 加载所有权重文件（最稳妥的方式，避免模型加载问题）
    print(f"===== 加载模型权重: {model_path} =====")
    model_state_dict = {}
    
    # 遍历文件夹下所有safetensors文件
    for filename in os.listdir(model_path):
        if filename.endswith(".safetensors"):
            file_path = os.path.join(model_path, filename)
            print(f"加载文件: {filename}")
            weights = load_file(file_path)
            model_state_dict.update(weights)
    
    print(f"总参数数量: {len(model_state_dict)}")
    
    # 3. 精准筛选参数（只针对mtp_heads）
    weights_a = {}  # 除mtp_heads外的所有参数
    weights_b = {}  # 仅mtp_heads参数（重命名）
    
    # 定义mtp_heads的参数前缀（精准匹配）
    mtp_prefix = "mtp_heads."
    print(f"\n===== 筛选mtp_heads参数 =====")
    
    for key, value in model_state_dict.items():
        if key.startswith(mtp_prefix):
            # 重命名：mtp_heads.x.weight -> lm_heads.x.weight
            new_key = key.replace(mtp_prefix, "lm_heads.")
            weights_b[new_key] = value
            print(f"✅ 拆分: {key} -> {new_key}")
        else:
            weights_a[key] = value
    
    # 4. 验证mtp_heads参数数量（和你的模型架构匹配：3个Linear，各1个weight参数）
    print(f"\n===== 拆分结果验证 =====")
    print(f"A文件夹（主体参数）: {len(weights_a)} 个参数")
    print(f"B文件夹（mtp_heads）: {len(weights_b)} 个参数")
    
    # 检查是否找到mtp_heads参数
    if len(weights_b) == 0:
        raise ValueError("❌ 未找到mtp_heads相关参数！请检查参数名是否正确")
    
    # 验证总数匹配
    assert len(model_state_dict) == len(weights_a) + len(weights_b), \
        f"❌ 参数总数不匹配！原始: {len(model_state_dict)}, 拆分: {len(weights_a)+len(weights_b)}"
    
    # 5. 保存参数（保持safetensors格式）
    # 保存A文件夹（主体参数）
    a_save_path = os.path.join(dir_a, "model.safetensors")
    save_file(weights_a, a_save_path)
    # 保存config文件，保证A文件夹模型完整性
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.save_pretrained(dir_a)
    print(f"\n✅ A文件夹保存完成: {a_save_path}")
    
    # 保存B文件夹（仅mtp_heads）
    b_save_path = os.path.join(dir_b, "model.safetensors")
    save_file(weights_b, b_save_path)
    print(f"✅ B文件夹保存完成: {b_save_path}")
    
    # 6. 打印最终结果
    print(f"\n===== 拆分完成 ======")
    print(f"📁 A文件夹（模型主体）: {dir_a}")
    print(f"  - 包含：model（视觉+语言）、lm_head 等所有参数（除mtp_heads）")
    print(f"  - 参数数量：{len(weights_a)}")
    print(f"\n📁 B文件夹（仅mtp_heads）: {dir_b}")
    print(f"  - 包含：3个Linear层的权重（重命名为lm_heads.0/1/2）")
    print(f"  - 参数数量：{len(weights_b)}")

# ------------------------------
# 使用示例
# ------------------------------
if __name__ == "__main__":
    # 配置路径（替换为你的实际路径）
    MODEL_PATH = "/root/paddlejob/workspace/env_xiangle/models/v3_A800"
    DIR_A = "/root/paddlejob/workspace/env_xiangle/models/A800_model"  # 保存模型主体（model、lm_head等）
    DIR_B = "/root/paddlejob/workspace/env_xiangle/models/A800_heads"  # 仅保存mtp_heads（重命名为lm_heads）
    
    # 执行拆分
    split_qwen3vl_mtp_heads(MODEL_PATH, DIR_A, DIR_B)