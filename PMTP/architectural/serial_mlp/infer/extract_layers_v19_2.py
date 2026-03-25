import os
import shutil
import glob
from safetensors.torch import save_file, load_file
from transformers import AutoConfig

def split_qwen3vl_mtp_full(model_path, dir_a, dir_b):
    """
    Qwen3VL MTP 完整拆分工具（修正版）：
    - A文件夹：主模型（除去 mtp_* 参数，保留 lm_head）
    - B文件夹：MTP 模块（包含 5 个 mtp_* 参数、lm_head 和 embed_tokens）
    """
    # 1. 创建目标文件夹
    os.makedirs(dir_a, exist_ok=True)
    os.makedirs(dir_b, exist_ok=True)
    
    print(f"===== 1. 加载模型权重: {model_path} =====")
    model_state_dict = {}
    
    # 扫描并加载所有权重
    files = glob.glob(os.path.join(model_path, "*.safetensors"))
    if not files:
        raise FileNotFoundError(f"❌ 目录 {model_path} 中未找到 .safetensors 文件")
        
    for file_path in files:
        print(f"Loading: {os.path.basename(file_path)} ...")
        weights = load_file(file_path)
        model_state_dict.update(weights)
    
    total_params = len(model_state_dict)
    print(f"📊 总参数数量 (Keys): {total_params}")
    
    # 2. 参数筛选
    weights_a = {}  # 主模型（不含mtp_*，包含lm_head和embed_tokens）
    weights_b = {}  # MTP 模块（包含5个mtp_*、lm_head和embed_tokens）
    
    # 定义 MTP 相关的参数前缀
    mtp_prefixes = [
        "mtp_norm_embed.",
        "mtp_norm_hidden.",
        "mtp_post_norm.",
        "mtp_projector.",
        "mtp_layers."
    ]
    
    print(f"\n===== 2. 开始拆分 MTP 参数 =====")
    
    mtp_params_count = {prefix: 0 for prefix in mtp_prefixes}
    lm_head_count = 0
    embed_tokens_count = 0
    main_model_count = 0
    
    for key, value in model_state_dict.items():
        # Case 1: 处理 lm_head（A 和 B 都要保存）
        if key.startswith("lm_head."):
            weights_a[key] = value
            weights_b[key] = value
            lm_head_count += 1
            
        # Case 2: 处理 embed_tokens（A 和 B 都要保存）
        # 注意：embed_tokens 可能在 model.language_model.embed_tokens 或直接在根层级
        elif "embed_tokens.weight" in key:
            weights_a[key] = value
            weights_b[key] = value
            embed_tokens_count += 1
            
        # Case 3: 处理 5 个 MTP 参数（只存到 B）
        elif any(key.startswith(prefix) for prefix in mtp_prefixes):
            weights_b[key] = value
            # 统计各类 MTP 参数
            for prefix in mtp_prefixes:
                if key.startswith(prefix):
                    mtp_params_count[prefix] += 1
                    break
            
        # Case 4: 其他主模型参数（只存到 A）
        else:
            weights_a[key] = value
            main_model_count += 1
    
    # 3. 结果验证
    print(f"\n===== 拆分统计 =====")
    print(f"✅ 主模型 (A) 参数: {len(weights_a)}")
    print(f"   - 主模型参数: {main_model_count}")
    print(f"   - lm_head: {lm_head_count}")
    print(f"   - embed_tokens: {embed_tokens_count}")
    print(f"\n✅ MTP 模块 (B) 参数: {len(weights_b)}")
    print(f"   - lm_head: {lm_head_count}")
    print(f"   - embed_tokens: {embed_tokens_count}")
    for prefix in mtp_prefixes:
        if mtp_params_count[prefix] > 0:
            print(f"   - {prefix.rstrip('.')}: {mtp_params_count[prefix]}")
    
    total_mtp_params = sum(mtp_params_count.values())
    print(f"\n   MTP 总参数数: {total_mtp_params}")
    
    # 验证关键组件
    if total_mtp_params == 0:
        raise ValueError("❌ 错误：未找到任何 mtp_* 参数，请检查模型文件！")
    if embed_tokens_count == 0:
        print("⚠️ 警告：未找到 embed_tokens 参数！")
        print("   请检查参数名是否为: model.language_model.embed_tokens.weight")

    # 4. 保存权重文件
    print(f"\n===== 3. 保存 Safetensors =====")
    
    # 保存 A (Main Model + lm_head + embed_tokens)
    save_path_a = os.path.join(dir_a, "model.safetensors")
    save_file(weights_a, save_path_a)
    print(f"💾 A文件夹保存完成: {save_path_a}")
    
    # 保存 B (MTP Module + lm_head + embed_tokens)
    save_path_b = os.path.join(dir_b, "model.safetensors")
    save_file(weights_b, save_path_b)
    print(f"💾 B文件夹保存完成: {save_path_b}")

    # 5. 处理 Config 和 tokenizer (确保 A 文件夹可用)
    print(f"\n===== 4. 迁移配置文件 =====")
    try:
        # 保存 config 到 A
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        config.save_pretrained(dir_a)
        
        # 复制 tokenizer 等文件到 A (让 A 成为一个完整可用的模型)
        extensions = ['*.json', '*.txt', '*.py']
        for ext in extensions:
            for file in glob.glob(os.path.join(model_path, ext)):
                shutil.copy(file, dir_a)
        print(f"✅ 配置文件和 Tokenizer 已复制到: {dir_a}")
        
    except Exception as e:
        print(f"⚠️ 警告: 配置文件迁移部分出错 ({e})，可能需要手动复制 json 文件。")

    # 6. 打印 B 文件夹的参数列表（用于调试）
    print(f"\n===== 5. B 文件夹参数列表 (前20个) =====")
    b_keys = list(weights_b.keys())
    for i, key in enumerate(b_keys[:20]):
        print(f"   {i+1}. {key}")
    if len(b_keys) > 20:
        print(f"   ... 还有 {len(b_keys) - 20} 个参数")

    print(f"\n✨ 全部完成！")
    print(f"  A -> {dir_a} (主模型 + lm_head + embed_tokens)")
    print(f"  B -> {dir_b} (5个MTP参数 + lm_head + embed_tokens)")

# ------------------------------
# 执行入口
# ------------------------------
if __name__ == "__main__":
    # 配置你的路径
    MODEL_PATH = "/root/paddlejob/workspace/env_xiangle/zcx/model/v19_5"
    DIR_A = "/root/paddlejob/workspace/env_xiangle/zcx/model/v19_5_model"       # 主模型
    DIR_B = "/root/paddlejob/workspace/env_xiangle/zcx/model/v19_5_heads"  # MTP 完整模块
    
    split_qwen3vl_mtp_full(MODEL_PATH, DIR_A, DIR_B)