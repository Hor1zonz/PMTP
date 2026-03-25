import safetensors
import argparse
import os
from pathlib import Path

def print_safetensors_keys(file_path):
    """
    读取单个safetensors文件并打印所有键名
    兼容不同版本的safetensors库
    
    参数:
        file_path (str/Path): safetensors文件的路径
    """
    file_path = Path(file_path)
    # 检查文件是否存在
    if not file_path.exists():
        print(f"❌ 错误：文件 {file_path} 不存在！")
        return
    
    # 检查文件后缀是否为safetensors
    if file_path.suffix != ".safetensors":
        print(f"⚠️  警告：文件 {file_path.name} 后缀不是.safetensors，跳过该文件！")
        return
    
    try:
        # 优先尝试PyTorch框架模式读取
        with safetensors.safe_open(str(file_path), framework="pt") as f:
            all_keys = f.keys()
            # 打印当前文件的键名信息
            print(f"\n📄 【{file_path.name}】中的所有键名：")
            print("-" * 60)
            for idx, key in enumerate(all_keys, 1):
                print(f"{idx:3d}. {key}")
            print("-" * 60)
            print(f"📊 总计 {len(all_keys)} 个键\n")
            
    except Exception as e:
        # 兜底：无框架模式读取
        try:
            with safetensors.safe_open(str(file_path)) as f:
                all_keys = f.keys()
                print(f"\n📄 【{file_path.name}】中的所有键名（无框架模式）：")
                print("-" * 60)
                for idx, key in enumerate(all_keys, 1):
                    print(f"{idx:3d}. {key}")
                print("-" * 60)
                print(f"📊 总计 {len(all_keys)} 个键\n")
        except Exception as e2:
            print(f"❌ 读取文件 {file_path} 时出错：{e2}\n")

def scan_safetensors_folder(folder_path):
    """
    扫描文件夹中所有safetensors文件并逐个解析
    
    参数:
        folder_path (str/Path): 模型文件夹路径
    """
    folder_path = Path(folder_path)
    # 检查文件夹是否存在
    if not folder_path.is_dir():
        print(f"❌ 错误：文件夹 {folder_path} 不存在或不是合法文件夹！")
        return
    
    # 递归查找所有.safetensors文件（包括子文件夹）
    safetensors_files = list(folder_path.rglob("*.safetensors"))
    
    if not safetensors_files:
        print(f"⚠️  警告：文件夹 {folder_path} 中未找到任何.safetensors文件！")
        return
    
    # 打印扫描结果概览
    print(f"✅ 成功扫描到 {len(safetensors_files)} 个safetensors文件：")
    for i, file in enumerate(safetensors_files, 1):
        print(f"   {i}. {file.relative_to(folder_path)}")
    print("\n" + "="*80 + "\n")
    
    # 逐个解析每个文件
    for file in safetensors_files:
        print_safetensors_keys(file)

if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="扫描模型文件夹并打印所有safetensors分片文件的键名")
    parser.add_argument("path", type=str, help="可以是单个safetensors文件路径，也可以是模型文件夹路径")
    args = parser.parse_args()
    
    input_path = Path(args.path)
    # 判断输入路径是文件还是文件夹
    if input_path.is_file():
        # 单个文件模式
        print_safetensors_keys(input_path)
    elif input_path.is_dir():
        # 文件夹模式（支持分片）
        scan_safetensors_folder(input_path)
    else:
        print(f"❌ 错误：路径 {input_path} 既不是文件也不是文件夹！")