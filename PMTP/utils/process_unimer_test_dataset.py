import os
import json
import random
import shutil

# ================= 配置区域 =================

# 原始数据集的根目录
dataset_root = "UniMER-Test" 

# 输出目录
output_dir = "Merged_Test_Set"
output_img_dir = os.path.join(output_dir, "test_img")
output_jsonl = os.path.join(output_dir, "labels.jsonl")

# 定义子集映射关系：txt文件名 -> 文件夹名(同时也是jsonl中的路径前缀)
subsets = {
    "test_unimernet_cpe.txt": "cpe",
    "test_unimernet_spe.txt": "spe",
    "test_unimernet_sce.txt": "sce",
    "test_unimernet_hwe.txt": "hwe"
}

# 每个子集抽取的数量
sample_count = 200

# ===========================================

def main():
    # 1. 创建输出目录
    if not os.path.exists(output_img_dir):
        os.makedirs(output_img_dir)
    
    all_json_data = []

    print(f"开始处理，目标输出目录: {output_dir}")

    # 2. 遍历四个子集
    for txt_file, short_name in subsets.items():
        txt_path = os.path.join(dataset_root, txt_file)
        
        if not os.path.exists(txt_path):
            print(f"[警告] 标签文件未找到: {txt_path}，已跳过。")
            continue

        # 为该子集创建目标图片存放目录 (例如 Merged_Test_Set/test_img/cpe)
        dest_subdir = os.path.join(output_img_dir, short_name)
        os.makedirs(dest_subdir, exist_ok=True)

        print(f"正在处理: {txt_file} -> 文件夹: {short_name}")

        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 随机抽取
        if len(lines) > sample_count:
            sampled_lines = random.sample(lines, sample_count)
        else:
            sampled_lines = lines
            print(f"  - 注意: {short_name} 数据量不足 {sample_count} 条，全量处理。")

        success_count = 0
        for line in sampled_lines:
            line = line.strip()
            if not line:
                continue
            
            try:
                # 假设每行是以制表符分割：文件名 \t Latex公式
                parts = line.split('\t', 1)
                if len(parts) < 2:
                    continue
                
                img_name = parts[0].strip()
                latex_gt = parts[1].strip()
                
                # --- 修改点在这里 ---
                # 根据你的反馈，源图片路径结构为: UniMER-Test/cpe/0000000.png
                # 所以这里直接使用 short_name ('cpe') 拼接
                source_img_path = os.path.join(dataset_root, short_name, img_name)
                
                # 目标图片路径
                dest_img_path = os.path.join(dest_subdir, img_name)

                # --- 执行复制与记录 ---
                if os.path.exists(source_img_path):
                    shutil.copy2(source_img_path, dest_img_path)
                    
                    # 构造 jsonl 中的 filename: "cpe/0000000.png"
                    relative_filename = f"{short_name}/{img_name}"
                    
                    entry = {
                        "filename": relative_filename,
                        "gt": latex_gt
                    }
                    all_json_data.append(entry)
                    success_count += 1
                else:
                    # 如果找不到图片，打印出来方便排查
                    print(f"  - 图片缺失: {source_img_path}")

            except Exception as e:
                print(f"  - 处理出错: {e}")

        print(f"  - 完成 {short_name}: 成功处理 {success_count} 条。")

    # 3. 写入 JSONL
    print(f"正在写入 JSONL 文件: {output_jsonl}")
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for entry in all_json_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print("全部完成！")

if __name__ == "__main__":
    main()