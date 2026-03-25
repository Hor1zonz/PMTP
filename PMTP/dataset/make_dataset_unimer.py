import os
import json


# 图片文件夹的绝对路径
IMAGE_FOLDER = "/root/paddlejob/workspace/env_run/output/zcx/dataset/UniMER-1M/images"
# train.txt 文件的绝对路径
TXT_FILE_PATH = "/root/paddlejob/workspace/env_run/output/zcx/dataset/UniMER-1M/train.txt"
# 输出的 train.json 文件路径
OUTPUT_JSON_PATH = "/root/paddlejob/workspace/env_run/output/zcx/dataset/UniMER_train.jsonl"

SUPPORTED_IMAGE_FORMATS = ['.png', '.jpg', '.jpeg', '.bmp', '.gif']


# 固定的 prompt 内容
PROMPT = """You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:
    1. Text Processing:
    - Accurately recognize all text content in the PDF image without guessing or inferring.
    - Convert the recognized text into Markdown format.
    - Maintain the original document structure, including headings, paragraphs, lists, etc.
    2. Mathematical Formula Processing:
    - Convert all mathematical formulas to LaTeX format.
   3. Table Processing:
    - Convert tables to HTML format.
    - Wrap the entire table with <table> and </table>.
    4. Figure Handling:
    - Ignore figures content in the PDF image. Do not attempt to describe or convert images.
    5. Output Format:
    - Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
    - For complex layouts, try to maintain the original document's structure and format as closely as possible.
    Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments."""

def find_image_path(base_name, folder):
    """
    根据基础文件名和文件夹，查找存在的图片文件路径
    :param base_name: 图片基础名（如 0000000）
    :param folder: 图片文件夹路径
    :return: 存在的图片绝对路径，若不存在则返回 None
    """
    for suffix in SUPPORTED_IMAGE_FORMATS:
        image_path = os.path.join(folder, f"{base_name}{suffix}")
        if os.path.exists(image_path):
            return image_path
    return None

def create_train_jsonl():
    # 统计有效数据条数
    valid_count = 0
    
    # 打开输出文件，逐行写入 JSON 数据
    with open(TXT_FILE_PATH, 'r', encoding='utf-8') as txt_f, \
         open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as json_f:
        
        for line_num, label in enumerate(txt_f):
            # 去除行首尾的空白字符（包括换行符）
            label = label.strip()
            
            # 如果标注内容为空，跳过当前行
            if not label:
                continue
            
            # 构造图片基础名（补零到7位，如 0 -> 0000000）
            image_base_name = f"{line_num:07d}"
            # 查找对应序号的图片路径（自动适配格式）
            image_path = find_image_path(image_base_name, IMAGE_FOLDER)
            
            # 如果图片不存在，跳过该行并打印警告
            if not image_path:
                print(f"警告：未找到序号为 {image_base_name} 的图片文件（支持格式：{SUPPORTED_IMAGE_FORMATS}），跳过该行")
                continue
            
            # 按照指定格式构造单条数据
            single_data = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"<image>{PROMPT}"
                    },
                    {
                        "role": "assistant",
                        "content": label
                    }
                ],
                "images": [image_path]
            }
            
            # 将单条数据序列化为单行 JSON 字符串并写入文件
            # ensure_ascii=False 保证中文正常显示，separators 确保紧凑输出
            json_line = json.dumps(single_data, ensure_ascii=False, separators=(',', ':'))
            json_f.write(json_line + '\n')
            
            valid_count += 1
    
    print(f"数据集生成完成！共处理 {valid_count} 条有效数据，已保存至 {OUTPUT_JSON_PATH}")
    print(f"文件格式：JSON Lines（每行一个独立的 JSON 对象）")

if __name__ == "__main__":
    # 检查必要的文件/文件夹是否存在
    if not os.path.isdir(IMAGE_FOLDER):
        print(f"错误：图片文件夹 {IMAGE_FOLDER} 不存在，请检查路径！")
    elif not os.path.exists(TXT_FILE_PATH):
        print(f"错误：train.txt 文件 {TXT_FILE_PATH} 不存在，请检查路径！")
    else:
        create_train_jsonl()