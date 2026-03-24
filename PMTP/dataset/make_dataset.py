import os
import json
from tqdm import tqdm

# ================= 配置区域 =================
# 图片根目录
IMAGE_ROOT = "dataset/pubtabnet/pubtabnet/train"
# 原始标注文件
ANNOTATION_FILE = "dataset/pubtabnet/pubtabnet/PubTabNet_2.0.0.jsonl"
# 输出文件
OUTPUT_JSON_PATH = "dataset/PubTabNet_train.jsonl"

# Prompt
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
# ===========================================

def merge_broken_tokens(tokens):
    """
    【预处理】修复被拆碎的标签 Token
    例如: ['<td', ' rowspan="2">'] -> ['<td rowspan="2">']
    """
    merged = []
    current_tag = ""
    
    for t in tokens:
        # 强制清理：有些 token 内部可能带有转义反斜杠，如 rowspan=\"2\"，这里直接替换掉
        t = t.replace('\"', '"') 
        
        if current_tag:
            current_tag += t
            if t.strip().endswith('>'):
                merged.append(current_tag)
                current_tag = ""
        else:
            if t.startswith('<') and not t.strip().endswith('>'):
                current_tag = t
            else:
                merged.append(t)
                
    if current_tag:
        merged.append(current_tag)
        
    return merged

def robust_reconstruct_html(html_data):
    """
    【健壮版重构函数 v3.1】
    1. 清理反斜杠转义
    2. 合并破碎的 structure token
    3. 安全填充内容
    """
    try:
        raw_structure = html_data['structure']['tokens']
        cells = html_data['cells']
    except KeyError:
        return ""

    # 步骤 1: 合并破碎的标签 (同时清理了反斜杠)
    clean_structure = merge_broken_tokens(raw_structure)

    html_parts = []
    html_parts.append("<table>")
    
    cell_idx = 0
    total_cells = len(cells)
    
    CONTAINER_TAGS = {'<thead>', '<tbody>', '<tfoot>', '<tr>'}

    for token in clean_structure:
        html_parts.append(token)
        
        # 判断是否是单元格
        is_cell_tag = (token.startswith('<td') or token.startswith('<th')) \
                      and not token.startswith('</') \
                      and token not in CONTAINER_TAGS

        if is_cell_tag:
            if cell_idx < total_cells:
                content_tokens = cells[cell_idx].get('tokens', [])
                content_str = "".join([str(t) for t in content_tokens])
                
                # 双重保险：清理内容里的潜在转义符（虽然一般内容里没有）
                content_str = content_str.replace('\\"', '"')
                
                html_parts.append(content_str)
                cell_idx += 1

    html_parts.append("</table>")
    return "".join(html_parts)


def main():
    print(f"正在扫描图片目录: {IMAGE_ROOT} ...")
    image_map = {}
    valid_exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    
    if os.path.exists(IMAGE_ROOT):
        for root, _, files in os.walk(IMAGE_ROOT):
            for file in files:
                if os.path.splitext(file)[1].lower() in valid_exts:
                    image_map[file] = os.path.join(root, file)
    else:
        print("错误：图片目录不存在")
        return

    print(f"开始处理: {ANNOTATION_FILE}")
    print(f"写入至: {OUTPUT_JSON_PATH}")
    
    with open(ANNOTATION_FILE, 'r', encoding='utf-8') as f_in, \
         open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f_out:
        
        for line in tqdm(f_in):
            line = line.strip()
            if not line: continue
            
            try:
                entry = json.loads(line)
            except:
                continue

            if entry.get('split') != 'train':
                continue

            filename = entry.get('filename')
            image_path = image_map.get(filename)
            
            if not image_path:
                continue

            # 使用 v3.1 修复版函数
            label_html = robust_reconstruct_html(entry.get('html'))
            
            if not label_html:
                continue

            # [DEBUG] 再次验证那张报错的图
            if "PMC4464682_003_00" in filename:
                print(f"\n[DEBUG] {filename} 最终修复验证:")
                snippet = label_html[:200]
                print(f"片段: {snippet}")
                
                if 'rowspan="2"' in snippet:
                    print("✅ 验证通过：rowspan 属性正常 (无反斜杠)")
                elif 'rowspan=\"2\"' in snippet:
                    print("❌ 验证失败：依然存在反斜杠！")
                else:
                    print("⚠️ 未检测到 rowspan，请人工检查")

            output_data = {
                "images": [image_path],
                "messages": [
                    {"role": "user", "content": f"<image>{PROMPT}"},
                    {"role": "assistant", "content": label_html}
                ]
            }
            
            f_out.write(json.dumps(output_data, ensure_ascii=False, separators=(',', ':')) + '\n')

    print(f"处理完成: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    main()