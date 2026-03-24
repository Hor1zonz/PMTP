import requests
import os
import json
import base64
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 配置区域 =================
IMAGE_ROOT = "/root/paddlejob/workspace/zcx/dataset"

# 结果保存路径
SAVE_PATH = 'pubtabnet_mtp_test_results.json'

# 请求配置
QUERY_PROMPT = """You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:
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
API_URL = "http://10.78.107.140:8080/v1/chat/completions"

# 并发配置
MAX_WORKERS = 32
# ===========================================

class ChatUFO:
    def __init__(self, user):
        self.user = user
        self.messages = []
        self.base64_image = ""

    def chat(self, image_file, prompt):
        if self.base64_image == "":
            try:
                with open(image_file, "rb") as imgf:
                    image_bytes = imgf.read()
                    self.base64_image = base64.b64encode(image_bytes).decode('utf-8')
            except FileNotFoundError:
                return f"Error: Image not found {image_file}", 0

        self.messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{self.base64_image}"}
                },
                {
                    "type": "text", 
                    "text": prompt
                }
            ]
        })

        payload = {
            "model": 'Qwen_MTP',
            "messages": self.messages,
            "max_tokens": 2048,
            "temperature": 0,
        }
        
        try:
            response = requests.post(API_URL, json=payload, timeout=120)
            res_json = response.json()
            if "choices" in res_json:
                content = res_json["choices"][0]['message']['content']
                tokens = res_json.get('usage', {}).get('completion_tokens', 0)
                return content, tokens
            else:
                return f"Unexpected Error: {res_json}", 0
        except Exception as e:
            return f"Network Error: {str(e)}", 0

def process_single_task(image_file):
    img_path = os.path.join(IMAGE_ROOT, image_file)

    chat_client = ChatUFO("UFO")

    start_time = time.time()
    result, completion_tokens = chat_client.chat(img_path, QUERY_PROMPT)
    inference_time = time.time() - start_time

    return {
        'file_name': image_file,
        'query': QUERY_PROMPT,
        'res': result,
        'inference_time': round(inference_time, 6),
        'completion_tokens': completion_tokens
    }

def main():
    if not os.path.exists(IMAGE_ROOT):
        print(f"错误：找不到图片目录 {IMAGE_ROOT}")
        return

    print(f"正在读取图片目录: {IMAGE_ROOT}")

    # 获取目录中所有图片文件
    image_files = []
    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
    for file in os.listdir(IMAGE_ROOT):
        if file.lower().endswith(supported_extensions):
            image_files.append(file)

    if not image_files:
        print("图片目录为空。")
        return

    # 随机抽取 1000 条，随机种子 42
    sample_size = 1000
    if len(image_files) > sample_size:
        random.seed(42)
        image_files = random.sample(image_files, sample_size)
        print(f"已从 {len(image_files) + sample_size - sample_size} 张图片中随机抽取 {sample_size} 条（随机种子: 42）")

    total_count = len(image_files)

    # --- 新增 Warm-up 逻辑 ---
    warmup_count = 3
    warmup_img_path = os.path.join(IMAGE_ROOT, image_files[0])

    print(f"🔥 启动 Warm-up 阶段: 使用首条数据预热 {warmup_count} 次...")
    for i in range(warmup_count):
        # 预热使用独立的 client，不计入统计
        warmup_client = ChatUFO("Warmup_User")
        warmup_client.chat(warmup_img_path, QUERY_PROMPT)
        print(f"   Warm-up {i+1} 完成")
    print("✅ Warm-up 完成。\n")
    # ------------------------

    print(f"🚀 已加载 {total_count} 张图片，准备启动并发测试 (并发数: {MAX_WORKERS})...")

    results = []

    # 2. 并发推理开始
    global_start_time = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_path = {executor.submit(process_single_task, img_file): img_file for img_file in image_files}

        completed_count = 0
        for future in as_completed(future_to_path):
            res = future.result()
            results.append(res)
            completed_count += 1

            if completed_count % 10 == 0 or completed_count == total_count:
                print(f"进度: [{completed_count}/{total_count}] - 当前完成: {res['file_name']}")

    global_end_time = time.time()
    
    # 3. 性能统计
    total_wall_time = global_end_time - global_start_time 
    total_tokens = sum(r['completion_tokens'] for r in results)
    
    qps = round(total_count / total_wall_time, 4) if total_wall_time > 0 else 0
    token_throughput = round(total_tokens / total_wall_time, 4) if total_wall_time > 0 else 0
    avg_latency = round(sum(r['inference_time'] for r in results) / total_count, 6) if total_count > 0 else 0

    summary = {
        'total_images': total_count,
        'total_wall_time_s': round(total_wall_time, 4),
        'total_completion_tokens': total_tokens,
        'qps_req_per_s': qps,
        'tokens_per_s': token_throughput,
        'average_latency_s': avg_latency,
        'concurrency_level': MAX_WORKERS
    }
    
    results.append({"summary": summary})

    # 4. 保存结果
    with open(SAVE_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
        
    print(f"\n" + "="*40)
    print(f" 测试完成报告 (并发模式 - 不含预热耗时)")
    print(f"="*40)
    print(f" 任务总耗时 (Wall Time): {round(total_wall_time, 4)} 秒")
    print(f" 请求吞吐量 (QPS):      {qps} req/s")
    print(f" Token 吞吐量 (TPS):    {token_throughput} tokens/s")
    print(f" 平均单次延迟 (Latency): {avg_latency} 秒")
    print(f" 生成总 Token 数:        {total_tokens}")
    print(f" 结果文件: {SAVE_PATH}")
    print(f"="*40)

if __name__ == '__main__':
    main()