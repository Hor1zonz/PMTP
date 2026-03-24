import os
import json
import time
import sys
import random
import torch
from PIL import Image
from transformers import Qwen2VLProcessor
from transformers import Qwen3VLForConditionalGeneration

# ================= 配置区域 =================
# 模型路径
MODEL_PATH = ""
# 数据路径
IMAGE_ROOT = ""
GT_PATH = ""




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


GPU_ID = 0 
DEVICE = f"cuda:{GPU_ID}" if GPU_ID is not None and torch.cuda.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

MAX_DRAFT_TOKENS = 9
TEST_MODE = False 
INFERENCE_METHOD = "generate"  # "mtp" 或 "generate"
WARMUP_COUNT = 3  # Warm-up times


SAMPLE_SIZE = None
RANDOM_SEED = 42  # 随机种子

SAVE_PATH = f'mtp_inference_results_medusa_head{MAX_DRAFT_TOKENS}.json'

# ===========================================

def load_model_and_processor(model_path):
    """加载模型和 processor"""

    if GPU_ID is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)
        print(f"Setting CUDA_VISIBLE_DEVICES={GPU_ID}")

    print(f"Loading model from {model_path}...")
    print(f"Target device: {DEVICE}")

    # 加载模型
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()

    # 加载 processor
    processor = Qwen2VLProcessor.from_pretrained(model_path)

    print(f"Model loaded on {DEVICE}")
    print(f"model num_tokens (MTP): {model.num_tokens}")

    return model, processor


def load_image(image_path):
    """加载图像"""
    return Image.open(image_path).convert("RGB")


def prepare_inputs(processor, image, prompt):
    """准备模型输入"""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors="pt")
    return inputs.to(DEVICE)


def mtp_inference(model, processor, image, prompt, max_draft_tokens=18, temperature=0.0, max_new_tokens=2048):
    """使用 infer 方法进行 MTP 推理"""
    inputs = prepare_inputs(processor, image, prompt)
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")
    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")

    start_time = time.time()
    
    # result = model.infer_with_cache(
    result = model.infer_with_dynamic_threshold(
    # result = model.infer(
        **inputs,
        max_new_tokens=max_new_tokens,
        max_draft_tokens=max_draft_tokens,
        temperature=temperature,
    )

    inference_time = time.time() - start_time

    return {
        "generated_tokens": result["generated_tokens"],
        "total_inference_time": inference_time,
        "total_draft_count": result["total_draft_count"],
        "total_accepted_count": result["total_accepted_count"],
        "inference_steps": result["total_steps"],
        "draft_time_total": result.get("draft_time_stats", {}).get("draft_time_total", 0.0),
    }


def generate_inference(model, processor, image, prompt, max_new_tokens=2048, temperature=0.0):
    """使用 generate 方法进行标准推理"""
    # 准备输入
    inputs = prepare_inputs(processor, image, prompt)

    start_time = time.time()

    # 调用 generate 方法
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False if temperature == 0.0 else True,
        )

    inference_time = time.time() - start_time

    # 只保留生成的部分
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = generated_ids[0][input_length:]

    return {
        "generated_tokens": generated_tokens,
        "total_inference_time": inference_time,
    }


def test_model_loading():
    """仅测试模型加载，不进行推理"""
    print("=" * 60)
    print("模型加载验证测试")
    print("=" * 60)

    print(f"开始加载模型: {MODEL_PATH}")
    try:
        model, processor = load_model_and_processor(MODEL_PATH)
        print("[成功] 模型加载成功!")
        print(f"模型类型: {type(model)}")
        print(f"模型设备: {DEVICE}")
        print(f"num_tokens (MTP): {model.num_tokens}")
        print("=" * 60)
        return model, processor
    except Exception as e:
        print(f"[失败] 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 60)
        return None, None


def main():
    print("=" * 60)
    print("MTP Inference Test Script")
    print("=" * 60)

    # 如果是测试模式,仅验证模型加载
    if TEST_MODE:
        model, processor = test_model_loading()
        if model is not None:
            print("模型加载验证完成,退出测试模式。")
            print("如需执行完整推理,请将 TEST_MODE 设置为 False")
        return

    # 加载模型
    model, processor = load_model_and_processor(MODEL_PATH)

    # 检查图片目录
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

    # 随机采样
    if SAMPLE_SIZE is not None and len(image_files) > SAMPLE_SIZE:
        random.seed(RANDOM_SEED)
        image_files = random.sample(image_files, SAMPLE_SIZE)
        print(f"随机采样 {SAMPLE_SIZE} 张图片 (随机种子: {RANDOM_SEED})")

    print(f"共加载 {len(image_files)} 张图片。")

    # 加载 GT 数据（如果存在）
    gt_data = {}
    if os.path.exists(GT_PATH):
        print(f"正在加载 GT 数据: {GT_PATH}")
        with open(GT_PATH, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
        print(f"已加载 {len(gt_data)} 条 GT 数据。")
    else:
        print(f"警告：GT 文件不存在: {GT_PATH}，将不包含 GT 数据")

    # --- Warm-up 阶段 ---
    if WARMUP_COUNT > 0:
        warmup_img_path = os.path.join(IMAGE_ROOT, image_files[0])
        print(f"\n开始 Warm-up 阶段 (运行 {WARMUP_COUNT} 次)...")

        warmup_image = load_image(warmup_img_path)
        for i in range(WARMUP_COUNT):
            print(f"Warm-up {i+1}/{WARMUP_COUNT}...")
            if INFERENCE_METHOD == "mtp":
                _ = mtp_inference(
                    model, processor, warmup_image, QUERY_PROMPT,
                    max_draft_tokens=MAX_DRAFT_TOKENS,
                    temperature=0.0
                )
            else:
                _ = generate_inference(
                    model, processor, warmup_image, QUERY_PROMPT,
                    max_new_tokens=2048,
                    temperature=0.0
                )
        print("Warm-up 完成。\n")

    print("=" * 60)

    results = []
    total_inference_time = 0.0
    total_draft_count = 0
    total_accepted_count = 0
    total_inference_steps = 0
    total_draft_time = 0.0

    # 遍历测试数据
    for idx, image_file in enumerate(image_files):
        img_path = os.path.join(IMAGE_ROOT, image_file)

        print(f"[{idx+1}/{len(image_files)}] Processing: {image_file}")

        # 检查图片是否存在
        if not os.path.exists(img_path):
            print(f"  Warning: Image not found: {img_path}")
            continue

        # 加载图像
        image = load_image(img_path)

        # 推理 - 根据配置选择推理方法
        if INFERENCE_METHOD == "mtp":
            result = mtp_inference(
                model, processor, image, QUERY_PROMPT,
                max_draft_tokens=MAX_DRAFT_TOKENS,
                temperature=0.0  # greedy decoding
            )
            # 解码结果
            generated_text = processor.decode(result["generated_tokens"], skip_special_tokens=True)

            # 累计统计
            total_inference_time += result["total_inference_time"]
            total_draft_count += result["total_draft_count"]
            total_accepted_count += result["total_accepted_count"]
            total_inference_steps += result["inference_steps"]
            total_draft_time += result["draft_time_total"]

            # 打印单张图片统计
            print(f"  Method: {INFERENCE_METHOD}")
            print(f"  Inference time: {result['total_inference_time']:.4f}s")
            print(f"  Draft time: {result['draft_time_total']:.4f}s")
            print(f"  Steps: {result['inference_steps']}")
            print(f"  Draft count: {result['total_draft_count']}")
            print(f"  Accepted count: {result['total_accepted_count']}")
            if result['total_draft_count'] > 0:
                print(f"  Acceptance rate: {result['total_accepted_count']/result['total_draft_count']:.4f}")
        else:  # generate
            result = generate_inference(
                model, processor, image, QUERY_PROMPT,
                max_new_tokens=2048,
                temperature=0.0
            )
            # 解码结果
            generated_text = processor.decode(result["generated_tokens"], skip_special_tokens=True)

            # 累计统计
            total_inference_time += result["total_inference_time"]

            # 打印单张图片统计
            print(f"  Method: {INFERENCE_METHOD}")
            print(f"  Inference time: {result['total_inference_time']:.4f}s")

        # 保存结果
        result_item = {
            'file_name': image_file,
            'query': QUERY_PROMPT,
            'res': generated_text,
            'inference_time': result["total_inference_time"],
            'method': INFERENCE_METHOD,
        }

        # 如果有 GT 数据，添加到结果中
        if image_file in gt_data:
            result_item['gt'] = gt_data[image_file]

        # MTP 方法额外统计
        if INFERENCE_METHOD == "mtp":
            result_item.update({
                'inference_steps': result["inference_steps"],
                'draft_count': result["total_draft_count"],
                'accepted_count': result["total_accepted_count"],
                'acceptance_rate': result["total_accepted_count"] / result["total_draft_count"] if result["total_draft_count"] > 0 else 0.0,
                'draft_time_total': result["draft_time_total"],
            })

        results.append(result_item)

    # 统计汇总
    processed_count = len(results)
    avg_inference_time = total_inference_time / processed_count if processed_count > 0 else 0.0

    summary = {
        'total_images': processed_count,
        'total_inference_time': total_inference_time,
        'avg_inference_time': avg_inference_time,
        'method': INFERENCE_METHOD,
    }

    # MTP 方法额外统计
    if INFERENCE_METHOD == "mtp":
        avg_draft_count = total_draft_count / total_inference_steps if total_inference_steps > 0 else 0.0
        avg_accepted_count = total_accepted_count / total_inference_steps if total_inference_steps > 0 else 0.0
        avg_acceptance_ratio = total_accepted_count / total_draft_count if total_draft_count > 0 else 0.0
        avg_draft_time = total_draft_time / processed_count if processed_count > 0 else 0.0

        summary.update({
            'total_draft_count': total_draft_count,
            'total_accepted_count': total_accepted_count,
            'total_inference_steps': total_inference_steps,
            'total_draft_time': total_draft_time,
            'avg_draft_count': avg_draft_count,
            'avg_accepted_count': avg_accepted_count,
            'avg_acceptance_ratio': avg_acceptance_ratio,
            'avg_draft_time': avg_draft_time,
        })

    # 将统计信息加入结果列表
    results.append(summary)

    # 保存结果
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    with open(SAVE_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    # 打印统计信息
    print("=" * 60)
    print("===== 推理统计 (不包含 Warm-up) =====")
    print(f"推理方法：{INFERENCE_METHOD}")
    print(f"共处理图片数量：{processed_count} 张")
    print(f"总推理耗时：{total_inference_time:.4f} 秒")
    print(f"平均推理耗时：{avg_inference_time:.4f} 秒/张")

    if INFERENCE_METHOD == "mtp":
        print(f"总 draft 数量：{total_draft_count}")
        print(f"总采纳数量：{total_accepted_count}")
        print(f"总推理步数：{total_inference_steps}")
        print(f"总 draft 耗时：{total_draft_time:.4f} 秒")
        print(f"平均每步 draft 数量：{avg_draft_count:.4f}")
        print(f"平均每步采纳数量：{avg_accepted_count:.4f}")
        print(f"平均采纳长度（采纳率）：{avg_acceptance_ratio:.4f}")
        print(f"平均每张 draft 耗时：{avg_draft_time:.4f} 秒")

    print(f"结果已保存到 {SAVE_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()
