import argparse
import json
import os
import re
import sys
from tqdm import tqdm
import numpy as np
from rapidfuzz.distance import Levenshtein
import evaluate


# ================= 配置 =================
RESULT_FILE = 'unimer_mtp_v10_test_results.json'
# =======================================

def normalize_text(text):
    """
    [官方逻辑] 清洗 LaTeX 文本，去除多余空格和样式包装
    完全复刻自 UniMERNet eval.py
    """
    if text is None: return ""
    text = str(text)
    
    # 1. 处理 \mathrm, \text 等包裹
    text_reg = r'(\\(operatorname|mathrm|text|mathbf)\s?\*? {.*?})'
    letter = '[a-zA-Z]'
    noletter = '[\W_^\d]'
    names = [x[0].replace(' ', '') for x in re.findall(text_reg, text)]
    text = re.sub(text_reg, lambda match: str(names.pop(0)), text)
    
    # 2. 循环去除不必要的空格
    news = text
    while True:
        text = news
        # 移除非字母间的空格
        news = re.sub(r'(?!\\ )(%s)\s+?(%s)' % (noletter, noletter), r'\1\2', text)
        news = re.sub(r'(?!\\ )(%s)\s+?(%s)' % (noletter, letter), r'\1\2', news)
        news = re.sub(r'(%s)\s+?(%s)' % (letter, noletter), r'\1\2', news)
        if news == text:
            break
    return text

def main():
    if not os.path.exists(RESULT_FILE):
        print(f"文件不存在: {RESULT_FILE}")
        return

    print(f"加载结果: {RESULT_FILE}")
    with open(RESULT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 过滤数据
    valid_data = [x for x in data if 'file_name' in x and 'gt' in x]
    
    # 准备列表
    preds = []
    gts = []
    
    print("正在清洗文本 (Normalize)...")
    for item in tqdm(valid_data):
        # 获取原始文本
        p_raw = item.get('res', item.get('pred', ''))
        g_raw = item.get('gt', item.get('label', ''))
        
        # 使用官方清洗逻辑
        preds.append(normalize_text(p_raw))
        gts.append(normalize_text(g_raw))

    # 1. 计算 Edit Distance (Normalized) - 使用 rapidfuzz
    print("正在计算 Edit Distance (Rapidfuzz)...")
    lev_dists = []
    for p, g in zip(preds, gts):
        # normalized_distance 返回 0.0 ~ 1.0，0.0 表示完全相同
        dist = Levenshtein.normalized_distance(p, g)
        lev_dists.append(dist)
    
    avg_edit_dist = sum(lev_dists) / len(lev_dists)
    Acc = 1 - avg_edit_dist

    # 2. 计算 BLEU - 使用 evaluate 库 (同官方)
    print("正在计算 BLEU...")
    bleu_metric = evaluate.load("bleu")
    # bleu compute 需要 predictions 和 references(list of list)
    # 注意：BLEU 计算通常比较慢
    bleu_results = bleu_metric.compute(predictions=preds, references=gts)
    avg_bleu = bleu_results['bleu']


    print("="*50)
    print(f"样本数量 : {len(preds)}")
    print("-" * 30)
    print(f"BLEU  : {avg_bleu:.4f}  ")
    print(f"Edit  : {avg_edit_dist:.4f}  ")
    print(f"Acc   : {Acc:.4f}   ")
    print("="*50)


if __name__ == "__main__":
    main()