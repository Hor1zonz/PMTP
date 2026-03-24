import argparse
import json
import os
import re
import sys
from tqdm import tqdm
from bs4 import BeautifulSoup
from rapidfuzz.distance import Levenshtein
from apted import APTED, Config

# ================= 配置 =================
RESULT_FILE = 'pubtabnet_sft_val_500_results.json'
# =======================================

class TableTree(object):
    """
    用于 TEDS 计算的树结构封装
    """
    def __init__(self, tag, children=None, text=None):
        self.tag = tag
        self.children = children if children else []
        self.text = text

    def __repr__(self):
        return f"<{self.tag}>"

class CustomConfig(Config):
    """
    APTED 的配置类，定义节点的重命名、插入和删除成本
    """
    def rename(self, node1, node2):
        # 如果标签不同，成本为1
        if node1.tag != node2.tag:
            return 1
        # 如果标签相同，且都是文本节点(td内容)，计算内容的编辑距离作为成本
        # 这里简化处理：内容不同则成本为1，也可以改用 Levenshtein 归一化距离
        if node1.text and node2.text and node1.text != node2.text:
            return 1
        return 0

    def children(self, node):
        return node.children

def html_to_tree(html_content):
    """
    将 HTML 字符串解析为树节点结构
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    
    # 找到根 table 节点，如果没有则使用整个 soup
    table = soup.find('table')
    if not table:
        root = soup
    else:
        root = table

    def build_tree(bs_node):
        # 跳过空文本节点
        if isinstance(bs_node, str):
            text = bs_node.strip()
            if not text:
                return None
            return TableTree(tag='#text', text=text)
        
        children = []
        for child in bs_node.children:
            res = build_tree(child)
            if res:
                children.append(res)
        
        # 提取标签名作为 tag
        tag_name = bs_node.name if bs_node.name else 'root'
        return TableTree(tag=tag_name, children=children)

    tree = build_tree(root)
    # 如果解析失败返回一个空根
    if not tree:
        tree = TableTree('root')
    return tree

def calculate_teds(pred_html, gt_html):
    """
    计算 TEDS 分数
    TEDS = 1 - (TED / max(|Tree_pred|, |Tree_gt|))
    """
    try:
        # 1. 构建树
        t1 = html_to_tree(gt_html)
        t2 = html_to_tree(pred_html)
        
        # 2. 计算树编辑距离 (Tree Edit Distance)
        apted = APTED(t1, t2, CustomConfig())
        ted = apted.compute_edit_distance()
        
        # 3. 计算节点总数用于归一化
        # 简单的节点计数遍历
        def count_nodes(node):
            cnt = 1
            for child in node.children:
                cnt += count_nodes(child)
            return cnt
            
        len_gt = count_nodes(t1)
        len_pred = count_nodes(t2)
        
        if len_gt == 0 and len_pred == 0:
            return 1.0
        if len_gt == 0:
            return 0.0
            
        # TEDS 公式
        teds = 1.0 - (ted / max(len_gt, len_pred))
        return max(0.0, teds) # 确保不小于0
    except Exception as e:
        # print(f"TEDS 计算出错: {e}")
        return 0.0

def normalize_table(html):
    """
    [Table 清洗逻辑]
    针对 HTML 表格进行清洗：去除多余空白、换行符，统一标签格式
    """
    if html is None: return ""
    html = str(html)
    
    # 1. 去除换行符和制表符
    html = html.replace('\n', '').replace('\t', '')
    
    # 2. 将多个空格合并为一个
    html = re.sub(r'\s+', ' ', html)
    
    # 3. 确保 <table> 包裹 (OmniDocBench 要求)
    if "<table>" not in html:
        html = f"<table>{html}</table>"
        
    # 4. 去除标签之间的空格 (例如 </td> <td> 变成 </td><td>)
    # 这对于 Edit Distance 很重要，防止格式化差异影响分数
    html = re.sub(r'>\s+<', '><', html)
    
    return html.strip()

def main():
    if not os.path.exists(RESULT_FILE):
        print(f"文件不存在: {RESULT_FILE}")
        return

    print(f"加载结果: {RESULT_FILE}")
    with open(RESULT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 过滤数据
    valid_data = [x for x in data if 'gt' in x] # 根据实际数据结构调整key
    
    preds = []
    gts = []
    
    print("正在清洗 HTML (Normalize)...")
    for item in tqdm(valid_data):
        # 获取原始文本 (根据你的json结构可能需要调整键名 'res', 'pred', 'html_pred' 等)
        p_raw = item.get('res', item.get('pred', ''))
        g_raw = item.get('gt', item.get('label', ''))
        
        # 使用表格专用的清洗逻辑
        preds.append(normalize_table(p_raw))
        gts.append(normalize_table(g_raw))

    # 1. 计算 Edit Distance (基于 HTML 字符串)
    print("正在计算 HTML Edit Distance...")
    lev_dists = []
    for p, g in zip(preds, gts):
        if not p and not g:
            lev_dists.append(0.0)
            continue
        # normalized_distance 返回 0.0 (相同) ~ 1.0 (完全不同)
        dist = Levenshtein.normalized_distance(p, g)
        lev_dists.append(dist)
    
    avg_edit_dist = sum(lev_dists) / len(lev_dists) if lev_dists else 0
    edit_acc = 1 - avg_edit_dist

    # 2. 计算 TEDS (Tree Edit Distance based Similarity)
    # 这是 OmniDocBench 表格评估的核心指标
    print("正在计算 TEDS ...")
    teds_scores = []
    for p, g in tqdm(zip(preds, gts), total=len(preds)):
        score = calculate_teds(p, g)
        teds_scores.append(score)
    
    avg_teds = sum(teds_scores) / len(teds_scores) if teds_scores else 0

    print("="*50)
    print(f"样本数量 : {len(preds)}")
    print("-" * 30)
    print(f"TEDS (结构+内容) : {avg_teds:.4f}")
    print(f"Edit Dist (字符串) : {avg_edit_dist:.4f}")
    print(f"Edit Acc         : {edit_acc:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()