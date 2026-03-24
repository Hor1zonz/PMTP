import re
import argparse

def parse_log_and_calculate(file_path):
    # 正则表达式模式
    # 匹配 Accepted 和 Drafted 的整数值
    acc_draft_pattern = re.compile(r"Accepted:\s*(\d+)\s*tokens,\s*Drafted:\s*(\d+)\s*tokens")
    
    # 匹配 Per-position acceptance rate 的列表部分
    # 假设它以 "Per-position acceptance rate:" 开头，到 ", Avg" 结束
    per_pos_pattern = re.compile(r"Per-position acceptance rate:\s*([\d\.,\s]+?)(?:, Avg|$)")

    # 初始化聚合变量
    total_accepted = 0
    total_drafted = 0
    
    # 用于存储每个位置的加权和 (index -> weighted_sum)
    position_weighted_sums = [] 
    # 用于记录日志中出现的最大位置长度
    max_positions = 0

    print(f"正在处理文件: {file_path} ...\n")

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 仅处理包含 SpecDecoding metrics 的行
                if "SpecDecoding metrics:" not in line:
                    continue

                # 1. 提取 Accepted 和 Drafted
                match_counts = acc_draft_pattern.search(line)
                if not match_counts:
                    continue
                
                accepted = int(match_counts.group(1))
                drafted = int(match_counts.group(2))
                
                # 2. 提取 Per-position rates
                match_rates = per_pos_pattern.search(line)
                if not match_rates:
                    continue
                
                # 将字符串 "0.855, 0.708, 0.533" 转换为浮点数列表
                rates_str = match_rates.group(1)
                try:
                    current_rates = [float(x.strip()) for x in rates_str.split(',')]
                except ValueError:
                    continue

                # 更新全局汇总
                total_accepted += accepted
                total_drafted += drafted

                # 动态扩展列表以适应可能的长度变化（通常长度是固定的，如3）
                if len(current_rates) > max_positions:
                    # 补齐不足的部分
                    position_weighted_sums.extend([0.0] * (len(current_rates) - max_positions))
                    max_positions = len(current_rates)

                # 3. 加权累加
                # 使用 drafted 数量作为权重，因为 drafted 数量 ~ steps * k
                # 这样可以正确反映该段时间内 step 数量对概率的贡献
                for i, rate in enumerate(current_rates):
                    position_weighted_sums[i] += rate * drafted

    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
        return

    if total_drafted == 0:
        print("未找到有效的 SpecDecoding 数据或 Drafted 总数为 0。")
        return

    # --- 开始重新计算 ---

    # 1. 计算全局 Per-position acceptance rate
    # global_rate[i] = sum(rate[i] * drafted) / total_drafted
    global_per_pos_rates = [ws / total_drafted for ws in position_weighted_sums]

    # 2. 计算全局 Mean acceptance length
    # 公式: 1 + sum(Per-position rates)
    # 这是 Speculative Decoding 中期望长度的标准估算方法
    global_mean_acc_length = 1.0 + sum(global_per_pos_rates)

    # 3. 计算全局 Avg Draft acceptance rate
    # 公式: Total Accepted / Total Drafted
    global_avg_draft_acc_rate = total_accepted / total_drafted

    # --- 输出结果 ---
    print("-" * 50)
    print("SPECULATIVE DECODING METRICS 汇总报告")
    print("-" * 50)
    print(f"Total Accepted Tokens       : {total_accepted}")
    print(f"Total Drafted Tokens        : {total_drafted}")
    print("-" * 50)
    
    # 格式化 Per-position rates
    rates_str = ", ".join([f"{r:.3f}" for r in global_per_pos_rates])
    print(f"Recalculated Metrics:")
    print(f"  Per-position acceptance rate : {rates_str}")
    print(f"  Mean acceptance length       : {global_mean_acc_length:.2f}")
    print(f"  Avg Draft acceptance rate    : {global_avg_draft_acc_rate:.1%}")
    print("-" * 50)

if __name__ == "__main__":


    # 解析命令行参数，默认读取当前目录下的 log
    parser = argparse.ArgumentParser(description="汇总 SpecDecoding metrics")
    parser.add_argument("logfile", nargs="?", default="server.log")
    args = parser.parse_args()

    parse_log_and_calculate(args.logfile)