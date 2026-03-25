import os
import re
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np

# 统一线条宽度和分辨率
plt.rcParams["lines.linewidth"] = 1.5
plt.rcParams["figure.dpi"] = 150


def get_latest_subfolder(base_dir):
    """Get the latest subfolder in base_dir (judged by the number after v)"""
    folder_pattern = re.compile(r'v(\d+)-.*')
    latest_folder = None
    latest_version = -1
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path):
            match = folder_pattern.match(item)
            if match:
                version = int(match.group(1))
                if version > latest_version:
                    latest_version = version
                    latest_folder = item_path
    if latest_folder is None:
        raise FileNotFoundError("No subfolder matching the format (v{number}-...) found")
    return latest_folder


def parse_log_file(log_file_path):
    """Parse logging.jsonl file and return step and loss data (include total loss)"""
    with open(log_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    valid_lines = lines[:-2] if len(lines) > 2 else lines

    data = {'steps': [], 'losses': {}}
    for line in valid_lines:
        try:
            line_data = json.loads(line.strip())
            # Extract step
            step_str = line_data.get('global_step/max_steps', '0/0')
            step = int(step_str.split('/')[0])
            data['steps'].append(step)
            
            # Extract TOTAL loss (新增：解析总loss字段)
            total_loss = line_data.get('loss')
            if total_loss is not None:
                data['losses'].setdefault('loss', []).append(total_loss)
            
            # Extract lm_head_loss
            lm_head_loss = line_data.get('loss/lm_head')
            if lm_head_loss is not None:
                data['losses'].setdefault('loss/lm_head', []).append(lm_head_loss)
            
            # Extract mtp_head_x_loss
            for key, value in line_data.items():
                if key.startswith('loss/mtp_head_') :
                    data['losses'].setdefault(key, []).append(value)
        except (json.JSONDecodeError, ValueError):
            print(f"Warning: Skipping invalid line: {line[:50]}...")
            continue

    # Validate data length
    for loss_name, loss_values in data['losses'].items():
        if len(loss_values) != len(data['steps']):
            raise ValueError(f"Data length mismatch: {loss_name}({len(loss_values)}) vs step({len(data['steps'])})")
    return data


def smooth_curve(values, smooth_window=50):
    """Smooth curve with sliding window (preserve trend, reduce fluctuations)"""
    if len(values) < smooth_window * 2:
        return values  # No smoothing if data is too small
    # Sliding average
    smoothed = np.convolve(values, np.ones(smooth_window)/smooth_window, mode='same')
    # Edge processing (avoid distortion at start/end)
    smoothed[:smooth_window] = values[:smooth_window]
    smoothed[-smooth_window:] = values[-smooth_window:]
    return smoothed


def plot_loss_curves(data, save_dir):
    """Plot clearer loss curves (include total loss + head losses)"""
    os.makedirs(save_dir, exist_ok=True)
    steps = np.array(data['steps'])
    
    # 遍历所有loss（包括新增的总loss）绘制曲线
    for loss_name, loss_values in data['losses'].items():
        loss_arr = np.array(loss_values)
        # Smooth curve (adjust smooth_window as needed)
        smoothed_loss = smooth_curve(loss_arr, smooth_window=100)

        # Create figure
        plt.figure(figsize=(14, 7))
        # Plot original curve (light color, transparent)
        plt.plot(steps, loss_arr, color='#AAAAAA', alpha=0.3, label='Original Fluctuation')
        # Plot smoothed curve (main trend)
        plt.plot(steps, smoothed_loss, color='#2E86AB', label='Trend Curve')
        
        # Annotate final loss range
        final_window = max(100, len(steps)//20)  # Last 100 steps or 5% of total steps
        final_losses = loss_arr[-final_window:]
        final_mean = final_losses.mean()
        final_std = final_losses.std()
        plt.axhline(y=final_mean, color='#E74C3C', linestyle='--', label=f'Final Mean: {final_mean:.4f}')
        plt.fill_between(
            steps[-final_window:], 
            final_mean - final_std, 
            final_mean + final_std, 
            color='#E74C3C', alpha=0.2, label=f'Final Fluctuation Range'
        )

        # Set title and labels 
        if loss_name == 'loss':
            loss_title = 'Total Loss'  # 总loss单独命名
        else:
            loss_title = loss_name.replace('train/', '').replace('_', ' ').title()
        plt.title(f'{loss_title} vs Step', fontsize=14, pad=20)
        plt.xlabel('Step', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.grid(True, alpha=0.4, linestyle='--')
        plt.legend(loc='best', fontsize=10)
        plt.tight_layout()

        # Save image (总loss命名为total_loss_smooth.png)
        if loss_name == 'loss':
            save_name = 'total_loss_smooth.png'
        else:
            save_name = loss_name.replace('/', '_').replace(' ', '_') + '_smooth.png'
        save_path = os.path.join(save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved {loss_title} trend plot: {save_path}")


def main(base_dir):
    if not os.path.exists(base_dir):
        raise FileNotFoundError(f"Base folder does not exist: {base_dir}")
    try:
        latest_folder = get_latest_subfolder(base_dir)
        print(f"Found latest version folder: {latest_folder}")
        log_file_path = os.path.join(latest_folder, 'logging.jsonl')
        if not os.path.exists(log_file_path):
            raise FileNotFoundError(f"logging.jsonl not found: {log_file_path}")
        
        print("Parsing log file...")
        data = parse_log_file(log_file_path)
        if not data['steps'] or not data['losses']:
            raise ValueError("No valid data parsed from log file")
        print(f"Parsing completed: {len(data['steps'])} steps, {len(data['losses'])} loss metrics (include total loss)")
        
        save_dir = os.path.join(latest_folder, 'loss_images')
        plot_loss_curves(data, save_dir)
        print("\n✅ All trend plots generated successfully!")
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot loss curves with trend (include total loss + head losses)')
    parser.add_argument('base_folder', type=str, help='Path to base folder')
    args = parser.parse_args()
    main(args.base_folder)