
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.cluster import KMeans

# ======================= 用户配置区域 =======================
input_dir = r"F:\yoagantuxiangjieyi"       # 输入TIFF文件目录路径（需包含B1.tif~B7.tif）
output_dir = r"F:\yoagantuxiangjieyi\TM_Output"    # 输出文件目录路径
plot_name = "光谱响应曲线.png"     # 光谱曲线图文件名
n_classes = 4                   # 分类数量（水体/植被/裸地/居民地）
sample_size = 200               # 每类采样点数
# ===========================================================
def set_chinese_font():
    try:
        # 尝试使用系统字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 微软雅黑
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    except:
        try:
            # 备选方案：使用SimHei
            plt.rcParams['font.sans-serif'] = ['SimHei']
            plt.rcParams['axes.unicode_minus'] = False
        except:
            # 最终方案：使用Arial Unicode MS（需安装）
            plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']

set_chinese_font()

def validate_inputs():
    """验证输入目录和波段文件"""
    if not os.path.isdir(input_dir):
        raise ValueError(f"输入目录不存在: {input_dir}")
    
    required_bands = ['B1', 'B2', 'B3', 'B4', 'B5', 'B7']
    band_files = [f for f in os.listdir(input_dir) 
                 if f.upper().startswith('B') and f.upper().endswith('.TIF')]
    
    missing = [b for b in required_bands 
              if not any(f.upper().startswith(b) for f in band_files)]
    if missing:
        raise ValueError(f"缺失必要波段文件: {missing}")

def load_tm_bands():
    """加载TM波段数据"""
    band_order = ['B1', 'B2', 'B3', 'B4', 'B5', 'B7']
    band_paths = []
    
    # 按标准名称匹配文件
    for b in band_order:
        for f in os.listdir(input_dir):
            if f.upper().startswith(b) and f.upper().endswith('.TIF'):
                band_paths.append(os.path.join(input_dir, f))
                break
    
    # 加载并验证波段尺寸
    bands = []
    ref_shape = None
    for path in band_paths:
        with rasterio.open(path) as src:
            if ref_shape is None:
                ref_shape = src.shape
            elif src.shape != ref_shape:
                raise ValueError(f"波段 {os.path.basename(path)} 尺寸不匹配")
            bands.append(src.read(1))
    return np.stack(bands, axis=-1)

def classify_landcover(data):
    """K-means非监督分类"""
    reshaped_data = data.reshape(-1, data.shape[-1])
    kmeans = KMeans(n_clusters=n_classes, random_state=0).fit(reshaped_data)
    return kmeans.labels_.reshape(data.shape[0], data.shape[1])

def safe_extract_samples(image, mask):
    """安全随机采样"""
    rows, cols = np.where(mask)
    
    if len(rows) == 0:
        return np.empty((0, image.shape[2]))
    
    # 确保索引不越界
    valid_mask = (rows < image.shape[0]) & (cols < image.shape[1])
    rows = rows[valid_mask]
    cols = cols[valid_mask]
    
    # 调整采样数量
    actual_size = min(sample_size, len(rows))
    if actual_size == 0:
        return np.empty((0, image.shape[2]))
    
    indices = np.random.choice(len(rows), actual_size, replace=False)
    return image[rows[indices], cols[indices], :]

# 主流程
try:
    # 输入验证
    validate_inputs()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("正在加载影像数据...")
    image_stack = load_tm_bands()
    height, width, _ = image_stack.shape
    print(f"影像加载成功，尺寸: {height}x{width}")

    # 地物分类
    print("正在进行地物分类...")
    landcover_map = classify_landcover(image_stack)
    
    # 打印分类分布
    unique_labels, counts = np.unique(landcover_map, return_counts=True)
    print("\n分类结果分布:")
    for label, count in zip(unique_labels, counts):
        print(f"类别 {label}: {count} 像素 ({count/(height*width):.1%})")

    # 定义地物类型标签
    class_names = ['水体', '植被', '裸地', '居民地']
    
    # 计算光谱特征
    spectral_profiles = {}
    for class_id in range(n_classes):
        class_name = class_names[class_id] if class_id < len(class_names) else f'类别{class_id}'
        mask = (landcover_map == class_id)
        samples = safe_extract_samples(image_stack, mask)
        
        if samples.size == 0:
            print(f"警告: 类别 {class_name} 无有效样本")
            continue
        
        spectral_profiles[class_name] = {
            'means': np.mean(samples, axis=0),
            'stds': np.std(samples, axis=0)
        }

    # 绘制光谱响应曲线
    if spectral_profiles:
        plt.figure(figsize=(10, 6))
        wavelengths = [0.485, 0.56, 0.66, 0.83, 1.65, 2.215]  # TM波段中心波长(μm)
        
        for class_name, profile in spectral_profiles.items():
            plt.plot(wavelengths, profile['means'], 
                     label=class_name, 
                     marker='o',
                     linestyle='-',
                     linewidth=2)
            plt.fill_between(wavelengths,
                             profile['means'] - profile['stds'],
                             profile['means'] + profile['stds'],
                             alpha=0.2)
        
        plt.title('TM影像地物光谱响应曲线', fontsize=14)
        plt.xlabel('波长 (μm)', fontsize=12)
        plt.ylabel('反射率', fontsize=12)
        plt.xticks(wavelengths, [f'TM{i+1}' for i in range(len(wavelengths))])
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(title='地物类型', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        # 保存图像
        output_path = os.path.join(output_dir, plot_name)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n光谱曲线已保存至: {output_path}")
    else:
        print("警告: 未生成任何有效光谱数据")

except Exception as e:
    print(f"\n处理失败: {str(e)}")
    import traceback
    traceback.print_exc()