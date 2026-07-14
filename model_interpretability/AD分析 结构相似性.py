import warnings
import sys
import os
import gc
import re

# === 完全抑制所有警告 ===
warnings.filterwarnings('ignore')
if not sys.warnoptions:
    warnings.simplefilter("ignore")
os.environ['PYTHONWARNINGS'] = 'ignore'

# 抑制 RDKit 警告
from rdkit import RDLogger

lg = RDLogger.logger()
lg.setLevel(RDLogger.CRITICAL)

from rdkit import Chem
from rdkit.Chem import MACCSkeys

try:
    from rdkit.DataStructs import TanimotoSimilarity
except ImportError:
    from rdkit import DataStructs

    TanimotoSimilarity = DataStructs.TanimotoSimilarity

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，减少内存占用
import matplotlib.pyplot as plt
import seaborn as sns

# 设置字体为支持英文的字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

# ============= 配置参数 =============
csv_file1 = "E:/ha 原始SMILES数据.csv"  # HA数据集
csv_file2 = "E:/hb 原始SMILES数据.csv"  # HB数据集
csv_file3 = "E:/hy 原始SMILES数据.csv"  # HY数据集
csv_file4 = "E:/ar_SMILES原始.csv"  # AR数据集
csv_file5 = "E:/hf SMILES原始数据.csv"  # HF数据集

MAX_HEATMAP_SIZE = 300  # 降低热图最大尺寸
MAX_MOLECULES = float('inf')  # 无限制，使用所有分子
CHUNK_SIZE = 1000  # 分块处理大小
SIMILARITY_THRESHOLD = 0.5  # 相似性阈值，可根据需要调整
OUTPUT_DIR = "E:/AD分析"  # 输出目录

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)


def safe_filename(filename):
    """清理文件名中的非法字符"""
    # 移除Windows文件名中的非法字符
    illegal_chars = r'[<>:"/\\|?*]'
    return re.sub(illegal_chars, '_', filename)


def read_smiles_and_activity_from_csv(file_path, smiles_column=None, activity_column=None, max_rows=None):
    """从 CSV 文件读取 SMILES 和 active"""
    try:
        df = pd.read_csv(file_path, encoding='utf-8', nrows=max_rows)

        print(f"\n读取文件: {file_path}")
        print(f"文件包含 {len(df)} 行数据")
        print(f"列名: {df.columns.tolist()}")

        # 自动检测 SMILES 列
        if smiles_column is None:
            possible_names = ['SMILES', 'smiles', 'Smiles', 'SMILE', 'smile',
                              'canonical_smiles', 'Canonical_SMILES']

            for col_name in possible_names:
                if col_name in df.columns:
                    smiles_column = col_name
                    break

            if smiles_column is None:
                smiles_column = df.columns[0]
                print(f"未找到标准 SMILES 列名，使用第一列: {smiles_column}")

        # 自动检测 active 列
        if activity_column is None:
            possible_names = ['active', 'Active', 'ACTIVE', 'Activity', 'activity', 'Act', 'act']

            for col_name in possible_names:
                if col_name in df.columns:
                    activity_column = col_name
                    break

            if activity_column is None:
                activity_column = df.columns[-1]
                print(f"未找到标准 active 列名，使用最后一列: {activity_column}")

        print(f"使用列: SMILES='{smiles_column}', Active='{activity_column}'")

        # 提取 SMILES 和 active
        smiles_list = df[smiles_column].dropna().astype(str).tolist()
        activity_list = df[activity_column].dropna().astype(int).tolist()

        # 确保长度一致
        min_len = min(len(smiles_list), len(activity_list))
        smiles_list = smiles_list[:min_len]
        activity_list = activity_list[:min_len]

        print(f"读取 {len(smiles_list)} 个 SMILES")
        if activity_list:
            print(f"Active 值分布: 0={activity_list.count(0)}, 1={activity_list.count(1)}")

        # 释放 DataFrame 内存
        del df
        gc.collect()

        return smiles_list, activity_list

    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return [], []


def calculate_tanimoto_similarity_with_activity(smiles_list, activity_list):
    """计算 Tanimoto 系数（使用 MACCS 指纹）- 优化内存版本"""
    valid_data = [(s.strip(), a) for s, a in zip(smiles_list, activity_list)
                  if s and s.strip() and str(s).strip().lower() != 'nan']

    if not valid_data:
        return None, [], []

    smiles_list, activity_list = zip(*valid_data)
    smiles_list = list(smiles_list)
    activity_list = list(activity_list)

    # 限制分子数量
    if len(smiles_list) > MAX_MOLECULES:
        print(f"\n警告: 分子数量 ({len(smiles_list)}) 超过限制 ({MAX_MOLECULES})")
        print(f"将随机采样 {MAX_MOLECULES} 个分子进行分析")

        # 分层采样，保持 active 比例
        indices_active = [i for i, a in enumerate(activity_list) if a == 1]
        indices_inactive = [i for i, a in enumerate(activity_list) if a == 0]

        ratio = len(indices_active) / len(activity_list)
        n_active = int(MAX_MOLECULES * ratio)
        n_inactive = MAX_MOLECULES - n_active

        np.random.seed(42)
        selected_active = np.random.choice(indices_active, min(n_active, len(indices_active)), replace=False)
        selected_inactive = np.random.choice(indices_inactive, min(n_inactive, len(indices_inactive)), replace=False)

        selected_indices = sorted(list(selected_active) + list(selected_inactive))
        smiles_list = [smiles_list[i] for i in selected_indices]
        activity_list = [activity_list[i] for i in selected_indices]

        print(
            f"采样后分子数: {len(smiles_list)} (Active=1: {sum(activity_list)}, Active=0: {len(activity_list) - sum(activity_list)})")

    # 生成分子对象和指纹
    mols = []
    fps = []
    valid_smiles = []
    valid_activity = []
    invalid_count = 0

    print("正在生成分子和 MACCS 指纹...")
    for i, (smile, act) in enumerate(zip(smiles_list, activity_list)):
        if (i + 1) % 500 == 0:
            print(f"  进度: {i + 1}/{len(smiles_list)}")

        try:
            mol = Chem.MolFromSmiles(smile)
            if mol is not None:
                fp = MACCSkeys.GenMACCSKeys(mol)
                mols.append(mol)
                fps.append(fp)
                valid_smiles.append(smile)
                valid_activity.append(act)
            else:
                invalid_count += 1
        except:
            invalid_count += 1

    n = len(fps)
    if n == 0:
        print("错误: 没有有效的分子!")
        return None, [], []

    if invalid_count > 0:
        print(f"警告: {invalid_count} 个无效的 SMILES 被跳过")
    print(f"有效分子数: {n}")
    print(f"成功生成 {len(fps)} 个 MACCS 指纹")

    # 释放不需要的内存
    del mols
    gc.collect()

    # 使用 float32 节省内存
    similarity_matrix = np.zeros((n, n), dtype=np.float32)

    # 分块计算相似性矩阵，避免内存溢出
    print("正在计算 Tanimoto 相似性（分块处理）...")
    for i in range(n):
        if (i + 1) % 100 == 0 or i == n - 1:
            print(f"  进度: {i + 1}/{n}")

        similarity_matrix[i][i] = 1.0

        # 每次只计算一行
        for j in range(i + 1, n):
            tanimoto = TanimotoSimilarity(fps[i], fps[j])
            similarity_matrix[i][j] = tanimoto
            similarity_matrix[j][i] = tanimoto

        # 每处理一定行数后清理内存
        if (i + 1) % 500 == 0:
            gc.collect()

    # 释放指纹内存
    del fps
    gc.collect()

    return similarity_matrix, valid_smiles, valid_activity


def analyze_similarity_and_activity(similarity_matrix, activity_list, dataset_name):
    """分析相似性矩阵与活性的关系 - 优化内存版本"""
    n = len(activity_list)
    print(f"\n{'=' * 60}")
    print(f"数据集: {dataset_name}")
    print(f"{'=' * 60}")
    print(f"总分子数: {n}")
    print(f"Active=1 的分子数: {sum(activity_list)}")
    print(f"Active=0 的分子数: {n - sum(activity_list)}")

    # 使用生成器而非列表，节省内存
    upper_triangle = []
    active_similarities = []
    inactive_similarities = []

    print("正在提取相似性数据...")
    for i in range(n):
        if (i + 1) % 500 == 0:
            print(f"  进度: {i + 1}/{n}")

        for j in range(i + 1, n):
            sim = float(similarity_matrix[i][j])
            upper_triangle.append(sim)

            # 根据活性分组
            if activity_list[i] == 1 and activity_list[j] == 1:
                active_similarities.append(sim)
            elif activity_list[i] == 0 and activity_list[j] == 0:
                inactive_similarities.append(sim)

    # 统计信息
    stats = {
        'Dataset': dataset_name,
        'Total_Molecules': n,
        'Active_Count': sum(activity_list),
        'Inactive_Count': n - sum(activity_list),
        'Active_Ratio': sum(activity_list) / n if n > 0 else 0,

        # 所有分子对的统计
        'All_Pairs_Count': len(upper_triangle),
        'All_Pairs_Mean': np.mean(upper_triangle) if upper_triangle else 0,
        'All_Pairs_Median': np.median(upper_triangle) if upper_triangle else 0,
        'All_Pairs_Std': np.std(upper_triangle) if upper_triangle else 0,
        'All_Pairs_Min': np.min(upper_triangle) if upper_triangle else 0,
        'All_Pairs_Max': np.max(upper_triangle) if upper_triangle else 0,

        # Active=1 的分子对统计
        'Active_Pairs_Count': len(active_similarities),
        'Active_Pairs_Mean': np.mean(active_similarities) if active_similarities else 0,
        'Active_Pairs_Median': np.median(active_similarities) if active_similarities else 0,
        'Active_Pairs_Std': np.std(active_similarities) if active_similarities else 0,

        # Active=0 的分子对统计
        'Inactive_Pairs_Count': len(inactive_similarities),
        'Inactive_Pairs_Mean': np.mean(inactive_similarities) if inactive_similarities else 0,
        'Inactive_Pairs_Median': np.median(inactive_similarities) if inactive_similarities else 0,
        'Inactive_Pairs_Std': np.std(inactive_similarities) if inactive_similarities else 0,
    }

    print(f"\n相似性统计:")
    print(f"  所有分子对:")
    print(f"    数量: {len(upper_triangle)}")
    print(f"    平均值: {stats['All_Pairs_Mean']:.4f}")
    print(f"    中位数: {stats['All_Pairs_Median']:.4f}")
    print(f"    标准差: {stats['All_Pairs_Std']:.4f}")
    print(f"    最小值: {stats['All_Pairs_Min']:.4f}")
    print(f"    最大值: {stats['All_Pairs_Max']:.4f}")

    if active_similarities:
        print(f"\n  Active=1 的分子对:")
        print(f"    数量: {stats['Active_Pairs_Count']}")
        print(f"    平均值: {stats['Active_Pairs_Mean']:.4f}")
        print(f"    中位数: {stats['Active_Pairs_Median']:.4f}")
        print(f"    标准差: {stats['Active_Pairs_Std']:.4f}")

    if inactive_similarities:
        print(f"\n  Active=0 的分子对:")
        print(f"    数量: {stats['Inactive_Pairs_Count']}")
        print(f"    平均值: {stats['Inactive_Pairs_Mean']:.4f}")
        print(f"    中位数: {stats['Inactive_Pairs_Median']:.4f}")
        print(f"    标准差: {stats['Inactive_Pairs_Std']:.4f}")

    return upper_triangle, active_similarities, inactive_similarities, stats


def count_similar_dissimilar_compounds(similarity_matrix, activity_list, dataset_name, threshold=SIMILARITY_THRESHOLD):
    """统计相似和不相似化合物的数量"""
    n = len(activity_list)

    # 初始化计数器
    similar_count = 0
    dissimilar_count = 0

    # 统计每个分子的相似性情况
    print(f"\n统计 {dataset_name} 的相似/不相似化合物对...")
    for i in range(n):
        if (i + 1) % 500 == 0:
            print(f"  进度: {i + 1}/{n}")

        for j in range(i + 1, n):
            sim = float(similarity_matrix[i][j])

            if sim >= threshold:
                similar_count += 1
            else:
                dissimilar_count += 1

    total_pairs = similar_count + dissimilar_count
    similar_ratio = (similar_count / total_pairs * 100) if total_pairs > 0 else 0
    dissimilar_ratio = (dissimilar_count / total_pairs * 100) if total_pairs > 0 else 0

    result = {
        'Dataset': dataset_name,
        'Total_Pairs': total_pairs,
        'Similar_Pairs': similar_count,
        'Dissimilar_Pairs': dissimilar_count,
        'Similar_Ratio(%)': similar_ratio,
        'Dissimilar_Ratio(%)': dissimilar_ratio,
        'Threshold': threshold
    }

    print(f"\n{dataset_name} 相似性统计 (阈值={threshold}):")
    print(f"  总分子对数: {total_pairs}")
    print(f"  相似化合物对数 (≥{threshold}): {similar_count} ({similar_ratio:.2f}%)")
    print(f"  不相似化合物对数 (<{threshold}): {dissimilar_count} ({dissimilar_ratio:.2f}%)")

    return result


def plot_single_dataset(similarity_matrix, upper_triangle, active_sim, inactive_sim, activity_list, dataset_name):
    """为单个数据集生成可视化图表"""

    print(f"\n开始生成 {dataset_name} 的可视化图表...")

    # 为每个数据集定义不同的科研配色方案
    color_schemes = {
        'HA': {
            'heatmap': 'RdYlGn',  # 红-黄-绿
            'histogram': '#E64B35',  # 科研红（Nature风格）
            'box_active': '#E64B35',  # 科研红
            'box_inactive': '#4DBBD5',  # 科研蓝
            'pie_active': '#E64B35',  # 科研红
            'pie_inactive': '#4DBBD5'  # 科研蓝
        },
        'HB': {
            'heatmap': 'Blues',  # 蓝色系
            'histogram': '#3C5488',  # 科研深蓝（Lancet风格）
            'box_active': '#DC0000',  # 科研亮红
            'box_inactive': '#3C5488',  # 科研深蓝
            'pie_active': '#DC0000',  # 科研亮红
            'pie_inactive': '#3C5488'  # 科研深蓝
        },
        'HY': {
            'heatmap': 'Purples',  # 紫色系
            'histogram': '#7E6148',  # 科研棕（Cell风格）
            'box_active': '#B09C85',  # 科研米色
            'box_inactive': '#7E6148',  # 科研棕
            'pie_active': '#B09C85',  # 科研米色
            'pie_inactive': '#7E6148'  # 科研棕
        },
        'AR': {
            'heatmap': 'Greens',  # 绿色系
            'histogram': '#00A087',  # 科研绿（Science风格）
            'box_active': '#E69F00',  # 科研橙
            'box_inactive': '#00A087',  # 科研绿
            'pie_active': '#E69F00',  # 科研橙
            'pie_inactive': '#00A087'  # 科研绿
        },
        'HF': {
            'heatmap': 'Oranges',  # 橙色系
            'histogram': '#F39B7F',  # 科研粉橙（JAMA风格）
            'box_active': '#8491B4',  # 科研灰蓝
            'box_inactive': '#F39B7F',  # 科研粉橙
            'pie_active': '#8491B4',  # 科研灰蓝
            'pie_inactive': '#F39B7F'  # 科研粉橙
        }
    }

    # 获取当前数据集的颜色方案，如果不存在则使用默认科研配色
    colors = color_schemes.get(dataset_name, {
        'heatmap': 'RdYlGn',
        'histogram': '#999999',  # 中性灰
        'box_active': '#E64B35',  # 科研红
        'box_inactive': '#4DBBD5',  # 科研蓝
        'pie_active': '#E64B35',  # 科研红
        'pie_inactive': '#4DBBD5'  # 科研蓝
    })

    # 创建图形 - 2 行 2 列布局
    fig = plt.figure(figsize=(16, 12), dpi=100)

    # 1. 相似性矩阵热图
    print("  生成热图...")
    ax1 = plt.subplot(2, 2, 1)
    n = len(similarity_matrix)

    # 智能采样
    if n > MAX_HEATMAP_SIZE:
        step = max(1, n // MAX_HEATMAP_SIZE)
        sample_indices = list(range(0, n, step))[:MAX_HEATMAP_SIZE]
        sample_matrix = similarity_matrix[np.ix_(sample_indices, sample_indices)]
        print(f"    热图采样: {len(sample_indices)}/{n} 个分子")
    else:
        sample_matrix = similarity_matrix

    # 使用数据集特定的颜色方案
    sns.heatmap(sample_matrix, cmap=colors['heatmap'], vmin=0, vmax=1,
                cbar_kws={'label': 'Tanimoto Similarity'},
                ax=ax1, square=True, xticklabels=False, yticklabels=False)
    ax1.set_title(f'{dataset_name} - Tanimoto Similarity Matrix Heatmap', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Molecule Index', fontsize=12)
    ax1.set_ylabel('Molecule Index', fontsize=12)

    # 释放采样矩阵
    if n > MAX_HEATMAP_SIZE:
        del sample_matrix
    gc.collect()

    # 2. 相似性分布直方图 - 使用科研配色
    print("  生成直方图...")
    ax2 = plt.subplot(2, 2, 2)

    # 对大数据集进行采样
    if len(upper_triangle) > 100000:
        sample_size = 100000
        upper_triangle_sample = np.random.choice(upper_triangle, sample_size, replace=False)
        print(f"    直方图采样: {sample_size}/{len(upper_triangle)} 个数据点")
    else:
        upper_triangle_sample = upper_triangle

    # 使用数据集特定的直方图颜色（科研配色）
    n_bins = 50
    counts, bins, patches = ax2.hist(upper_triangle_sample, bins=n_bins,
                                     color=colors['histogram'],
                                     edgecolor='white',  # 白色边框增加清晰度
                                     alpha=0.85,
                                     linewidth=0.5)

    # 添加渐变效果（从深到浅）
    for i, patch in enumerate(patches):
        # 根据高度调整透明度，使直方图更有层次感
        patch.set_alpha(0.6 + 0.3 * (i / n_bins))

    # 统计线使用对比色
    mean_color = '#2C3E50'  # 深蓝灰色
    median_color = '#E74C3C'  # 亮红色

    ax2.axvline(np.mean(upper_triangle), color=mean_color, linestyle='--', linewidth=2.5,
                label=f'Mean: {np.mean(upper_triangle):.3f}', alpha=0.8)
    ax2.axvline(np.median(upper_triangle), color=median_color, linestyle=':', linewidth=2.5,
                label=f'Median: {np.median(upper_triangle):.3f}', alpha=0.8)

    # 美化图表
    ax2.set_xlabel('Tanimoto Similarity', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title(f'{dataset_name} - Similarity Distribution', fontsize=14, fontweight='bold')

    # 设置图例样式
    legend = ax2.legend(fontsize=10, frameon=True, fancybox=True,
                        shadow=True, edgecolor='black', framealpha=0.9)
    legend.get_frame().set_facecolor('white')

    # 添加网格（浅色）
    ax2.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)

    # 设置坐标轴样式
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_linewidth(1.5)
    ax2.spines['bottom'].set_linewidth(1.5)

    # 3. 按活性分组的相似性对比（箱线图）
    print("  生成箱线图...")
    ax3 = plt.subplot(2, 2, 3)
    data_to_plot = []
    labels = []

    # 对大数据集采样
    max_box_points = 50000

    if active_sim:
        if len(active_sim) > max_box_points:
            active_sample = np.random.choice(active_sim, max_box_points, replace=False)
            print(f"    Active=1 采样: {max_box_points}/{len(active_sim)} 个数据点")
        else:
            active_sample = active_sim
        data_to_plot.append(active_sample)
        labels.append(f'Active=1\n(n={len(active_sim)})')

    if inactive_sim:
        if len(inactive_sim) > max_box_points:
            inactive_sample = np.random.choice(inactive_sim, max_box_points, replace=False)
            print(f"    Active=0 采样: {max_box_points}/{len(inactive_sim)} 个数据点")
        else:
            inactive_sample = inactive_sim
        data_to_plot.append(inactive_sample)
        labels.append(f'Active=0\n(n={len(inactive_sim)})')

    if data_to_plot:
        bp = ax3.boxplot(data_to_plot, labels=labels, patch_artist=True,
                         showmeans=True, meanline=True,
                         medianprops={'color': 'black', 'linewidth': 2},
                         meanprops={'color': 'darkblue', 'linewidth': 2, 'linestyle': '-'},
                         whiskerprops={'color': 'gray', 'linewidth': 1.5},
                         capprops={'color': 'gray', 'linewidth': 1.5},
                         flierprops={'marker': 'o', 'markerfacecolor': 'gray',
                                     'markersize': 3, 'alpha': 0.5})

        # 使用数据集特定的箱线图颜色
        box_colors = [colors['box_active'], colors['box_inactive']]
        for patch, color in zip(bp['boxes'], box_colors[:len(data_to_plot)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
            patch.set_edgecolor('black')
            patch.set_linewidth(1.5)

        ax3.set_ylabel('Tanimoto Similarity', fontsize=12, fontweight='bold')
        ax3.set_title(f'{dataset_name} - Similarity by Activity', fontsize=14, fontweight='bold')

        # 美化箱线图
        ax3.yaxis.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
        ax3.set_axisbelow(True)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)

    # 4. 活性比例饼图
    print("  生成饼图...")
    ax4 = plt.subplot(2, 2, 4)
    active_count = sum(activity_list)
    inactive_count = len(activity_list) - active_count

    sizes = [active_count, inactive_count]
    labels_pie = [f'Active=1\n({active_count})', f'Active=0\n({inactive_count})']
    # 使用数据集特定的饼图颜色
    colors_pie = [colors['pie_active'], colors['pie_inactive']]
    explode = (0.05, 0)

    wedges, texts, autotexts = ax4.pie(sizes, explode=explode, labels=labels_pie,
                                       colors=colors_pie, autopct='%1.1f%%',
                                       shadow=True, startangle=90,
                                       textprops={'fontsize': 11, 'fontweight': 'bold'})

    # 设置百分比文字样式
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(12)
        autotext.set_fontweight('bold')
        autotext.set_bbox(dict(facecolor='black', alpha=0.3, edgecolor='none', pad=2))

    ax4.set_title(f'{dataset_name} - Activity Distribution', fontsize=14, fontweight='bold')

    plt.tight_layout()

    # 保存图形
    output_filename = safe_filename(f'{dataset_name}_similarity_analysis.png')
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    print(f"  保存图表到: {output_path}")

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight', format='png',
                    facecolor='white', edgecolor='none')
        print(f"✓ 图表已保存: {output_path}")
    except Exception as e:
        print(f"保存失败: {str(e)}")
        # 尝试在当前目录保存
        output_path = output_filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight', format='png')
        print(f"使用备用路径保存: {output_path}")

    # 关闭并清理
    plt.close(fig)
    del fig
    gc.collect()

    return output_path


# ============= 主程序 =============
if __name__ == "__main__":
    print("=" * 80)
    print("分子结构相似性分析 - 基于 MACCS 指纹的 Tanimoto 系数")
    print("=" * 80)
    print(f"\n配置参数:")
    print(f"  - 最大处理分子数: {MAX_MOLECULES}")
    print(f"  - 热图最大尺寸: {MAX_HEATMAP_SIZE}")
    print(f"  - 分块处理大小: {CHUNK_SIZE}")
    print(f"  - 相似性阈值: {SIMILARITY_THRESHOLD}")
    print(f"  - 输出目录: {OUTPUT_DIR}")

    # 检查输出目录
    if not os.path.exists(OUTPUT_DIR):
        print(f"创建输出目录: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ===== 修正数据集名称映射 =====
    datasets = [
        (csv_file1, "HA"),  # ha → HA
        (csv_file2, "HB"),  # hb → HB
        (csv_file3, "HY"),  # hy → HY
        (csv_file4, "AR"),  # ar → AR
        (csv_file5, "HF")  # hf → HF
    ]

    print(f"\n将要处理的数据集:")
    for csv_file, dataset_name in datasets:
        exists = "✓ 存在" if os.path.exists(csv_file) else "✗ 不存在"
        print(f"  {exists} - {dataset_name}: {csv_file}")

    generated_files = []
    all_stats = []
    similarity_stats = []
    similarity_matrices = {}
    activity_lists = {}

    for idx, (csv_file, dataset_name) in enumerate(datasets, 1):
        print(f"\n{'=' * 80}")
        print(f"处理数据集 {idx}/{len(datasets)}: {dataset_name}")
        print(f"{'=' * 80}")

        if not os.path.exists(csv_file):
            print(f"警告: 文件不存在: {csv_file}")
            continue

        # 读取数据
        smiles_list, activity_list = read_smiles_and_activity_from_csv(csv_file)

        if not smiles_list:
            print(f"跳过数据集 {dataset_name}: 无有效数据")
            continue

        # ========== 导出 MACCS 指纹到 CSV ==========
        maccs_filename = safe_filename(f'{dataset_name}_MACCS.csv')
        maccs_csv = os.path.join(OUTPUT_DIR, maccs_filename)

        print(f"\n{'*' * 60}")
        print(f"开始导出 MACCS 指纹到: {maccs_csv}")
        print(f"{'*' * 60}")

        maccs_data = []
        invalid_maccs_count = 0

        for i, (smi, act) in enumerate(zip(smiles_list, activity_list)):
            if (i + 1) % 1000 == 0:
                print(f"  MACCS 指纹生成进度: {i + 1}/{len(smiles_list)}")

            try:
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    fp = MACCSkeys.GenMACCSKeys(mol)
                    fp_bits = list(fp.ToBitString())
                    maccs_data.append([smi, act] + fp_bits)
                else:
                    invalid_maccs_count += 1
            except:
                invalid_maccs_count += 1

        if maccs_data:
            cols = ['SMILES', 'Active'] + [f'MACCS_{i}' for i in range(167)]
            df_maccs = pd.DataFrame(maccs_data, columns=cols)
            df_maccs.to_csv(maccs_csv, index=False, encoding='utf-8-sig')
            print(f"✓ 成功保存 MACCS 指纹文件")
            print(f"  - 文件名: {maccs_csv}")
            print(f"  - 有效分子数: {len(maccs_data)}")
            print(f"  - 无效分子数: {invalid_maccs_count}")
            print(f"  - 特征维度: {len(cols)} 列 (SMILES + Active + 167 个 MACCS 位)")

            file_size = os.path.getsize(maccs_csv)
            if file_size > 1024 * 1024:
                print(f"  - 文件大小: {file_size / (1024 * 1024):.2f} MB")
            else:
                print(f"  - 文件大小: {file_size / 1024:.2f} KB")

            generated_files.append(maccs_csv)

            # 释放 DataFrame 内存
            del df_maccs
            gc.collect()
        else:
            print(f"✗ 没有有效的 MACCS 指纹生成")
        print(f"{'*' * 60}\n")

        # 释放 MACCS 数据内存
        del maccs_data
        gc.collect()
        # ========== MACCS 导出结束 ==========

        # 计算相似性矩阵
        similarity_matrix, valid_smiles, valid_activity = \
            calculate_tanimoto_similarity_with_activity(smiles_list, activity_list)

        if similarity_matrix is None:
            print(f"跳过数据集 {dataset_name}: 相似性计算失败")
            continue

        # 保存相似性矩阵和活性列表，用于后续统计
        similarity_matrices[dataset_name] = similarity_matrix
        activity_lists[dataset_name] = valid_activity

        # 分析相似性
        upper_triangle, active_sim, inactive_sim, stats = analyze_similarity_and_activity(
            similarity_matrix, valid_activity, dataset_name
        )

        # 保存统计信息
        all_stats.append(stats)

        # 统计相似和不相似化合物的数量
        sim_stats = count_similar_dissimilar_compounds(similarity_matrix, valid_activity, dataset_name)
        similarity_stats.append(sim_stats)

        if upper_triangle is not None:
            # 为当前数据集生成图表
            print(f"\n{'=' * 60}")
            print(f"开始生成 {dataset_name} 的可视化图表...")
            print(f"{'=' * 60}")

            chart_file = plot_single_dataset(
                similarity_matrix,
                upper_triangle,
                active_sim,
                inactive_sim,
                valid_activity,
                dataset_name
            )

            generated_files.append(chart_file)

        # 释放部分内存
        del upper_triangle, active_sim, inactive_sim
        del valid_smiles, smiles_list, activity_list
        gc.collect()

        print(f"\n{dataset_name} 处理完成")

    # ========== 生成汇总 CSV 文件 ==========
    if all_stats:
        summary_csv = os.path.join(OUTPUT_DIR, "similarity_summary_MACCS.csv")
        print(f"\n{'=' * 80}")
        print(f"生成汇总统计文件: {summary_csv}")
        print(f"{'=' * 80}")

        df_summary = pd.DataFrame(all_stats)

        # 重新排列列的顺序，使其更易读
        column_order = [
            'Dataset',
            'Total_Molecules',
            'Active_Count',
            'Inactive_Count',
            'Active_Ratio',
            'All_Pairs_Count',
            'All_Pairs_Mean',
            'All_Pairs_Median',
            'All_Pairs_Std',
            'All_Pairs_Min',
            'All_Pairs_Max',
            'Active_Pairs_Count',
            'Active_Pairs_Mean',
            'Active_Pairs_Median',
            'Active_Pairs_Std',
            'Inactive_Pairs_Count',
            'Inactive_Pairs_Mean',
            'Inactive_Pairs_Median',
            'Inactive_Pairs_Std',
        ]

        df_summary = df_summary[column_order]

        # 格式化数值列（保留 4 位小数）
        numeric_cols = df_summary.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if 'Count' not in col and col != 'Total_Molecules':
                df_summary[col] = df_summary[col].round(4)

        # 保存到 CSV
        df_summary.to_csv(summary_csv, index=False, encoding='utf-8-sig')

        print(f"✓ 汇总文件已保存")
        print(f"  - 文件名: {summary_csv}")
        print(f"  - 数据集数量: {len(all_stats)}")
        print(f"  - 列数: {len(column_order)}")

        # 显示汇总表格
        print(f"\n汇总统计表:")
        print(df_summary.to_string(index=False))

        generated_files.append(summary_csv)

        # 释放内存
        del df_summary
        gc.collect()
    else:
        print("\n警告: 没有统计数据可供汇总")
    # ========== 汇总文件生成结束 ==========

    # ========== 生成相似/不相似化合物统计表格 ==========
    if similarity_stats:
        similarity_summary_csv = os.path.join(OUTPUT_DIR, "similarity_dissimilarity_summary.csv")
        print(f"\n{'=' * 80}")
        print(f"生成相似/不相似化合物统计表格: {similarity_summary_csv}")
        print(f"{'=' * 80}")

        df_similarity = pd.DataFrame(similarity_stats)

        # 格式化百分比列
        for col in ['Similar_Ratio(%)', 'Dissimilar_Ratio(%)']:
            if col in df_similarity.columns:
                df_similarity[col] = df_similarity[col].round(2)

        # 保存到 CSV
        df_similarity.to_csv(similarity_summary_csv, index=False, encoding='utf-8-sig')

        print(f"✓ 相似/不相似化合物统计表格已保存")
        print(f"  - 文件名: {similarity_summary_csv}")
        print(f"  - 数据集数量: {len(similarity_stats)}")

        # 显示表格
        print(f"\n{'=' * 80}")
        print(f"相似/不相似化合物统计汇总 (阈值={SIMILARITY_THRESHOLD})")
        print(f"{'=' * 80}")
        print(df_similarity.to_string(index=False))
        print(f"{'=' * 80}")

        generated_files.append(similarity_summary_csv)

        # 释放内存
        del df_similarity
        gc.collect()
    else:
        print("\n警告: 没有相似性统计数据")
    # ========== 相似/不相似统计表格生成结束 ==========

    # 释放所有存储的相似性矩阵
    del similarity_matrices, activity_lists
    gc.collect()

    # 总结
    print("\n" + "=" * 80)
    print("分析完成!")
    print("=" * 80)

    if generated_files:
        print("\n生成的文件:")
        for file in generated_files:
            if os.path.exists(file):
                size = os.path.getsize(file)
                if size > 1024 * 1024:
                    size_str = f"{size / (1024 * 1024):.2f} MB"
                else:
                    size_str = f"{size / 1024:.2f} KB"
                print(f"  ✓ {file} ({size_str})")
    else:
        print("\n没有生成任何文件")

    print("\n程序执行完毕！")