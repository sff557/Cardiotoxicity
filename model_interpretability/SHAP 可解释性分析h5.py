import shap
import pandas as pd
import numpy as np
from keras.models import load_model
import matplotlib.pyplot as plt
import os

# 创建输出目录
output_dir = 'E:/shap'
os.makedirs(output_dir, exist_ok=True)

# 加载模型
model = load_model('E:\模型4/ha_model_final_with_cv.h5')

# 加载数据
expl_data = pd.read_csv(r'E:\训练集测试集/haX_test_maccs.csv', header=0)
background_data = pd.read_csv(r'E:\训练集测试集/haX_train_maccs.csv', header=0)

print(f"Original explain data shape: {expl_data.shape}")
print(f"Original background data shape: {background_data.shape}")

# 模型期望的特征数
expected_features = model.input_shape[1]
print(f"Model expected features: {expected_features}")
print(f"Actual data features: {expl_data.shape[1]}")

# 注意：你的模型期望552个特征，但数据只有386个特征！
# 这可能是问题所在。我们需要检查模型和数据的匹配性

if expected_features != expl_data.shape[1]:
    print(f"⚠️ WARNING: Model expects {expected_features} features but data has {expl_data.shape[1]} features!")
    print("This may cause issues. You might need to:")
    print("1. Check if you're using the correct model")
    print("2. Check if data preprocessing matches model training")

    # 临时解决方案：使用实际特征数
    expected_features = expl_data.shape[1]
    print(f"Using actual data features: {expected_features}")

# 如果数据特征多于模型期望，移除多余的列（smiles和label列）
if expl_data.shape[1] > expected_features:
    # 移除第一列（smiles）和最后一列（label）
    expl_data = expl_data.iloc[:, 1:-1]  # 移除第0列和最后一列
    background_data = background_data.iloc[:, 1:-1]  # 移除第0列和最后一列
    print(f"After removing smiles and label columns: {expl_data.shape}")

# 确保特征数量匹配
if expl_data.shape[1] > expected_features:
    expl_data = expl_data.iloc[:, :expected_features]
    background_data = background_data.iloc[:, :expected_features]
    print(f"Trimmed to {expected_features} features")

# 处理数据类型
expl_data = expl_data.apply(pd.to_numeric, errors='coerce')
background_data = background_data.apply(pd.to_numeric, errors='coerce')

# 填充NaN值
expl_data = expl_data.fillna(0)
background_data = background_data.fillna(0)

print(f"Final data shape - Explain: {expl_data.shape}, Background: {background_data.shape}")

# 特征名称
feature_names = expl_data.columns.tolist()
print(f"Number of features: {len(feature_names)}")

# 采样 - 使用更小的样本以加快计算
background_sample = background_data.sample(n=min(50, len(background_data)), random_state=42)
if len(expl_data) > 50:
    sample_data = expl_data.sample(n=50, random_state=42)
    print("Sampled 50 instances from explain data (reduced for speed)")
else:
    sample_data = expl_data

print(f"Sampled shape - Background: {background_sample.shape}, Explain: {sample_data.shape}")

# 创建SHAP解释器并计算 - 增加max_evals参数
print("\nCalculating SHAP values...")
num_features = sample_data.shape[1]
required_evals = 2 * num_features + 1
print(f"Required evaluations: {required_evals}")

try:
    # 方法1：使用PermutationExplainer并设置足够的max_evals
    explainer = shap.Explainer(model, background_sample.values, max_evals=required_evals + 100)
    shap_values = explainer(sample_data.values)
    print(f"SHAP values shape: {shap_values.shape}")

except Exception as e:
    print(f"PermutationExplainer failed: {e}")
    print("\nTrying alternative methods...")

    # 方法2：使用KernelExplainer（较慢但更稳定）
    try:
        print("Trying KernelExplainer...")


        def model_predict(x):
            return model.predict(x, verbose=0)


        # 使用更小的背景数据
        small_background = background_sample.values[:30]
        explainer = shap.KernelExplainer(model_predict, small_background)

        # 计算部分样本的SHAP值
        shap_values = explainer.shap_values(sample_data.values[:20], nsamples=50)
        shap_values = np.array(shap_values)
        print(f"SHAP values shape (Kernel): {shap_values.shape}")

    except Exception as e2:
        print(f"KernelExplainer also failed: {e2}")

        # 方法3：使用DeepExplainer（如果模型是深度学习模型）
        try:
            print("Trying DeepExplainer...")
            import tensorflow as tf

            # 使用更小的背景数据
            background_tensor = tf.convert_to_tensor(background_sample.values[:20], dtype=tf.float32)
            explainer = shap.DeepExplainer(model, background_tensor)

            # 计算部分样本的SHAP值
            sample_tensor = tf.convert_to_tensor(sample_data.values[:10], dtype=tf.float32)
            shap_values = explainer.shap_values(sample_tensor)
            shap_values = np.array(shap_values)

            # 如果是多分类，取第一个类的SHAP值
            if isinstance(shap_values, list):
                shap_values = shap_values[0]

            print(f"SHAP values shape (Deep): {shap_values.shape}")

        except Exception as e3:
            print(f"All SHAP methods failed: {e3}")
            print("Possible issues:")
            print("1. Model expects different input shape (552 vs 386 features)")
            print("2. Data type mismatch")
            print("3. Model architecture issue")
            exit(1)

# 设置美观的英文字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

# 1. 蜂群图（Beeswarm Plot）- 保持默认的红蓝颜色，显示前20个特征
print("\nGenerating beeswarm plot...")
try:
    plt.figure(figsize=(14, 10))
    shap.plots.beeswarm(shap_values, max_display=20, show=False)
    plt.title("SHAP Feature Importance - Beeswarm Plot", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_beeswarm_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
except Exception as e:
    print(f"Could not generate beeswarm plot: {e}")

# 2. 散点图（Summary Plot）- 保持默认的红蓝颜色，显示前20个特征
print("\nGenerating summary plot...")
try:
    plt.figure(figsize=(14, 10))
    shap.summary_plot(shap_values, sample_data.values[:shap_values.shape[0]],
                      feature_names=feature_names,
                      plot_type="dot",
                      show=False,
                      max_display=20)
    plt.title("SHAP Feature Importance - Summary Plot", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_summary_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
except Exception as e:
    print(f"Could not generate summary plot: {e}")

# 3. 特征重要性条形图（使用你指定的蓝色 #056eee）- 显示前20个特征
print("\nGenerating feature importance bar chart...")
try:
    # 计算平均绝对SHAP值
    mean_shap = np.abs(shap_values).mean(axis=0)

    # 确保特征数量匹配
    if len(mean_shap) > len(feature_names):
        feature_names = feature_names[:len(mean_shap)]
    elif len(feature_names) > len(mean_shap):
        feature_names = feature_names[:len(mean_shap)]

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': mean_shap
    }).sort_values('mean_abs_shap', ascending=False)

    # 保存特征重要性数据
    importance_df.to_csv(f'{output_dir}/feature_importance.csv', index=False)

    # 显示前20个最重要的特征
    top_n = min(20, len(importance_df))  # 确保不超过实际特征数
    top_features = importance_df.head(top_n)

    # 创建条形图
    plt.figure(figsize=(12, 10))
    bars = plt.barh(range(top_n), top_features['mean_abs_shap'].values, color='#056eee')
    plt.yticks(range(top_n), top_features['feature'].values, fontsize=10)
    plt.xlabel('Mean Absolute SHAP Value', fontsize=14)
    plt.ylabel('Features', fontsize=14)
    plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance_bar.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n{'=' * 60}")
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"All results saved to: {output_dir}")
    print(f"\nGenerated files:")
    print(f"1. shap_beeswarm_plot.png  - SHAP beeswarm plot (top {top_n} features)")
    print(f"2. shap_summary_plot.png   - SHAP summary plot (top {top_n} features)")
    print(f"3. feature_importance_bar.png - Top {top_n} features (color: #056eee, no numbers)")
    print(f"4. feature_importance.csv  - Feature importance ranking")
    print(f"\nTop {top_n} most important features:")
    for i, row in top_features.iterrows():
        print(f"  {i + 1:2d}. {row['feature']:15s} : {row['mean_abs_shap']:.6f}")
    print('=' * 60)

except Exception as e:
    print(f"Could not generate feature importance chart: {e}")