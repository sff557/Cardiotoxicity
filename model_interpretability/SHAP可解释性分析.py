import matplotlib
matplotlib.use('Agg')  # 必须在import pyplot之前设置
import shap
import pandas as pd
import numpy as np
import joblib  # 用于加载pkl文件
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

# 创建输出目录
output_dir = 'E:/shap1'
os.makedirs(output_dir, exist_ok=True)

# ============ 1. 加载模型（使用joblib加载pkl文件） ============
print("Loading Random Forest model...")
model_path = 'E:/RF_MACCS_Results/hb_rf_model.pkl'
model = joblib.load(model_path)
print(f"Model loaded successfully! Model type: {type(model).__name__}")

# 加载数据
expl_data = pd.read_csv(r'E:\训练集测试集\hbX_test_maccs.csv', header=0)
background_data = pd.read_csv(r'E:\训练集测试集\hbX_train_maccs.csv', header=0)

print(f"Original explain data shape: {expl_data.shape}")
print(f"Original background data shape: {background_data.shape}")

# ============ 2. 数据预处理 ============
print("\nPreprocessing data...")

# 移除第一列（smiles/ID列）和最后一列（label列）
expl_data = expl_data.iloc[:, 1:-1]
background_data = background_data.iloc[:, 1:-1]
print(f"After removing smiles and label columns: {expl_data.shape}")

# 处理数据类型
expl_data = expl_data.apply(pd.to_numeric, errors='coerce').fillna(0)
background_data = background_data.apply(pd.to_numeric, errors='coerce').fillna(0)

print(f"Final data shape - Explain: {expl_data.shape}, Background: {background_data.shape}")

# 特征名称
feature_names = expl_data.columns.tolist()
print(f"Number of features: {len(feature_names)}")

# 采样（减少样本数加快计算）
background_sample = background_data.sample(n=min(50, len(background_data)), random_state=42)
sample_data = expl_data.sample(n=min(100, len(expl_data)), random_state=42)

print(f"Sampled shape - Background: {background_sample.shape}, Explain: {sample_data.shape}")

# ============ 3. 创建SHAP解释器并计算 ============
print("\nCalculating SHAP values (this may take a few minutes)...")

# 定义预测函数（返回正类概率）
def predict_fn(x):
    return model.predict_proba(x)[:, 1]

# 使用KernelExplainer（适用于任何模型）
background_small = background_sample.values[:30]
explainer = shap.KernelExplainer(predict_fn, background_small)
shap_values = explainer.shap_values(sample_data.values[:50], nsamples=50)

print(f"SHAP values shape: {shap_values.shape}")

# 处理SHAP值（如果是二分类，取正类）
if isinstance(shap_values, list):
    if len(shap_values) == 2:
        shap_values_2d = shap_values[1]
    else:
        shap_values_2d = shap_values[0]
else:
    shap_values_2d = shap_values

print(f"Final SHAP shape: {shap_values_2d.shape}")

# 设置美观的英文字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12

# ============ 4. 条形图（蓝色 #056eee） ============
print("\nGenerating bar plot...")
plt.figure(figsize=(14, 10))
shap.summary_plot(shap_values_2d, sample_data.values[:50],
                  feature_names=feature_names,
                  color="#056eee",
                  plot_type="bar",
                  show=False,
                  max_display=20)
plt.title("")
plt.tight_layout()
plt.savefig(f'{output_dir}/hb_rf_maccs_shap_bar_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {output_dir}/hb_rf_maccs_shap_bar_plot.png")

# ============ 5. 散点图/蜂窝图（默认红蓝） ============
print("Generating dot plot...")
plt.figure(figsize=(14, 10))
shap.summary_plot(shap_values_2d, sample_data.values[:50],
                  feature_names=feature_names,
                  plot_type="dot",
                  show=False,
                  max_display=20)
plt.title("")
plt.tight_layout()
plt.savefig(f'{output_dir}/hb_rf_maccs_shap_dot_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {output_dir}/hb_rf_maccs_shap_dot_plot.png")

# ============ 6. 保存SHAP值 ============
print("Saving SHAP values...")
shap_df = pd.DataFrame(shap_values_2d, columns=feature_names)
shap_df.to_csv(f'{output_dir}/hb_rf_maccs_shap_values.csv', index=False)

# ============ 7. 计算并保存特征重要性 ============
mean_shap = np.abs(shap_values_2d).mean(axis=0)
importance_df = pd.DataFrame({
    'feature': feature_names,
    'mean_abs_shap': mean_shap,
    'rank': range(1, len(feature_names) + 1)
}).sort_values('mean_abs_shap', ascending=False)
importance_df['rank'] = range(1, len(importance_df) + 1)
importance_df.to_csv(f'{output_dir}/hb_rf_maccs_feature_importance.csv', index=False)

# ============ 8. Top 20特征重要性条形图 ============
print("Generating feature importance bar chart (Top 20)...")
top_n = 20
top_features = importance_df.head(top_n)

plt.figure(figsize=(12, 10))
colors = ['#056eee'] * top_n
bars = plt.barh(range(top_n), top_features['mean_abs_shap'].values, color=colors, edgecolor='black', alpha=0.85)
plt.yticks(range(top_n), top_features['feature'].values, fontsize=10)
plt.title("")
plt.xlabel('Mean Absolute SHAP Value', fontsize=14)
plt.ylabel('Features', fontsize=14)
plt.gca().invert_yaxis()
plt.grid(axis='x', linestyle='--', alpha=0.3)

# 添加数值标签
for i, (bar, value) in enumerate(zip(bars, top_features['mean_abs_shap'].values)):
    plt.text(value + 0.0005, bar.get_y() + bar.get_height()/2,
             f'{value:.4f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(f'{output_dir}/hb_rf_maccs_top20_features_bar.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {output_dir}/hb_rf_maccs_top20_features_bar.png")

# ============ 9. 蜂群图 ============
print("Generating beeswarm plot...")
# 创建Explanation对象
expected_val = explainer.expected_value
if isinstance(expected_val, list):
    expected_val = expected_val[1] if len(expected_val) > 1 else expected_val[0]

explanation = shap.Explanation(
    values=shap_values_2d,
    base_values=expected_val,
    data=sample_data.values[:50],
    feature_names=feature_names
)

plt.figure(figsize=(14, 10))
shap.plots.beeswarm(explanation, max_display=20, show=False)
plt.title("")
plt.tight_layout()
plt.savefig(f'{output_dir}/hb_rf_maccs_shap_beeswarm_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {output_dir}/hb_rf_maccs_shap_beeswarm_plot.png")

# ============ 10. 输出结果 ============
print(f"\n{'='*60}")
print("ANALYSIS COMPLETED SUCCESSFULLY!")
print(f"All results saved to: {output_dir}")
print(f"\nGenerated files:")
print(f"1. hb_rf_maccs_shap_bar_plot.png         - SHAP bar plot (color: #056eee)")
print(f"2. hb_rf_maccs_shap_dot_plot.png        - SHAP summary plot (default red-blue)")
print(f"3. hb_rf_maccs_shap_beeswarm_plot.png   - SHAP beeswarm plot (default red-blue)")
print(f"4. hb_rf_maccs_top20_features_bar.png   - Top 20 features bar chart")
print(f"5. hb_rf_maccs_shap_values.csv          - All SHAP values")
print(f"6. hb_rf_maccs_feature_importance.csv   - Feature importance ranking")
print(f"\nTop {top_n} most important features:")
for i, row in top_features.iterrows():
    print(f"  {row['rank']:2d}. {row['feature']:20s} : {row['mean_abs_shap']:.6f}")
print('='*60)