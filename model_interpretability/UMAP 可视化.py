import pandas as pd
import umap
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
train_data = pd.read_csv("E:/训练集测试集3/haX_train_pubchem.csv")
test_data = pd.read_csv("E:/训练集测试集3/haX_test_pubchem.csv")

# 方法：使用列位置提取特征
if train_data.shape[1] == 883:  # smiles + 881特征 + label = 883
    train_features = train_data.iloc[:, 1:882]
    test_features = test_data.iloc[:, 1:882]
elif train_data.shape[1] == 882:
    train_features = train_data.iloc[:, 1:882]
    test_features = test_data.iloc[:, 1:882]
else:
    # 排除smiles和label列
    train_features = train_data.drop(['smiles', 'label'], axis=1, errors='ignore')
    test_features = test_data.drop(['smiles', 'label'], axis=1, errors='ignore')

# 检查特征类型
if set(np.unique(train_features.values)).issubset({0, 1}):
    metric = 'jaccard'
else:
    metric = 'euclidean'

# UMAP降维
reducer = umap.UMAP(n_components=2, random_state=42, metric=metric)
train_embeddings = reducer.fit_transform(train_features)
test_embeddings = reducer.transform(test_features)

# 可视化
plt.figure(figsize=(12, 8))

scatter1 = plt.scatter(train_embeddings[:, 0], train_embeddings[:, 1],
                      color='red', label='Training Set',
                      s=40, alpha=0.6)

scatter2 = plt.scatter(test_embeddings[:, 0], test_embeddings[:, 1],
                      color='blue', label='Test Set',
                      s=40, alpha=0.6)

plt.title(f'UMAP of {train_features.shape[1]}D PubChem Fingerprints', fontsize=16)
plt.xlabel('UMAP Dimension 1', fontsize=12)
plt.ylabel('UMAP Dimension 2', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# 保存
output_path = "E:/UMAP/pubchem_umap.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')

plt.show()