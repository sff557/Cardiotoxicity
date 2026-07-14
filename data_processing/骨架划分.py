import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import random
import os

# ========== 配置 ==========
input_path = "C:/Users/JOHN/Desktop/原始SMILES数据/hf_cleaned.csv"
output_dir = "E:/骨架划分"
train_ratio = 0.8
random.seed(42)
np.random.seed(42)

os.makedirs(output_dir, exist_ok=True)

# ========== 主程序 ==========
df = pd.read_csv(input_path)
print(f"原始数据: {len(df)}")


# 计算骨架（简化修正版）
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # 直接使用GetScaffoldForMol
    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold_mol) if scaffold_mol else None


df["scaffold"] = df["smiles"].apply(get_scaffold)
df = df.dropna(subset=["scaffold"]).reset_index(drop=True)
print(f"有效数据: {len(df)}")

# 按标签分别划分
train_idx, test_idx = [], []

for label in [0, 1]:
    df_label = df[df["label"] == label]
    n_train = int(len(df_label) * train_ratio)

    # 按骨架分组
    groups = defaultdict(list)
    for idx, row in df_label.iterrows():
        groups[row["scaffold"]].append(row.name)

    # 按大小降序排序
    groups = sorted(groups.values(), key=len, reverse=True)

    # 分配
    train, test = [], []
    for group in groups:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        else:
            test.extend(group)

    train_idx.extend(train)
    test_idx.extend(test)
    print(f"Label {label}: 训练={len(train)}, 测试={len(test)}")

# 保存
df.loc[train_idx].drop(columns=["scaffold"]).to_csv(os.path.join(output_dir, "hf train.csv"), index=False)
df.loc[test_idx].drop(columns=["scaffold"]).to_csv(os.path.join(output_dir, "hf test.csv"), index=False)

print(f"\n训练集: {len(train_idx)} (正:{(df.loc[train_idx, 'label'] == 1).sum()})")
print(f"测试集: {len(test_idx)} (正:{(df.loc[test_idx, 'label'] == 1).sum()})")
print(f"✓ 完成，文件已保存到: {output_dir}")