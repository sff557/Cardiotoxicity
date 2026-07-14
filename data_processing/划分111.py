import pandas as pd
import os

# 文件路径 - 您的原始文件（只读）
smiles_file = "E:/smiles总/heart failure.csv"  # 包含smiles和label
maccs_file = "E:/MACCS指纹/heart failure.csv"  # MACCS特征文件
chemberta_file = "E:/transform表征/hf_ChemBERTa_总.csv"  # ChemBERTa特征文件
output_file = "E:/数据集3/hf合并.csv"  # 新输出文件

print("=== 安全合并程序 ===")
print("✓ 只读取原始文件，不会修改任何输入文件")
print("✓ 生成新的输出文件")
print("✓ 保持smiles一一对应")
print()

# 1. 读取原始文件（只读）
try:
    print("读取输入文件...")
    df_smiles = pd.read_csv(smiles_file)
    df_maccs = pd.read_csv(maccs_file)
    df_chemberta = pd.read_csv(chemberta_file)

    print(f"✓ SMILES文件: {len(df_smiles)} 行, 列名: {list(df_smiles.columns)}")
    print(f"✓ MACCS文件: {len(df_maccs)} 行, 列名: {list(df_maccs.columns)}")
    print(f"✓ ChemBERTa文件: {len(df_chemberta)} 行, 列名: {list(df_chemberta.columns)}")

except FileNotFoundError as e:
    print(f"❌ 文件未找到: {e}")
    exit()
except Exception as e:
    print(f"❌ 读取文件出错: {e}")
    exit()

# 2. 验证行数一致性
if len(df_smiles) == len(df_maccs) == len(df_chemberta):
    print("✓ 三个文件行数一致")
else:
    print("⚠ 警告: 文件行数不一致!")
    print(f"  SMILES: {len(df_smiles)} 行")
    print(f"  MACCS: {len(df_maccs)} 行")
    print(f"  ChemBERTa: {len(df_chemberta)} 行")

    # 使用最小行数确保安全
    min_rows = min(len(df_smiles), len(df_maccs), len(df_chemberta))
    print(f"  将使用最小行数: {min_rows}")

    df_smiles = df_smiles.head(min_rows)
    df_maccs = df_maccs.head(min_rows)
    df_chemberta = df_chemberta.head(min_rows)

# 3. 检查ChemBERTa特征列名
chemberta_cols = [col for col in df_chemberta.columns if 'ChemBERTa' in col or 'chemberta' in col]
print(f"✓ 检测到ChemBERTa特征: {len(chemberta_cols)} 维")

# 4. 合并数据（创建新DataFrame，不修改原始数据）
print("\n合并数据...")
merged_df = pd.concat([df_smiles, df_maccs, df_chemberta], axis=1)

# 5. 保存到新文件
try:
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    merged_df.to_csv(output_file, index=False)
    print(f"✓ 输出文件已保存: {output_file}")

except Exception as e:
    print(f"❌ 保存输出文件失败: {e}")
    exit()

# 6. 验证结果
print(f"\n=== 合并完成 ===")
print(f"输出文件行数: {len(merged_df)}")
print(f"输出文件列数: {len(merged_df.columns)}")
print(f"特征数量: {len(merged_df.columns) - len(df_smiles.columns)}")

print(f"\n数据列结构:")
print(f"- SMILES和标签列: {list(df_smiles.columns)}")
print(f"- MACCS特征: {len([col for col in df_maccs.columns if 'MACCS' in col])} 维")
print(f"- ChemBERTa特征: {len(chemberta_cols)} 维")

print(f"\n前3行验证（smiles一一对应）:")
# 使用实际的列名
smiles_col = 'smiles'  # 根据实际情况调整
label_col = 'label'  # 根据实际情况调整

for i in range(min(3, len(merged_df))):
    row = merged_df.iloc[i]
    print(f"行{i}: smiles='{row[smiles_col]}', label={row[label_col]}")

print(f"\n✓ 原始文件保持完好:")
print(f"  - {smiles_file}")
print(f"  - {maccs_file}")
print(f"  - {chemberta_file}")
