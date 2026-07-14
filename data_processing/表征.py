from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import pandas as pd
import os


def smiles_to_chemberta_vectors(smiles_list, model_name="DeepChem/ChemBERTa-77M-MLM"):
    """
    将SMILES列表转换为ChemBERTa的768维向量
    """
    # 加载预训练的ChemBERTa模型和tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    # 将模型设置为评估模式
    model.eval()

    vectors = []
    valid_smiles = []

    for smiles in smiles_list:
        try:
            # Tokenize SMILES字符串
            inputs = tokenizer(smiles, return_tensors="pt",
                               padding=True, truncation=True, max_length=512)

            # 前向传播
            with torch.no_grad():
                outputs = model(**inputs)

            # 获取[CLS] token的隐藏状态作为分子表示 (768维)
            cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
            vectors.append(cls_embedding)
            valid_smiles.append(smiles)
        except Exception as e:
            print(f"处理SMILES '{smiles}' 时出错: {e}")
            continue

    return np.array(vectors), valid_smiles


def read_smiles_from_file(input_file):
    """
    从文件读取SMILES字符串
    支持格式: .txt, .csv, .smi
    """
    if input_file.endswith('.csv'):
        # 假设CSV文件有一列名为'smiles'
        df = pd.read_csv(input_file)
        if 'smiles' in df.columns:
            return df['smiles'].tolist()
        else:
            # 如果没有'smiles'列，使用第一列
            return df.iloc[:, 0].tolist()
    else:
        # 对于.txt或.smi文件，每行一个SMILES
        with open(input_file, 'r', encoding='utf-8') as f:
            smiles_list = [line.strip() for line in f if line.strip()]
        return smiles_list


def save_vectors_to_file(vectors, smiles_list, output_file):
    """
    将向量保存到文件
    """
    # 创建DataFrame，包含SMILES和对应的向量
    df = pd.DataFrame(vectors)
    df.insert(0, 'smiles', smiles_list)  # 在第一列插入SMILES

    # 设置列名
    column_names = ['smiles'] + [f'feature_{i}' for i in range(vectors.shape[1])]
    df.columns = column_names

    # 保存文件
    if output_file.endswith('.csv'):
        df.to_csv(output_file, index=False)
    else:
        df.to_csv(output_file + '.csv', index=False)

    print(f"向量已保存到: {output_file}")
    return df


# ========== 主要执行部分 ==========

# 1. 输入文件路径 - 修改为您的实际文件路径
input_file = r"E:\阴性阳性汇总\阳性数据.txt"  # 使用原始字符串避免转义问题

# 2. 输出文件路径 - 保存在同一目录下
output_file = r"E:\阴性阳性汇总\阳性chem.csv"  # 输出文件路径

# 3. 读取SMILES数据
print("正在读取SMILES文件...")
try:
    smiles_strings = read_smiles_from_file(input_file)
    print(f"成功读取 {len(smiles_strings)} 个SMILES字符串")

    # 显示前几个SMILES以确认读取正确
    if len(smiles_strings) > 0:
        print(f"前5个SMILES: {smiles_strings[:5]}")
except Exception as e:
    print(f"读取文件时出错: {e}")
    exit()

# 4. 转换为ChemBERTa向量
print("正在转换为ChemBERTa向量...")
try:
    chemberta_vectors, valid_smiles = smiles_to_chemberta_vectors(smiles_strings)
    print(f"成功生成 {len(valid_smiles)} 个分子的向量")
except Exception as e:
    print(f"转换向量时出错: {e}")
    exit()

# 5. 保存结果
print("正在保存向量到文件...")
try:
    result_df = save_vectors_to_file(chemberta_vectors, valid_smiles, output_file)

    # 6. 显示结果信息
    print(f"\n=== 处理完成 ===")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"处理分子数: {len(valid_smiles)}")
    print(f"向量维度: {chemberta_vectors.shape}")  # 应该是 (n_molecules, 768)
except Exception as e:
    print(f"保存文件时出错: {e}")