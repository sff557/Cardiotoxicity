from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import pandas as pd
import os


def smiles_to_pubchem_fingerprint_csv(input_file, output_file):
    """
    将SMILES文本文件转换为PubChem指纹CSV文件
    输出格式：每列代表一个指纹位（PubChem_0到PubChem_880）
    """
    print("SMILES转PubChem指纹（CSV格式）")
    print(f"输入: {input_file}")
    print(f"输出: {output_file}")
    print("开始处理...")

    # 读取原始SMILES文件
    compounds = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line and not line.startswith('#'):  # 跳过空行和注释
                parts = line.split()
                smiles = parts[0]  # 原始SMILES
                name = parts[1] if len(parts) > 1 else f"Mol_{line_num}"
                compounds.append((name, smiles))

    print(f"找到 {len(compounds)} 个分子")

    # 创建结果列表，每列代表一个指纹位
    results = []

    for name, smiles in compounds:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            try:
                # 生成PubChem指纹（881位）
                fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=881)

                # 创建分子数据字典，包含名称和SMILES
                mol_data = {
                    'Name': name,
                    'SMILES': smiles
                }

                # 添加881个指纹位列
                for i in range(881):
                    mol_data[f'PubChem_{i}'] = 1 if fp.GetBit(i) else 0

                results.append(mol_data)
                print(f"✓ {name}")

            except Exception as e:
                print(f"✗ {name}: 指纹生成失败 - {str(e)}")
                # 创建一个全0的指纹行
                mol_data = {'Name': name, 'SMILES': smiles}
                for i in range(881):
                    mol_data[f'PubChem_{i}'] = 0
                results.append(mol_data)
        else:
            print(f"✗ {name}: 无效的SMILES")
            # 创建一个全0的指纹行
            mol_data = {'Name': name, 'SMILES': smiles}
            for i in range(881):
                mol_data[f'PubChem_{i}'] = 0
            results.append(mol_data)

    # 保存为CSV
    df = pd.DataFrame(results)

    # 重新排列列：Name, SMILES, 然后是PubChem_0到PubChem_880
    column_order = ['Name', 'SMILES'] + [f'PubChem_{i}' for i in range(881)]
    df = df[column_order]

    df.to_csv(output_file, index=False)

    # 统计信息
    print(f"\n处理完成!")
    print(f"总分子数: {len(compounds)}")
    print(f"列数: {len(df.columns)} (Name, SMILES + 881个指纹位)")
    print(f"行数: {len(df)}")
    print(f"结果保存到: {output_file}")

    # 显示前几行和前几列
    print("\n预览 (前3行，前10列):")
    print(df.iloc[:3, :12].to_string(index=False))


# 使用 - 修改这里的文件路径
if __name__ == "__main__":
    input_path = "E:/阴性阳性汇总/阳性数据.txt"  # 输入文件路径
    output_path = "E:/阴性阳性汇总/阳性pubchem.csv"  # 输出文件路径

    # 检查输入文件
    if not os.path.exists(input_path):
        print(f"错误: 文件 {input_path} 不存在")
        exit(1)

    smiles_to_pubchem_fingerprint_csv(input_path, output_path)