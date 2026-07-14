import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
import os


def generate_maccs_fingerprints_with_errors(smiles_list):
    fingerprints = []
    successful_smiles = []
    failed_smiles = []

    for i, smiles in enumerate(smiles_list):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                fp = AllChem.GetMACCSKeysFingerprint(mol)
                fingerprints.append(fp)
                successful_smiles.append(smiles)
            else:
                print(f"警告: 无法解析SMILES (索引 {i}): {smiles}")
                failed_smiles.append((i, smiles, "MolFromSmiles返回None"))
        except Exception as e:
            print(f"警告: 解析SMILES时出错 (索引 {i}): {smiles}")
            print(f"错误信息: {str(e)}")
            failed_smiles.append((i, smiles, str(e)))

    return fingerprints, successful_smiles, failed_smiles


def main():
    # 读取SMILES文件
    file_path = "E:/smiles.txt/heart failure 1.txt"  # 请修改为您的实际文件路径
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            smiles_list = [line.strip() for line in f if line.strip()]

        print(f"从文件读取了 {len(smiles_list)} 个SMILES字符串")

        # 生成指纹并记录错误
        fingerprints, successful_smiles, failed_smiles = generate_maccs_fingerprints_with_errors(smiles_list)

        # 输出结果统计
        print(f"\nMACCS指纹结果:")
        print(f"总SMILES数量: {len(smiles_list)}")
        print(f"有效分子数量: {len(successful_smiles)}")
        print(f"失败分子数量: {len(failed_smiles)}")
        print(f"成功率: {(len(successful_smiles) / len(smiles_list)) * 100:.2f}%")

        if fingerprints:
            # 转换为numpy数组
            fingerprint_array = np.array(fingerprints)
            print(f"指纹维度: {fingerprint_array.shape}")

            # 创建输出目录
            output_dir = "E:/新hf/HF1"
            os.makedirs(output_dir, exist_ok=True)

            # 创建包含SMILES的DataFrame
            # 生成指纹列名 (MACCS_0 到 MACCS_166)
            fingerprint_columns = [f'MACCS_{i}' for i in range(167)]

            # 创建DataFrame，第一列是SMILES，后面是指纹
            df_with_smiles = pd.DataFrame(fingerprint_array, columns=fingerprint_columns)
            df_with_smiles.insert(0, 'SMILES', successful_smiles)  # 在第一列插入SMILES

            # 保存为CSV（包含SMILES列）
            csv_path = os.path.join(output_dir, "heart failure_1_maccs_with_smiles.csv")
            df_with_smiles.to_csv(csv_path, index=False)
            print(f"CSV指纹文件已保存 (包含SMILES): {csv_path}")

            # 保存为NumPy文件（不包含SMILES，纯指纹数据）
            npy_path = os.path.join(output_dir, "heart failure_1_maccs.npy")
            np.save(npy_path, fingerprint_array)
            print(f"NumPy指纹文件已保存: {npy_path}")

            # 保存成功的SMILES列表
            success_smiles_path = os.path.join(output_dir, "successful_smiles.txt")
            with open(success_smiles_path, 'w', encoding='utf-8') as f:
                for smiles in successful_smiles:
                    f.write(smiles + '\n')
            print(f"成功转化的SMILES列表已保存: {success_smiles_path}")

        # 输出和保存失败信息
        if failed_smiles:
            print(f"\n转化失败的分子 ({len(failed_smiles)}个):")
            for idx, smiles, error in failed_smiles:
                print(f"索引 {idx}: {smiles}")
                print(f"错误: {error}\n")

            # 保存失败列表
            failed_df = pd.DataFrame(failed_smiles, columns=['原始索引', 'SMILES', '错误信息'])
            failed_path = os.path.join(output_dir, "failed_smiles.csv")
            failed_df.to_csv(failed_path, index=False)
            print(f"失败分子列表已保存: {failed_path}")

        print("\n处理完成!")

    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
    except Exception as e:
        print(f"发生错误: {str(e)}")


if __name__ == "__main__":
    main()