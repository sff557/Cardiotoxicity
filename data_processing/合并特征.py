import pandas as pd
# 读取阴性ChemBERTa特征
neg_chemberta = pd.read_csv(r'E:\transform表征\新hf0.csv', header=None)
neg_chemberta['Label'] = 0

# 读取阳性ChemBERTa特征
pos_chemberta = pd.read_csv(r'E:\transform表征\新hf0.csv', header=None)
pos_chemberta['Label'] = 1

# 合并ChemBERTa数据
all_chemberta = pd.concat([neg_chemberta, pos_chemberta], ignore_index=True)
all_chemberta.to_csv('E:\新hf\hf总_maccs_table.csv', index=False, header=False)