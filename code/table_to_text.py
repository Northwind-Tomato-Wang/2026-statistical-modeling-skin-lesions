## table_to_text.py
import pandas as pd
import numpy as np

# 1. 模拟加载 ISIC-2024 的元数据表格
# 实际使用时，请把下面这行取消注释，并把括号里的名字换成你下载的真实 csv 文件名：
df = pd.read_csv("D:/isic-2024-challenge/train-metadata.csv")

print("--- 原始表格数据 ---")
print(df)
print("\n")


# 2. 定义一个将“列表属性”转换为“自然语言描述”的核心函数
def row_to_sentence(row):
    # 提取各个字段。如果遇到缺失值 (NaN)，就用 "unknown" 替代

    # 处理年龄 (把浮点数 60.0 转成整数 60)
    age = str(int(row['age_approx'])) if pd.notna(row['age_approx']) else "an unknown age"

    # 处理性别
    sex = str(row['sex']) if pd.notna(row['sex']) else "unknown sex"

    # 处理病灶部位
    anatom_site = str(row['anatom_site_general']) if pd.notna(row['anatom_site_general']) else "an unknown body part"

    # 核心：将它们无缝拼装成一句英文医学描述
    # 比如: "A dermoscopic image of a skin lesion on an 60-year-old male, located on the head/neck."
    if age != "an unknown age":
        sentence = f"A dermoscopic image of a skin lesion on a {age}-year-old {sex}, located on the {anatom_site}."
    else:
        sentence = f"A dermoscopic image of a skin lesion on a patient of {age} and {sex}, located on the {anatom_site}."

    return sentence


# 3. 批量应用这个函数，在表格中生成新的一列叫 'text_description'
df['text_description'] = df.apply(row_to_sentence, axis=1)

# 4. 打印转换后的结果看看效果
print("--- 转换后的句子 ---")
for index, row in df.iterrows():
    print(f"图片ID: {row['isic_id']}")
    print(f"生成的句子: {row['text_description']}\n")

# 5. (最后一步) 将处理好的表格保存下来
df.to_csv('D:/isic-2024-challenge/train-image/isic_2024_with_text.csv', index=False)
print("转换完成，已保存为 isic_2024_with_text.csv")