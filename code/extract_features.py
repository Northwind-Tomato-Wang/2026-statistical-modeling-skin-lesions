## extract_features.py
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com" # 强制使用国内 Hugging Face 镜像加速下载
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import pandas as pd
import numpy as np
import os
from tqdm import tqdm  # 进度条库

# ================= 1. 初始配置 =================
# 检查 CUDA 是否可用并设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 当前使用的计算设备: {device.upper()}")
if device == "cpu":
    print("⚠️ 警告：未检测到 CUDA，正在使用 CPU 运行，速度会非常慢！")

# 数据集路径配置（请根据你的实际情况修改）
CSV_PATH = 'D:/isic-2024-challenge/train-image/isic_2024_with_text.csv'  # 上一步生成的包含文本的表格
IMAGE_DIR = "D:/isic-2024-challenge/train-image/image"  # 存放所有 ISIC 图片的文件夹路径
OUTPUT_FEATURE_PATH = 'D:/isic-2024-challenge/train-image/isic_features.npy'  # 提取后特征保存的文件名

# ================= 2. 加载 PubMedCLIP 模型 =================
print("⏳ 正在加载 PubMedCLIP 模型到显存...")
model_name = "flaviagiammarino/pubmed-clip-vit-base-patch32"
# .to(device) 是灵魂操作，把几十G算力的模型直接搬进显卡
model = CLIPModel.from_pretrained(model_name).to(device)
processor = CLIPProcessor.from_pretrained(model_name)
model.eval()  # 设置为评估模式，关闭 Dropout 等训练专属操作


# ================= 3. 定义特征提取函数 =================
def extract_multimodal_features(image_path, text_description):
    """
    输入：单张图片路径和文本
    输出：融合后的多模态特征向量 (numpy array)
    """
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"读取图片失败: {image_path}, 错误: {e}")
        return None

    # 预处理图片和文本，并将其转移到显卡 (.to(device))
    inputs = processor(text=[text_description], images=image, return_tensors="pt", padding=True).to(device)

    # torch.no_grad() 告诉显卡：我们只提取特征，不更新模型参数，这能节省大量显存并提速
    with torch.no_grad():
        outputs = model(**inputs)

        # 提取图像特征和文本特征 (通常是 512 维的向量)
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds

        # 特征融合：最简单的做法是把它们拼接在一起 (512 + 512 = 1024 维)
        fused_features = torch.cat((image_embeds, text_embeds), dim=1)

    # 将特征从显卡拉回内存 (cpu)，并转成 numpy 数组以便后续保存
    return fused_features.cpu().numpy().flatten()


# ================= 4. 批量处理数据集 =================
def main():
    print(f"📖 正在读取数据表: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    all_features = []
    valid_indices = []  # 记录成功提取特征的行索引，防止因为个别图片损坏导致数据错位

    print("🔥 开始批量提取特征 (CUDA 加速中)...")
    # tqdm 包装 iterrows()，让你在控制台能看到剩余时间和进度条
    for index, row in tqdm(df.iterrows(), total=len(df)):
        # 假设你的图片名是 isic_id 加上 .jpg 后缀
        img_filename = str(row['isic_id']) + ".jpg"
        img_path = os.path.join(IMAGE_DIR, img_filename)
        text_desc = row['text_description']

        feature_vector = extract_multimodal_features(img_path, text_desc)

        if feature_vector is not None:
            all_features.append(feature_vector)
            valid_indices.append(index)

    # ================= 5. 保存结果 =================
    # 将列表转换成大型的 numpy 矩阵
    feature_matrix = np.array(all_features)

    print(f"\n✅ 特征提取完成！")
    print(f"总计成功提取 {len(all_features)} 条数据。")
    print(f"特征矩阵的形状为: {feature_matrix.shape} (样本数, 特征维度)")

    # 保存特征矩阵到本地
    np.save(OUTPUT_FEATURE_PATH, feature_matrix)
    print(f"💾 特征已永久保存至: {OUTPUT_FEATURE_PATH}")

    # 可选：如果你想保持严格的对应关系，可以把成功提取的 ID 也存下来
    # valid_df = df.iloc[valid_indices]
    # valid_df.to_csv('isic_2024_valid_processed.csv', index=False)


if __name__ == "__main__":
    main()