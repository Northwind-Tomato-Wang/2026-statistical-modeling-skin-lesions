## train_classifier.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import numpy as np

# ================= 1. 加载数据与标签清洗 =================
print("正在加载特征和标签...")
# 1. 加载你提取出来的特征矩阵 (X)
X = np.load('D:/isic-2024-challenge/train-image/isic_features.npy')

# 2. 加载原始表格 (包含标签 y)
df = pd.read_csv("D:/isic-2024-challenge/train-metadata.csv")

# 3. 定位到你的标签列
TARGET_COLUMN = 'iddx_1'

# ⚠️ 关键步骤：数据对齐与清洗
# 现实中的数据集难免有缺失值，我们需要先找出那些明确标注了良恶性的数据行
valid_mask = df[TARGET_COLUMN].isin(['Benign', 'Malignant'])
valid_indices = df[valid_mask].index

# 根据有效的索引，同时过滤表格和特征矩阵，保证 X 和 y 绝对对齐！
df_clean = df.loc[valid_indices].copy()
X_clean = X[valid_indices]

# 4. 标签数字化 (Label Encoding)
# 字典映射：良性(Benign) -> 0, 恶性(Malignant) -> 1
label_map = {'Benign': 0, 'Malignant': 1}
y_clean = df_clean[TARGET_COLUMN].map(label_map).values

print(f"✅ 数据清洗完毕！有效特征维度: {X_clean.shape}, 标签数量: {y_clean.shape}")

# ================= 2. 划分训练集和测试集 =================
# 注意：这里要把 X 换成 X_clean，y 换成 y_clean
X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42, stratify=y_clean)
print(f"训练集大小: {X_train.shape[0]} | 测试集大小: {X_test.shape[0]}")

# ... (后面的模型训练和评估代码保持不变，正常运行即可！)

# ================= 3. 训练大数据优化的机器学习模型 =================
print("\n🚀 开始训练线性分类器 (Logistic Regression，极速版)...")
# max_iter=1000 防止收敛过慢报错，n_jobs=-1 开启多核并行
lr_model = LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42, class_weight='balanced')
lr_model.fit(X_train, y_train)

print("🌲 开始训练随机森林分类器 (开启 CPU 全核火力)...")
# n_jobs=-1 是大数据处理的神器，它会让你的电脑全力以赴
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
rf_model.fit(X_train, y_train)


# ================= 4. 预测与评估 =================
def evaluate_model(model, model_name):
    print(f"\n========== {model_name} 评估报告 ==========")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"✅ 整体准确率 (Accuracy): {acc * 100:.2f}%")

    print("\n📊 详细分类报告:")
    print(classification_report(y_test, y_pred))

    if len(np.unique(y_test)) == 2:  # 这里改成 y_test 更严谨
        auc = roc_auc_score(y_test, y_prob[:, 1])
        print(f"📈 AUC 面积: {auc:.4f}")


# 查看成绩单
evaluate_model(lr_model, "Linear Model (逻辑回归极速版)")
# evaluate_model(rf_model, "Random Forest (随机森林多核版)")