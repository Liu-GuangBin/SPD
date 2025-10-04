import numpy as np
from numpy.random import shuffle

# 加载数据（假设已进行MinMax归一化）
x_train_origin = np.load('./x_clean_array.npy')
x_test_poison = np.load('./x_poison_array.npy')

# 随机打乱正常数据
shuffle(x_train_origin)

# 划分基准集与测试集
x_train = x_train_origin[:3000]  # 基准集 (3000,)
x_test_clean = x_train_origin[3000:]  # 正常测试集 (3000,)
x_test_poison = x_test_poison   # 异常测试集 (3000, )


# 计算每个特征的均值与方差（沿样本轴）
baseline_mean = np.mean(x_train, axis=0)  # 形状 (512,)
baseline_std = np.std(x_train, axis=0)  # 形状 (512,)

# 添加微小值防止除零错误
epsilon = 1e-10
baseline_std = np.where(baseline_std < epsilon, epsilon, baseline_std)



import numpy as np
from scipy.linalg import pinv
from scipy.stats import wasserstein_distance


class DistanceMetrics2025:
    """2025年优化版距离计算工具（支持CPU/GPU）"""

    ##欧式
    @staticmethod
    def euclidean_distance(X, baseline_data=None):
        """
        计算样本到基准均值的欧式距离（2025年安全计算标准）

        参数：
            X : (n_samples, n_features) - 待测数据
            baseline_data : (m_samples, n_features) - 基准数据集，若None则用X自身作为基准
        返回：
            distances : (n_samples,) - 每个样本到基准均值的距离
        """
        # 计算基准均值（兼容空输入）
        baseline_mean = np.mean(baseline_data, axis=0) if baseline_data is not None else np.mean(X, axis=0)

        # 安全计算（防止数值溢出）
        diff = X - baseline_mean
        squared_dist = np.einsum('ij,ij->i', diff, diff)  # 比np.sum 更快且内存友好
        return np.sqrt(squared_dist, dtype=np.float64)  # 强制高精度避免舍入误差


    ##马氏
    @staticmethod
    def mahalanobis_distance(X, baseline_data):
        """
        马氏距离（协方差调整距离）
        参数：
            X : (n_samples, n_features)
            baseline_data : (m_samples, n_features)
        返回：
            distances : (n_samples,)
        """
        mean = np.mean(baseline_data, axis=0)
        cov = np.cov(baseline_data, rowvar=False)
        cov_inv = pinv(cov)
        delta = X - mean
        return np.sqrt(np.einsum('ij,ij->i', delta @ cov_inv, delta))


test_clean_scores =  DistanceMetrics2025.mahalanobis_distance(x_test_clean, x_train)
test_poison_scores =  DistanceMetrics2025.mahalanobis_distance(x_test_poison, x_train)

train_scores =  DistanceMetrics2025.mahalanobis_distance(x_train, x_train)

# 合并分数
all_scores = np.concatenate([test_clean_scores, test_poison_scores])

# 对应的标签
labels = np.concatenate([np.zeros(len(test_clean_scores)), np.ones(len(test_poison_scores))])

# 计算 ROC AUC
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(labels, all_scores)
print(f"ROC AUC: {auc}")



import pandas as pd

stats = pd.DataFrame({
    'Dataset': ['Train', 'Test_Clean', 'Test_Poison'],
    'Mean_Score': [np.mean(train_scores), np.mean(test_clean_scores), np.mean(test_poison_scores)],
    'Std_Score': [np.std(train_scores), np.std(test_clean_scores), np.std(test_poison_scores)],
    'Max_Score': [np.max(train_scores), np.max(test_clean_scores), np.max(test_poison_scores)]
})
print(stats)


######################

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 示例数据
np.random.seed(42)

# 加载激活值数据
normal_scores_origin = test_clean_scores
anomaly_scores_origin = test_poison_scores

# 限制数据量以提高计算效率
normal_scores = normal_scores_origin
anomaly_scores = anomaly_scores_origin


scores = {
    'normal': normal_scores,
    'anomaly': anomaly_scores
}

frr_list = [0.01]
frr_scores={}
for frr in frr_list:
    # 计算阈值
    threshold = np.percentile(normal_scores_origin, 100 * (1 - frr))
    frr_scores[frr] = threshold


# 将新的正常样本分数添加到现有数据中
for score in frr_scores.values():
    scores['normal'] = np.append(scores['normal'], score)


# 计算中位数
median_normal = np.median(scores['normal'])
median_anomaly = np.median(scores['anomaly'])

# 将数据转换为适合绘图的格式
data = {
    'Type': ['Normal'] * len(scores['normal']) + ['Anomaly'] * len(scores['anomaly']),
    'Score': np.concatenate([scores['normal'], scores['anomaly']])
}

df = pd.DataFrame(data)

# 绘制小提琴图
plt.figure(figsize=(8, 6))
ax= sns.violinplot(x='Type', y='Score', data=df, inner=None,
               palette={'Normal': '#ABC9EA', 'Anomaly': '#EFB792'})

# # 添加中位数标记线
# plt.axhline(median_normal, color='skyblue', linestyle='dotted')
# plt.axhline(median_anomaly, color='red', linestyle='--')

# 在图表中标注新增的正常样本分数和对应的FRR
for frr, score in frr_scores.items():
    plt.axhline(score, color='red', linestyle='dashdot',linewidth=2,
                label=f'FRR={frr} Threshold')

# 添加图例
plt.legend()
# 移除y轴刻度标签
ax.set_yticklabels([])

# 设置图形属性
plt.title('', fontsize=24)
plt.xlabel('Sample Type', fontsize=14)
plt.ylabel('Score', fontsize=14)


# Adjust layout
plt.tight_layout()

# Save as SVG
plt.savefig('score_distribution.svg', format='svg', dpi=300, bbox_inches='tight')

# Show plot
plt.show()



############
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


# 合并分数
all_scores = np.concatenate([normal_scores, anomaly_scores])

# 对应的标签
labels = np.concatenate([np.ones(len(normal_scores)), np.zeros(len(anomaly_scores))])  # 1 表示正常，0 表示异常

# 定义 FRR 列表
frr_list = [0.005,0.01, 0.02,0.03,0.04,0.05,0.10]

# 计算不同 FRR 下的 TP, TN, FP, FN, FAR, Precision, Recall, F1
results = []

for frr in frr_list:
    # 计算阈值
    threshold = np.percentile(normal_scores, 100 * (1 - frr))

    # 根据阈值进行预测
    predictions = (all_scores <= threshold).astype(int)

    # 计算混淆矩阵
    cm = confusion_matrix(labels, predictions)
    print(cm)


    # 提取 TP, TN, FP, FN
    TN, FP, FN, TP = cm.ravel()

    # 计算 FAR
    far = FP / (FP + TN)

    # 计算 Precision, Recall, F1
    precision = precision_score(labels, predictions)
    recall = recall_score(labels, predictions)
    f1 = f1_score(labels, predictions)

    results.append({
        'FRR': frr,
        'Threshold': threshold,
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'FAR': far,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    })

# 打印结果
for result in results:
    print(f"FRR: {result['FRR']}, Threshold: {result['Threshold']:.6f}, "
          f"TP: {result['TP']}, TN: {result['TN']}, FP: {result['FP']}, FN: {result['FN']}, "
          f"FAR: {result['FAR']:.4f}, Precision: {result['Precision']:.4f}, "
          f"Recall: {result['Recall']:.4f}, F1: {result['F1']:.4f}")