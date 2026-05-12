import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from scipy.stats import spearmanr
from collections import defaultdict
import warnings

def get_predicted_labels(pred):
    """从概率向量中获取预测的类别标签(0-4)"""
    return np.argmax(pred, axis=1)

# 1. 整体性能指标
def accuracy(pred, label):
    from sklearn.metrics import accuracy_score
    pred_labels = get_predicted_labels(pred)
    return accuracy_score(label, pred_labels)

def quadratic_weighted_kappa(pred, label):
    """计算二次加权卡帕系数(QWK)"""
    from sklearn.metrics import cohen_kappa_score
    pred_labels = get_predicted_labels(pred)
    return cohen_kappa_score(label, pred_labels, weights='quadratic')

def mean_absolute_error(pred, label):
    """计算平均绝对误差(MAE)"""
    pred_labels = get_predicted_labels(pred)
    return np.mean(np.abs(pred_labels - label))

# 2. 类别特异性指标
def macro_f1_score(pred, label):
    """计算宏平均F1分数"""
    from sklearn.metrics import f1_score
    pred_labels = get_predicted_labels(pred)
    return f1_score(label, pred_labels, average='macro', zero_division=0)

def confusion_matrix_metrics(pred, label):
    """计算混淆矩阵并返回"""
    pred_labels = get_predicted_labels(pred)
    return confusion_matrix(label, pred_labels, labels=[0, 1, 2, 3, 4])

def per_class_metrics(pred, label):
    """计算每个类别的精确率、召回率和F1分数"""
    from sklearn.metrics import precision_score, recall_score, f1_score
    pred_labels = get_predicted_labels(pred)
    
    precision = precision_score(label, pred_labels, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)
    recall = recall_score(label, pred_labels, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)
    f1 = f1_score(label, pred_labels, average=None, labels=[0, 1, 2, 3, 4], zero_division=0)
    
     # 2. 计算每个级别的低估率和加权低估率
    level_stats = defaultdict(lambda: [0, 0, 0])  # [总样本数, 低估样本数, 总低估程度]
    for t, p in zip(label, pred_labels):
        level_stats[t][0] += 1  # 累计该级别的总样本数
        if t > p:  # 判定为低估
            d = t - p  # 低估程度（差距）
            level_stats[t][1] += 1  # 累计低估样本数
            level_stats[t][2] += d  # 累计总低估程度

    # 整理低估相关指标（确保0-4级均被包含，即使样本数为0）
    underestimate_rate = {}
    weighted_underestimate_rate = {}
    for cls in [0, 1, 2, 3, 4]:
        total, under_count, total_d = level_stats[cls]
        underestimate_rate[cls] = under_count / total if total > 0 else 0.0
        weighted_underestimate_rate[cls] = total_d / total if total > 0 else 0.0
    
    return {
        'precision': dict(zip([0, 1, 2, 3, 4], precision)),
        'recall': dict(zip([0, 1, 2, 3, 4], recall)),
        'f1': dict(zip([0, 1, 2, 3, 4], f1)),
        'underestimate_rate': underestimate_rate,  # 每个级别的低估率（频率）
        'weighted_underestimate_rate': weighted_underestimate_rate  # 每个级别的加权低估率（考虑程度）
    }

# 3. 顺序相关性指标
def spearman_correlation(pred, label):
    """计算斯皮尔曼等级相关系数"""
    pred_labels = get_predicted_labels(pred)
    return spearmanr(pred_labels, label).correlation

# 4. 临床实用性指标
def clinical_metrics_at_threshold(pred, label, threshold=2):
    """
    在关键临床阈值(默认为≥2级)计算敏感性、特异性、AUC-ROC和AUC-PR
    
    参数:
        pred: 预测概率向量 (N, 5)
        label: 真实标签
        threshold: 阈值，≥此值为阳性(可转诊DR)
    
    返回:
        包含敏感性、特异性、AUC-ROC和AUC-PR的字典
    """
    # 计算阳性概率 (≥threshold级别的概率之和)
    prob_positive = np.sum(pred[:, threshold:], axis=1)
    
    # 创建二分类标签
    binary_label = (label >= threshold).astype(int)
    
    # 检查是否只有一种类别
    if len(np.unique(binary_label)) < 2:
        warnings.warn(f"只有一个类别出现在标签中(阈值={threshold})，无法计算AUC")
        return {
            'sensitivity': np.nan,
            'specificity': np.nan,
            'auc_roc': np.nan,
            'auc_pr': np.nan
        }
    
    # 计算ROC曲线和AUC
    fpr, tpr, _ = roc_curve(binary_label, prob_positive)
    roc_auc = auc(fpr, tpr)
    
    # 计算精确率-召回率曲线和AUC
    precision, recall, _ = precision_recall_curve(binary_label, prob_positive)
    pr_auc = auc(recall, precision)
    
    # 使用0.5作为阈值计算敏感性、特异性
    pred_binary = (prob_positive >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(binary_label, pred_binary).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'sensitivity': sensitivity,
        'specificity': specificity,
        'auc_roc': roc_auc,
        'auc_pr': pr_auc
    }

def clinical_metrics(pred, label):
    """计算所有关键临床阈值(≥2级和≥3级)的指标"""
    return {
        'referable_dr': clinical_metrics_at_threshold(pred, label, threshold=2),
        'vision_threatening_dr': clinical_metrics_at_threshold(pred, label, threshold=3)
    }

# 综合评估函数
def evaluate_dr_classification(pred, label):
    """全面评估DR分级性能"""
    pred_labels = get_predicted_labels(pred)
    
    results = {
        'overall': {
            'quadratic_weighted_kappa': quadratic_weighted_kappa(pred, label),
            'macro_f1_score': macro_f1_score(pred, label),
            'accuracy': accuracy(pred, label)
        },
        'per_class': per_class_metrics(pred, label),
        'confusion_matrix': confusion_matrix_metrics(pred, label).tolist(),
        'clinical': clinical_metrics(pred, label)
    }
    
    return results

def print_results(results):
    # 打印结果
    print("整体性能指标:")
    for metric, value in results['overall'].items():
        print(f"  {metric}: {value:.4f}")
    
    # print("\n临床指标 - 可转诊DR(≥2级):")
    # for metric, value in results['clinical']['referable_dr'].items():
    #     print(f"  {metric}: {value:.4f}")
    
    # print("\n临床指标 - 视力威胁型DR(≥3级):")
    # for metric, value in results['clinical']['vision_threatening_dr'].items():
    #     print(f"  {metric}: {value:.4f}")
    
    print("\n各类别性能:")
    for cls in [0, 1, 2, 3, 4]:
        print(f"  类别{cls}: 精确率={results['per_class']['precision'][cls]:.4f}, "
              f"召回率={results['per_class']['recall'][cls]:.4f}, "
              f"F1={results['per_class']['f1'][cls]:.4f}, "
              f"underestimate_rate={results['per_class']['underestimate_rate'][cls]:.4f}, "
              f"weighted_underestimate_rate={results['per_class']['weighted_underestimate_rate'][cls]:.4f}"
              )
    
    print("\n混淆矩阵:")
    print(np.array(results['confusion_matrix']))

# 示例用法
if __name__ == "__main__":
    # 生成示例数据
    np.random.seed(42)
    n_samples = 1000
    
    # 生成真实标签(偏向低级别，模拟真实数据分布)
    label = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.5, 0.3, 0.1, 0.05, 0.05])
    
    # 生成预测概率向量 (N, 5)
    pred = np.zeros((n_samples, 5))
    
    # 为每个样本生成预测概率
    for i in range(n_samples):
        # 以真实标签为中心生成概率分布
        true_class = label[i]
        # 生成以真实类别为中心的正态分布概率
        probs = np.random.normal(loc=true_class, scale=1.0, size=5)
        # 确保所有概率为非负
        probs = np.maximum(probs, 0)
        # 应用softmax归一化
        exp_probs = np.exp(probs - np.max(probs))  # 数值稳定性
        pred[i] = exp_probs / np.sum(exp_probs)
    
    # 评估性能
    results = evaluate_dr_classification(pred, label)
    
    # 打印结果
    print("整体性能指标:")
    for metric, value in results['overall'].items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n临床指标 - 可转诊DR(≥2级):")
    for metric, value in results['clinical']['referable_dr'].items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n临床指标 - 视力威胁型DR(≥3级):")
    for metric, value in results['clinical']['vision_threatening_dr'].items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n各类别性能:")
    for cls in [0, 1, 2, 3, 4]:
        print(f"  类别{cls}: 精确率={results['per_class']['precision'][cls]:.4f}, "
              f"召回率={results['per_class']['recall'][cls]:.4f}, "
              f"F1={results['per_class']['f1'][cls]:.4f}, "
              f"underestimate_rate={results['per_class']['underestimate_rate'][cls]:.4f}, "
              f"weighted_underestimate_rate={results['per_class']['weighted_underestimate_rate'][cls]:.4f}"
              )
    
    print("\n混淆矩阵:")
    print(np.array(results['confusion_matrix']))