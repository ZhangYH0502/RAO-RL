import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from backbone import ResNet50


class Our_DR(nn.Module):
    def __init__(self, num_labels=5):
        super().__init__()
        
        self.backbone = ResNet50()

        # self.level_specific_feat_enc = LevelSpecificFeatureEncoding(num_levels=num_labels)
        self.level_specific_feat_enc = OrdinalInductiveRL(num_levels=num_labels)

        self.proj = OrdinalProjectionHead(num_levels=num_labels)

        self.ord_g_loss = OrdinalGuidedCELoss(num_levels=num_labels)

    def forward(self, x, y):

        class_token, patch_embeddings = self.backbone(x)

        final_e = self.level_specific_feat_enc(patch_embeddings, class_token)

        logits_ce, logits_ord = self.proj(final_e)

        total_loss, loss_dict = self.ord_g_loss(logits_ce, logits_ord, y)

        return total_loss, loss_dict, logits_ce


class OrdinalInductiveRL(nn.Module):
    def __init__(self, dim=256, num_levels=5, tau=1.0):
        """
        Ordinal-Inductive Representation Learning Module
        :param dim: 输入特征的维度 (embedding dimension)
        :param num_levels: 序级数量 K (例如 DR 的严重程度等级数)
        :param tau: 温度超参数 τ
        """
        super(OrdinalInductiveRL, self).__init__()
        self.dim = dim
        self.K = num_levels
        
        self.log_tau = nn.Parameter(torch.tensor(np.log(tau)))

        # 1. 学习间隔 Δ (用于构建单调偏置 b_k)
        # 我们需要 K-1 个间隔来构建 b_1 到 b_{K-1}, b_0 默认为 0
        self.delta = nn.Parameter(torch.randn(num_levels - 1))

        # 2. 用于计算注意力得分的线性投影 (Eq. 2 中的 Linear)
        # 将特征映射为标量以与偏置相加
        self.phi = nn.Linear(dim, 1)

        # 3. 最终预测前的融合线性层 (Eq. 3)
        # 输入维度: mean(e_k) [dim] + max(e_k) [dim] + C [dim] = 3 * dim
        self.fusion_linear = nn.Linear(dim * 3, dim)

    def forward(self, f, C):
        """
        :param f: 图像特征集合 F = {f_i}, 形状为 (B, I, dim)
        :param C: Class Token, 形状为 (B, dim)
        :return: 融合后的特征 E, 形状为 (B, dim)
        """
        B, I, D = f.shape

        tau = torch.exp(self.log_tau)

        # --- Step 1: 计算严格单调偏置 b_k (Eq. 1) ---
        # b_0 = 0, b_k = b_0 + sum(delta_j^2)
        zero_bias = self.delta.new_zeros(1)
        # 计算间隔的平方保证非负，cumsum 保证单调
        intervals = torch.cumsum(self.delta**2, dim=0) 
        b = torch.cat([zero_bias, intervals], dim=0)  # 形状: (K,)

        # --- Step 2: 计算层级特定注意力权重 alpha_{i,k} (Eq. 2) ---
        # 计算 s_i = tanh(Linear(f_i))
        s_i = torch.tanh(self.phi(f))  # (B, I, 1)
        
        # 扩展维度以便进行广播计算: (B, I, 1) + (K,) -> (B, I, K)
        # 计算 (s_i + b_k)^2
        dist_sq = (s_i + b.view(1, 1, self.K))**2
        
        # 计算 alpha_{i,k} = exp(-dist_sq / (2 * tau^2))
        alpha = torch.exp(-dist_sq / (2 * (tau**2))) # (B, I, K)

        # --- Step 3: 计算层级嵌入 e_k (Eq. 3) ---
        # 对 token 维度 (i) 进行归一化 (Softmax 思想)
        attn_weights = alpha / (torch.sum(alpha, dim=1, keepdim=True) + 1e-8) # (B, I, K)
        
        # e_k = sum_i (attn_weights_{i,k} * f_i)
        # 使用矩阵乘法高效计算: (B, K, I) @ (B, I, D) -> (B, K, D)
        e_k = torch.bmm(attn_weights.transpose(1, 2), f)

        # --- Step 4: 聚合与最终输出 (Eq. 3) ---
        # 计算平均值和最大值
        e_mean = torch.mean(e_k, dim=1)  # (B, D)
        e_max = torch.max(e_k, dim=1)[0]  # (B, D)
        
        # 拼接 [mean, max, C]
        concat_feat = torch.cat([e_mean, e_max, C], dim=-1) # (B, 3*D)
        
        # 最终投影
        E = self.fusion_linear(concat_feat) # (B, D)

        return E
    
    
class LevelSpecificFeatureEncoding(nn.Module):
    def __init__(self, embed_dim=256, num_levels=5, hidden_dim=256, tau=1.0):
        """
        Level-specific Feature Encoding (LSFE) 模块实现。
        
        参数:
            embed_dim (int): ViT 输出的特征维度 (D)。
            num_levels (int): DR 等级数量 (K)，默认为 5。
            hidden_dim (int):用于计算注意力分数的中间层维度。
            tau (float): 温度系数 tau，用于公式 (1)。
        """
        super().__init__()
        
        self.num_levels = num_levels
        self.tau = tau
        
        # 1. 用于计算 token importance s_i 的层 [cite: 50]
        # output range [0, 1] via Sigmoid
        self.importance_layer = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )
        
        # 2. 用于计算注意力权重 r_{i,k} 的投影层 [cite: 51, 52]
        # "Linear(f_i)" in Eq (1)
        self.feature_proj = nn.Linear(embed_dim, hidden_dim)
        
        # 可学习的等级偏置 biases b_k (K levels) [cite: 51]
        self.level_biases = nn.Parameter(torch.zeros(num_levels))
        
        # 3. 最终的聚合投影层 
        # Input: Concat(Avg(e_k), Max(e_k), C) -> 3 * embed_dim
        self.final_proj = nn.Linear(embed_dim * 3, embed_dim)

    def forward(self, patch_embeddings, class_token):
        """
        Args:
            patch_embeddings: ViT 的 patch tokens F = {f_i}, 形状 (Batch, N, D)
            class_token: ViT 的 class token C, 形状 (Batch, D)
            
        Returns:
            E: 最终聚合后的特征, 形状 (Batch, D)
        """
        B, N, D = patch_embeddings.shape
        K = self.num_levels
        
        # -----------------------------------------------------------
        # Step 1: 计算 Token Importance (s_i) [cite: 50]
        # -----------------------------------------------------------
        # s_i: (B, N, 1)
        s_i = self.importance_layer(patch_embeddings)
        
        # -----------------------------------------------------------
        # Step 2: 计算 Level-specific Attention Weights (r_{i,k}) [cite: 51, 52]
        # 公式 (1): r_{i,k} = exp( - (sum(tanh(Linear(f_i))) + b_k)^2 / 2tau^2 )
        # -----------------------------------------------------------
        
        # Projection & Tanh
        # proj_feat: (B, N, hidden_dim)
        proj_feat = torch.tanh(self.feature_proj(patch_embeddings))
        
        # Sum reduction over hidden dimension (feature dimension)
        # summed_feat: (B, N)
        summed_feat = torch.sum(proj_feat, dim=-1)
        
        # 扩展维度以便与 b_k 广播
        # summed_feat: (B, N, 1)
        summed_feat = summed_feat.unsqueeze(-1)
        
        # level_biases: (1, 1, K)
        b_k = self.level_biases.view(1, 1, K)
        
        # 计算高斯核部分
        # dist_term: (B, N, K)
        dist_term = (summed_feat + b_k).pow(2)
        
        # 计算 r_{i,k}
        # r_ik: (B, N, K)
        r_ik = torch.exp(-dist_term / (2 * (self.tau ** 2)))
        
        # -----------------------------------------------------------
        # Step 3: 归一化与特征融合 (e_k) 
        # 公式 (2): gamma_{i,k} = (alpha_{i,k} * s_i) / sum(...)
        # 此处假设论文中的 alpha_{i,k} 即为上述计算出的 r_{i,k}
        # -----------------------------------------------------------
        
        # 加权项 numerator: (B, N, K) = (B, N, K) * (B, N, 1)
        numerator = r_ik * s_i
        
        # 分母 denominator: Sum over N patches (dim 1)
        # denominator: (B, 1, K)
        denominator = numerator.sum(dim=1, keepdim=True) + 1e-8 # 加上 epsilon 防止除零
        
        # Gamma weights: (B, N, K)
        gamma_ik = numerator / denominator
        
        # 计算等级嵌入 e_k
        # Formula: e_k = sum_i (gamma_{i,k} * f_i)
        # Einsum: (B, N, K) * (B, N, D) -> (B, K, D)
        # e_k: (B, K, D)
        e_k = torch.einsum('bnk,bnd->bkd', gamma_ik, patch_embeddings)
        
        # -----------------------------------------------------------
        # Step 4: 最终聚合 (E) 
        # 公式 (3): E = Linear(Concat(Avg(e_k), Max(e_k), C))
        # -----------------------------------------------------------
        
        # Average over K levels: (B, D)
        avg_ek = torch.mean(e_k, dim=1)
        
        # Max over K levels: (B, D)
        # torch.max 返回 (values, indices)，我们需要 values
        max_ek, _ = torch.max(e_k, dim=1)
        
        # Concatenate: (B, 3*D)
        # 顺序: Average, Max, Class Token
        concat_features = torch.cat([avg_ek, max_ek, class_token], dim=-1)
        
        # Final Linear Projection
        # E: (B, D)
        E = self.final_proj(concat_features)
        
        return E


class OrdinalProjectionHead(nn.Module):
    """
    对应论文 2.2 节中的双分类器投影结构。
    将特征 E 投影到:
    1. DR Level Space (K classes) -> Z_hat
    2. Ordinal Space (K-1 binary classifiers) -> Z_ord
    """
    def __init__(self, input_dim=256, num_levels=5):
        super().__init__()
        self.num_levels = num_levels
        
        # 1. 标准分类器 (Standard Classifier)
        # 输出: Z_hat in R^K 
        self.classifier_ce = nn.Linear(input_dim, num_levels)
        
        # 2. 序数分类器 (Ordinal Classifier)
        # 输出: Z_ord in R^{K-1} 
        # 用于预测 y >= j (j=1...K-1)
        self.classifier_ord = nn.Linear(input_dim, num_levels - 1)

    def forward(self, x):
        """
        Args:
            x: 聚合后的特征 E (Batch, Input_Dim)
        Returns:
            logits_ce: 标准分类 Logits (Batch, K)
            logits_ord: 序数二分类 Logits (Batch, K-1)
        """
        logits_ce = self.classifier_ce(x)
        logits_ord = self.classifier_ord(x)
        return logits_ce, logits_ord


class OrdinalGuidedCELoss(nn.Module):
    """
    对应论文公式 (5) 的 Ordinal-guided Cross-Entropy Loss (OCE)。
    L_oce = L_ce + L_ord + KL_consistency
    """
    def __init__(self, num_levels=5, lambda_kl=1.0):
        super().__init__()
        self.num_levels = num_levels
        self.lambda_kl = lambda_kl # KL 项的权重，论文公式 (5) 中未显式写出系数，默认可视作 1 或超参
        
        # L_ce: 标准交叉熵 [cite: 65]
        self.ce_loss = nn.CrossEntropyLoss(reduction='mean')
        
        # L_ord: 二元交叉熵的平均值 [cite: 75]
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')
        
        # KL Divergence
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

    def forward(self, logits_ce, logits_ord, targets):
        """
        Args:
            logits_ce: (Batch, K) 来自 classifier_ce
            logits_ord: (Batch, K-1) 来自 classifier_ord
            targets: (Batch,) 真实标签 y \in {0, ..., K-1}
            
        Returns:
            total_loss: L_oce
            loss_dict: 包含各分项损失的字典
        """
        batch_size = logits_ce.size(0)
        device = logits_ce.device

        # -----------------------------------------------------------
        # 1. Standard Cross-Entropy Loss (L_ce)
        # -----------------------------------------------------------
        # [cite: 65] Z_hat is supervised with standard CE loss
        l_ce = self.ce_loss(logits_ce, targets)

        # -----------------------------------------------------------
        # 2. Ordinal-aware Loss (L_ord)
        # -----------------------------------------------------------
        # 构建序数标签 (Ordinal Labels)
        #  Eq (4): z_ord^j = 1 if y >= j, else 0 (for j in 1..K-1)
        # 我们创建一个形状为 (Batch, K-1) 的 mask
        
        # thresholds: [1, 2, ..., K-1]
        thresholds = torch.arange(1, self.num_levels, device=device).unsqueeze(0) # (1, K-1)
        targets_unsqueezed = targets.unsqueeze(1) # (B, 1)
        
        # 如果 target >= threshold, label 为 1.0, 否则 0.0
        ord_targets = (targets_unsqueezed >= thresholds).float()
        
        # [cite: 75] L_ord is the average of binary CE losses over all K-1 classifiers
        l_ord = self.bce_loss(logits_ord, ord_targets)

        # -----------------------------------------------------------
        # 3. KL Consistency Regularization
        # -----------------------------------------------------------
        #  KL(Z_hat || T(Z_ord))
        # 需要将 logits_ord 转换为概率分布 T(Z_ord)
        
        # Step A: 计算序数概率 P(y >= j)
        p_ge = torch.sigmoid(logits_ord) # (B, K-1)
        
        # Step B: 转换为离散概率分布 P(y = k) 
        # P(y=0) = 1 - P(y>=1)
        # P(y=k) = P(y>=k) - P(y>=k+1)
        # P(y=K-1) = P(y>=K-1) - 0
        
        # 构造辅助张量用于计算差分
        ones = torch.ones(batch_size, 1, device=device)
        zeros = torch.zeros(batch_size, 1, device=device)
        
        # pad_p_ge: [1, p_ge_1, p_ge_2, ..., p_ge_K-1, 0]
        pad_p_ge = torch.cat([ones, p_ge, zeros], dim=1) # (B, K+1)
        
        # T(Z_ord): P(y=k) = pad_p_ge[:, k] - pad_p_ge[:, k+1]
        probs_from_ord = pad_p_ge[:, :-1] - pad_p_ge[:, 1:]
        
        # 数值稳定性处理：由于 logits 独立预测，直接相减可能产生负数，需修正并归一化
        # 论文未详述修正细节，但作为概率分布必须非负且和为1
        probs_from_ord = torch.clamp(probs_from_ord, min=1e-8)
        probs_from_ord = probs_from_ord / probs_from_ord.sum(dim=1, keepdim=True)
        
        # Step C: 计算 KL 散度
        # input: log_softmax(Z_hat) (log-probabilities)
        # target: T(Z_ord) (probabilities)
        log_probs_ce = F.log_softmax(logits_ce, dim=1)
        l_kl = self.kl_loss(log_probs_ce, probs_from_ord)

        # -----------------------------------------------------------
        # Total Loss
        # -----------------------------------------------------------
        #  Eq (5): L_oce = L_ce + L_ord + KL(...)

        total_loss = l_ce + l_ord + self.lambda_kl * l_kl

        return total_loss, {
            "loss_ce": l_ce,
            "loss_ord": l_ord,
            "loss_kl": l_kl
        }
    

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    
    # # 模拟 ViT 的输出
    # dummy_patches = torch.randn(2, 49, 256)
    # dummy_class_token = torch.randn(2, 256)
    
    # # 初始化模块
    # lsfe_module = LevelSpecificFeatureEncoding(embed_dim=256)
    
    # # 前向传播
    # output = lsfe_module(dummy_patches, dummy_class_token)
    
    # print(f"Input Patches: {dummy_patches.shape}")
    # print(f"Input Class Token: {dummy_class_token.shape}")
    # print(f"Output E: {output.shape}") # 预期: (2, 768)

    logits_ce = torch.randn(2, 5)
    logits_ord = torch.randn(2, 4)
    targets = torch.LongTensor([2, 4])

    loss_compute = OrdinalGuidedCELoss()

    total_loss, loss_dict = loss_compute(logits_ce, logits_ord, targets)

    print(total_loss)

    print(loss_dict['loss_ce'])
    print(loss_dict['loss_ord'])
    print(loss_dict['loss_kl'])