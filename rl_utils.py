import torch
import torch.nn.functional as F
import numpy as np


class RARManager:
    def __init__(self, num_levels=5, args=None):
        """
        RAO-RL Helper Class
        Implements Reward Calculation (Eq. 6) and GRPO Loss (Eq. 8, 9)
        """
        self.num_levels = num_levels
        self.K_minus_1 = num_levels - 1
        
        # Hyperparameters from args
        self.lambda_dist = args.lambda_dist
        self.lambda_risk = args.lambda_risk
        self.gamma1 = args.gamma1
        self.gamma2 = args.gamma2
        self.group_size = args.rl_group_size
        self.beta = args.beta

    def compute_reward(self, y_sampled, y_true):
        """
        [cite_start]计算 Clinic-Guided Risk-Aware Reward [cite: 346, 347]
        Formula (Eq 6): 
        r = I(y_hat == y) 
            - lambda_dist * |(y_hat - y)/(K-1)|^gamma1 
            - lambda_risk * I(y_hat < y) * |y_hat - y|^gamma2
        
        Args:
            y_sampled: (Batch, Group_Size) - policy 采样的动作
            y_true: (Batch,) - 真实标签
        Returns:
            rewards: (Batch, Group_Size)
        """
        B, G = y_sampled.shape
        # 扩展 y_true 以匹配采样维度
        y_true_exp = y_true.unsqueeze(1).expand(-1, G) # (B, G)
        
        # 基础组件
        y_pred = y_sampled.float()
        y_gt = y_true_exp.float()
        diff = y_pred - y_gt
        abs_diff = torch.abs(diff)
        
        # 1. Prediction Accuracy Term: I(y_hat == y)
        r_acc = (y_sampled == y_true_exp).float()
        
        # 2. Ordinal Distance Penalty Term: - lambda * |diff / (K-1)|^gamma1
        dist_norm = abs_diff / self.K_minus_1
        r_dist = self.lambda_dist * (dist_norm ** self.gamma1)
        
        # 3. Asymmetric Risk Penalty Term: - lambda * I(y_hat < y) * |diff|^gamma2
        under_mask = (y_sampled < y_true_exp).float()
        r_risk = self.lambda_risk * under_mask * (abs_diff ** self.gamma2)
        
        # 组合奖励
        rewards = r_acc - r_dist - r_risk
        
        return rewards

    def get_grpo_loss(self, logits, sampled_actions, rewards, ref_logits):
        """
        [cite_start]计算 Group Relative Policy Optimization (GRPO) Loss [cite: 369]
        
        Args:
            logits: (Batch, K) - 当前策略网络的输出
            sampled_actions: (Batch, G) - 采样的动作索引
            rewards: (Batch, G) - 对应的奖励值
            ref_logits: (Batch, K) - 参考模型(pretrained)的输出
        """
        # --- 1. 计算优势 Advantage (Eq. 8) ---
        mean_r = rewards.mean(dim=1, keepdim=True) # mu_i
        std_r = rewards.std(dim=1, keepdim=True) + 1e-8 # sigma_i
        
        # A_ig = (r_ig - mu_i) / (sigma_i + epsilon)
        advantages = (rewards - mean_r) / std_r # (B, G)
        
        # --- 2. 计算策略比率 Ratio ---
        # 获取当前策略下采样动作的 Log Probabilities
        log_probs = F.log_softmax(logits, dim=-1) # (B, K)
        # 扩展维度: (B, 1, K) -> (B, G, K)
        log_probs_exp = log_probs.unsqueeze(1).expand(-1, self.group_size, -1)
        # 提取采样动作的 log prob: (B, G)
        curr_log_probs = log_probs_exp.gather(2, sampled_actions.unsqueeze(-1)).squeeze(-1)
        
        # GRPO 通常假设 old_policy 是上一轮迭代的，但在单步更新或简化版中，
        # 我们可以直接利用优势加权的 log_prob 进行优化 (相当于 PPO 的 clip 变体或者 A2C 变体)
        # 论文 Eq 9: sum [ (pi / pi_old) * A - beta * KL ]
        # 这里为了数值稳定性，我们使用 log 空间计算，并采用 PPO 风格的 Clipping 增强稳定性
        
        # 由于我们是在当前 batch 采样并立即更新，pi_old 近似等于 pi_curr (ratio ~ 1)
        # 但为了严谨，GRPO 的标准实现中 pi_old 就是生成这些样本时的概率。
        # 在此代码流中，sampled_actions 正是来自于 logits (或者经过 temp scaling 的 logits)
        # 因此 ratio 初始为 1。这里简化为直接优化 log_prob * advantage
        
        # 为了防止策略剧烈变化，我们保留 PPO clip 机制 (可选，增强鲁棒性)
        # ratio = torch.exp(curr_log_probs - curr_log_probs.detach())
        # surr1 = ratio * advantages
        # surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages
        # policy_loss = -torch.min(surr1, surr2).mean()
        
        # 简化版 (直接 Policy Gradient):
        policy_loss = -(curr_log_probs * advantages.detach()).mean()

        # --- 3. KL Divergence Constraint (Eq. 9) ---
        ref_probs = F.softmax(ref_logits, dim=-1)
        curr_log_probs_all = F.log_softmax(logits, dim=-1)
        kl_div = F.kl_div(curr_log_probs_all, ref_probs, reduction='batchmean')
        
        # Total Objective: Maximize J -> Minimize Loss
        # Loss = - ( Policy_Objective - beta * KL ) = -Policy_Objective + beta * KL
        total_loss = policy_loss + self.beta * kl_div
        
        return total_loss