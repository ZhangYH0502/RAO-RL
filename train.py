import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import warnings
warnings.filterwarnings("ignore")

from config_args import get_args, print_config
from metric import evaluate_dr_classification, print_results
from model import Our_DR
from rl_utils import RARManager

from data_Kaggle import get_dataloader
                

def model_test(net, test_loader, device):

    net.eval()

    all_logits = []
    all_targs = []
    all_ids = []
    loss_total = []

    for batch in test_loader:

        images = batch['images'].to(device)
        labels = batch['labels'].long().to(device)
        
        labels = labels.squeeze(1)
       
        with torch.no_grad():
            loss, loss_dict, logits = net(images, labels)

        # When using DataParallel, loss may be a vector (one element per GPU)
        # Average across GPUs if needed
        if loss.dim() > 0:
            loss = loss.mean()
        loss_total.append(loss.item())
        
        batch_num = images.shape[0]
        logits = F.softmax(logits, dim=1)
        for i in range(batch_num):
            all_logits.append(logits[i].data.cpu())
            all_targs.append(labels[i].data.cpu())

        all_ids += batch['ids']

    test_outputs = {
        'all_logits': torch.stack(all_logits, dim=0).numpy(),
        'all_targs': torch.stack(all_targs, dim=0).numpy(),
        'all_ids': all_ids,
        'mean_loss': np.mean(loss_total),
        }
    
    test_metrics = evaluate_dr_classification(test_outputs['all_logits'], test_outputs['all_targs'])

    return test_metrics, test_outputs['mean_loss'], test_outputs['all_ids']


def model_train(net, net_ref, train_loader, device, optimizer, epoch, args, rar_manager):
    net.train()
    
    all_logits = []
    all_targs = []
    all_ids = []
    loss_total = []

    for batch in train_loader:

        images = batch['images'].to(device)
        
        B1, B2, D, H, W = images.size()
        images = images.reshape(B1 * B2, D, H, W)

        labels = batch['labels'].long().to(device)
        
        B3, B4 = labels.size()
        labels = labels.reshape(B3 * B4)

        loss_pre, loss_dict, logits_ce = net(images, labels)

        if loss_pre.dim() > 0:
            loss_pre = loss_pre.mean()

        # 2. 强化学习细化 (RAO-RL) 阶段
        loss_rl = torch.tensor(0.0).to(device)
        
        if epoch > args.rl_warmup_epochs:
            # --- A. Temperature Scaling & Sampling (Eq. 7) ---
            temperature = args.temperature
            scaled_logits = logits_ce / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            
            # sampled_y: (Batch_total, Group_size)
            sampled_y = torch.multinomial(probs, args.rl_group_size, replacement=True)
            
            # --- B. Compute Clinic-Guided Risk-Aware Reward (Eq. 6) ---
            rewards = rar_manager.compute_reward(sampled_y, labels)
            
            # --- C. Reference Model Forward (for KL constraint) ---
            with torch.no_grad():
                _, _, ref_logits = net_ref(images, labels)
                
            # --- D. Compute GRPO Loss (Eq. 9) ---
            loss_rl = rar_manager.get_grpo_loss(logits_ce, sampled_y, rewards, ref_logits)
            
            # Gradually increase RL weight
            w_rl = min(args.rl_weight_max, args.rl_weight_max * (epoch - args.rl_warmup_epochs) / 10)
            loss = loss_pre + w_rl * loss_rl
        else:
            loss = loss_pre
        
        loss_total.append(loss.item())

        optimizer.zero_grad()
        loss.backward()

        if epoch > args.rl_warmup_epochs:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)

        optimizer.step()

        with torch.no_grad():
            batch_num = images.shape[0]
            logits = F.softmax(logits_ce, dim=1)
            for i in range(batch_num):
                all_logits.append(logits[i].data.cpu())
                all_targs.append(labels[i].data.cpu())

        all_ids += batch['ids']

    train_outputs = {
        'all_logits': torch.stack(all_logits, dim=0).numpy(),
        'all_targs': torch.stack(all_targs, dim=0).numpy(),
        'all_ids': all_ids,
        'mean_loss': np.mean(loss_total),
    }

    train_metrics = evaluate_dr_classification(train_outputs['all_logits'], train_outputs['all_targs'])

    return train_metrics, train_outputs['mean_loss'], train_outputs['all_ids']


if __name__ == '__main__':

    os.environ['CUDA_VISIBLE_DEVICES'] = '1,2'

    args = get_args()
    print_config(args)
    print('Labels: {}'.format(args.num_labels))

    # ----------------------- 数据读取与预处理 -----------------------

    train_loader = get_dataloader(
        data_root=os.path.join(args.dataroot, args.dataset),
        split='train',
        n_per_class=args.n_per_class,
        image_size=args.image_size,
        num_workers=args.workers,
        )
    test_loader = get_dataloader(
        data_root=os.path.join(args.dataroot, args.dataset),
        split='test',
        n_per_class=args.test_batch_size,
        image_size=args.image_size,
        num_workers=args.workers,
        )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # net = ResNet50()
    net = Our_DR(num_labels=args.num_labels).to(device)
    if torch.cuda.device_count() > 1:
        print("Using", torch.cuda.device_count(), "GPUs!")
        net = nn.DataParallel(net)

    net_ref = Our_DR(num_labels=args.num_labels).to(device)
    if torch.cuda.device_count() > 1:
        net_ref = nn.DataParallel(net_ref)
    net_ref.eval() # 永远处于 eval 模式

    # 2. 初始化 RAR 管理器
    rar_manager = RARManager(num_levels=args.num_labels, args=args)

    # ----------------------- 模型训练与评估 -----------------------
    
    #net.load_state_dict(torch.load('results/placenta.MIL.lr0.0001.size448.5/best_model.pth'))
    # print('model loaded')

    epoch_result_file = args.model_name + '/epoch_results.txt'
    with open(epoch_result_file, 'w') as f:
        f.write("Epoch,Train_Loss,Test_Loss,quadratic_weighted_kappa,macro_f1_score\n")
    
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)  # weight_decay=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_metric = []
    best_epoch = -1
    best_qwk = 0.0

    for epoch in range(1, args.epochs+1):
        print('\n' + '='*80)
        print(f'Epoch {epoch}/{args.epochs}'.center(80))
        print('='*80)
        for param_group in optimizer.param_groups:
            print(f'Learning Rate: {param_group["lr"]:.2e}')

        # Indicate training phase
        if epoch <= args.rl_warmup_epochs:
            print(f'Phase: Warmup (Pre-training) - {epoch}/{args.rl_warmup_epochs}')
        else:
            print(f'Phase: RL Refinement - {epoch - args.rl_warmup_epochs}/{args.epochs - args.rl_warmup_epochs}')
        print('-'*80)

        # train_loader.dataset.epoch = epoch

        if epoch == args.rl_warmup_epochs + 1:
            print("\n" + "🔥 Warmup finished! Syncing reference model for RL refinement...")
            if isinstance(net, nn.DataParallel):
                # Both are DataParallel, load module state dict
                net_ref.module.load_state_dict(net.module.state_dict())
            else:
                net_ref.load_state_dict(net.state_dict())
            print("✓ Reference model synced\n")

        train_metrics, train_loss, train_ids = model_train(net, 
                                                           net_ref, 
                                                           train_loader, 
                                                           device, 
                                                           optimizer, 
                                                           epoch, 
                                                           args, 
                                                           rar_manager)
        
    
        test_metrics, test_loss, test_ids = model_test(net, test_loader, device)

        scheduler.step()

        # Print epoch results
        print(f"\n{'Epoch Summary':^80}")
        print('-'*80)
        print(f"Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f}")
        print(f"QWK: {test_metrics['overall']['quadratic_weighted_kappa']:.4f} | "
              f"F1: {test_metrics['overall']['macro_f1_score']:.4f} | "
              f"Acc: {test_metrics['overall']['accuracy']:.4f}")

        epoch_info = f"{epoch+1},{train_loss:.4f},{test_loss:.4f}," \
            f"{test_metrics['overall']['quadratic_weighted_kappa']:.4f}," \
            f"{test_metrics['overall']['macro_f1_score']:.4f}"
        
        with open(epoch_result_file, 'a') as f:
            f.write(epoch_info + "\n")

        # Check for best model
        current_qwk = test_metrics['overall']['quadratic_weighted_kappa']
        if current_qwk > best_qwk:
            best_qwk = current_qwk
            best_epoch = epoch + 1
            best_metric = test_metrics
            # Save model correctly for DataParallel
            model_to_save = net.module if isinstance(net, nn.DataParallel) else net
            torch.save(model_to_save.state_dict(), args.model_name + '/best_model.pth')
            print(f"\n🏆 New best model! QWK: {best_qwk:.4f} (saved to {args.model_name}/best_model.pth)")
        else:
            print(f"\nBest QWK so far: {best_qwk:.4f} (epoch {best_epoch})")
    
    print('\n' + '='*80)
    print(f'Training Complete!'.center(80))
    print('='*80)
    print(f"Best Epoch: {best_epoch}/{args.epochs}")
    print(f"Best QWK: {best_qwk:.4f}")
    print(f"Model saved: {args.model_name}/best_model.pth")
    print('='*80 + '\n')

    print("Best Model Performance:")
    print_results(best_metric)
    
    # cam(args, net, test_loader)
