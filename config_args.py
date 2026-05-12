import os


class TrainingArgs:
    """
    Training configuration for DR classification with RL refinement

    Dataset info (APTOS):
    - Train: 3263 images (Class 0: 1592, 1: 337, 2: 899, 3: 175, 4: 260)
    - Test:  363 images  (Class 0: 197,  1: 29,  2: 87,  3: 17,  4: 33)
    """

    # Data paths
    dataroot='/data/zyh/data'
    dataset='aptos'  # Options: 'aptos', 'ddr', 'eyepacs', 'messidor2'
    results_dir='results'

    # Model architecture
    choose_model='ours'
    num_labels=5

    # Training hyperparameters
    lr=0.0001              # Learning rate
    image_size=224         # Input image size (224 for ResNet50)
    n_per_class=4          # Samples per class in each training batch (total batch = 5*4=20)
    test_batch_size=16     # Test batch size
    epochs=100              # Total training epochs
    workers=0              # DataLoader workers (0 for thread-safe counter)

    # RL refinement hyperparameters
    rl_warmup_epochs = 40     # Warmup epochs before RL starts (pre-training phase)
    rl_group_size = 8         # GRPO group sampling size G
    rl_weight_max = 0.5       # Maximum RL loss weight w_RL_max

    # Reward Function parameters (Eq. 6)
    # lambda_dist: 控制序数距离惩罚的权重
    lambda_dist = 0.5         
    # lambda_risk: 控制非对称风险(低估)惩罚的权重
    lambda_risk = 2.0         
    # gamma1: 距离惩罚的指数
    gamma1 = 1.0              
    # gamma2: 风险惩罚的指数 (通常 >1 以加重对严重错误的惩罚)
    gamma2 = 2.0              
    
    # Sampling parameters (Eq. 7)
    # temperature: 控制采样时的探索程度，论文建议 t > 1
    temperature = 2.0         
    
    # GRPO KL constraint parameters (Eq. 9)
    beta = 0.01               

    # Experiment name
    name = 'rao_rl'


def get_args():

    args = TrainingArgs

    model_name = args.dataset
    model_name += '.'+args.choose_model
    model_name += '.lr'+str(args.lr)
    model_name += '.size'+str(args.image_size)

    if args.name != '':
        model_name += '.'+args.name

    model_name = os.path.join(args.results_dir, model_name)
    args.model_name = model_name
    os.makedirs(args.model_name, exist_ok=True)

    # Validate configuration
    _validate_config(args)

    return args


def _validate_config(args):
    """Validate training configuration"""

    # Check data paths
    data_path = os.path.join(args.dataroot, args.dataset)
    if not os.path.exists(data_path):
        raise ValueError(f"Dataset path does not exist: {data_path}")

    train_path = os.path.join(data_path, 'train')
    test_path = os.path.join(data_path, 'test')

    if not os.path.exists(train_path):
        raise ValueError(f"Train path does not exist: {train_path}")
    if not os.path.exists(test_path):
        raise ValueError(f"Test path does not exist: {test_path}")

    # Check class directories
    for cls in range(args.num_labels):
        train_cls_path = os.path.join(train_path, str(cls))
        test_cls_path = os.path.join(test_path, str(cls))

        if not os.path.exists(train_cls_path):
            raise ValueError(f"Train class {cls} path does not exist: {train_cls_path}")
        if not os.path.exists(test_cls_path):
            raise ValueError(f"Test class {cls} path does not exist: {test_cls_path}")

    # Validate hyperparameters
    assert args.lr > 0, "Learning rate must be positive"
    assert args.epochs > 0, "Epochs must be positive"
    assert args.rl_warmup_epochs < args.epochs, "RL warmup epochs must be less than total epochs"
    assert args.rl_group_size > 0, "RL group size must be positive"
    assert args.n_per_class > 0, "n_per_class must be positive"

    print("✓ Configuration validation passed")


def print_config(args):
    """Print training configuration"""
    print("\n" + "="*60)
    print("Training Configuration".center(60))
    print("="*60)
    print(f"Dataset:              {args.dataset}")
    print(f"RL Refinement (RAO-RL):")
    print(f"  Warmup epochs:      {args.rl_warmup_epochs}")
    print(f"  Group size (G):     {args.rl_group_size}")
    print(f"  Temperature (t):    {args.temperature}")
    print(f"  Reward Params:      λ_dist={args.lambda_dist}, λ_risk={args.lambda_risk}")
    print(f"                      γ1={args.gamma1}, γ2={args.gamma2}")
    print("="*60 + "\n")