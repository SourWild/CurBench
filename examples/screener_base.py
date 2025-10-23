import argparse
from curbench.algorithms.screener_net import ScreenerNetTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str, default='tinyimagenet')
parser.add_argument('--net', type=str, default='resnet18')
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--M', type=float, default=1.0)
parser.add_argument('--data_root', type=str, default='data/tiny-imagenet-200',
                    help='Path to dataset root directory')
args = parser.parse_args()

trainer = ScreenerNetTrainer(
    data_name=args.data,
    net_name=args.net,
    gpu_index=args.gpu,
    num_epochs=args.epochs,
    random_seed=args.seed,
    M=args.M,
    data_root=args.data_root
)

trainer.fit()
trainer.evaluate()




