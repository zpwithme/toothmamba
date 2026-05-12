import argparse
import os
from ppo import PPOFinetune
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.utilities.seed import seed_everything
from pytorch_lightning.strategies import DeepSpeedStrategy, DDPStrategy
from dataset import VAETeethDataset
from pathlib import Path
from util.config import cfg_from_yaml_file

parser = argparse.ArgumentParser(description="detailed parameters for vae models")
# model parameters
parser.add_argument('--model', type=str, default='PPOFinetune', help="Model to use")
parser.add_argument('--k', type=int, default=20, help="Num of nearest neighbors to use")
parser.add_argument('--batch_size', type=int, default=6, help="Size of batch")
parser.add_argument('--epochs', type=int, default=200, help="number of episode to train")
parser.add_argument('--actor_lr', type=float, default=5e-6, help="learning rate for actor")
parser.add_argument('--critic_lr', type=float, default=5e-4, help="learning rate for critic")
parser.add_argument('--cuda', type=bool, default=True, help="enables CUDA training")
parser.add_argument('--num_points', type=int, default=512, help='num of points to use')
parser.add_argument('--num_teeth', type=int, default=28, help='teeth num')
parser.add_argument('--num_workers', type=int, default=8, help="num of workers")
parser.add_argument('--dropout', type=float, default=0.2, help='dropout rate')
parser.add_argument('--emb_dims', type=int, default=1024, help='Dimension of embeddings')
parser.add_argument('--output_channels', type=int, default=128, help="the dimension of features for pointclouds")
parser.add_argument('--state_input_dim', type=int, default=6, help="dimension of input state, 12 default means 6 for start pos and pca, 6 for end pos and pca")
parser.add_argument('--state_output_dim', type=int, default=128, help="dimension of state embedding")
parser.add_argument('--latent_dim', type=int, default=1024, help="dimension of latent vector")
parser.add_argument('--use_sgd', type=bool, default=True, help="True if use sgd")
parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum")
parser.add_argument('--mamba_weight_decay', type=float, default=0.05, help="weight decay for mamba")
parser.add_argument('--T_max', type=int, default=300, help="epochs for cosLR")
parser.add_argument('--weight_decay', type=float, default=1e-4, help="weight decay of optimizer")
parser.add_argument('--gamma', type=float, default=0.95, help="gamma of scheduler")
parser.add_argument('--log_dir', type=str, default='log', help="dir to save log file")
parser.add_argument('--seed', type=int, default=42, help="random seed")
parser.add_argument('--config', type=str, default='cfgs/ppo_config.yaml', help="pose preditor config")
# dataset parameters
parser.add_argument('--provide_final_state', type=bool, default=False, help="whether to provide final state")
parser.add_argument('--rotate_threshold', type=float, default=0.2, help="max rotate angle for single axis")
parser.add_argument('--trans_threshold', type=float, default=1.0, help="max translate distance for single axis")
parser.add_argument('--data_path', type=str, default="dataset_csv", help="root dir of dataset")
parser.add_argument('--fps_dataset', type=bool, default=True, help="whether to use simplified fps data")
parser.add_argument('--val_split_ratio', type=float, default=0.1, help="ratio to split validation data from train set")
parser.add_argument('--test_split_ratio', type=float, default=0.1, help="ratio to split test data from whole dataset")
parser.add_argument('--train_single_tooth', type=bool, default=False, help="train each type of tooth independently")
parser.add_argument('--single_tooth_idx', type=int, default=5, help="meaningful if train single tooth, represent the index of tooth to train")
parser.add_argument('--result_path', type=str, default="/mnt/mydisk1/pzh/toothmamba/result/", help="path to save pcd result")
parser.add_argument('--plan_path', type=str, default="/mnt/mydisk1/pzh/auto_tooth_arrangement-master/dataset", help="path to load plan")
# DVAE parameters
parser.add_argument('--group_size', type=int, default=32, help="size of a point group")
parser.add_argument('--num_group', type=int, default=64, help="num_points after fps")
parser.add_argument('--encoder_dim', type=int, default=256, help="dvae encoder dim")
parser.add_argument('--token_dim', type=int, default=256, help="dimension of token")
parser.add_argument('--num_token', type=int, default=1024, help="token nums")
parser.add_argument('--decoder_dim', type=int, default=256, help="dimension of decoder")

args = parser.parse_args()

seed_everything(args.seed, True)

config = cfg_from_yaml_file(args.config)
experiment = PPOFinetune(args, config)
model_name = 'PPOFinetune'

tb_logger = TensorBoardLogger(save_dir=args.log_dir, name=model_name)
data = VAETeethDataset(args)
data.setup()
# strategy = DeepSpeedStrategy()
strategy = DDPStrategy()
runner = Trainer(logger=tb_logger,
                 check_val_every_n_epoch=2,
                 callbacks=[
                     LearningRateMonitor(),
                     ModelCheckpoint(save_top_k=2, 
                                     dirpath =os.path.join(tb_logger.log_dir, "checkpoints"), 
                                     monitor= "reward",
                                     save_last= True),
                 ],
                 strategy = strategy,
                 gpus=[0, 1],
                 max_epochs=args.epochs)

Path(f"{tb_logger.log_dir}/Samples").mkdir(exist_ok=True, parents=True)
Path(f"{tb_logger.log_dir}/Reconstructions").mkdir(exist_ok=True, parents=True)


print(f"======= Training ToothVAE =======")
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1355', "checkpoints", "epoch=165-step=5810.ckpt") # N=16 without loss mask
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1393', "checkpoints", "epoch=59-step=9000.ckpt")
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1381', "checkpoints", "epoch=87-step=3080.ckpt") # N=16 without final state
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1387', "checkpoints", "epoch=69-step=10500.ckpt") # N=16 without final state
# runner.fit(experiment, ckpt_path=ckpt_path, datamodule=data)
runner.fit(experiment, datamodule=data)

# ckpt_path = os.path.join(tb_logger.log_dir, "checkpoints", "last.ckpt")
print(f"======= Testing ToothVAE")
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1429', "checkpoints", "epoch=27-step=4200.ckpt")
# runner.test(model=experiment, ckpt_path=ckpt_path, datamodule=data)
