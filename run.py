import argparse
import os
from experiment import ProcessPredictor, TargetPredictor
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
parser.add_argument('--model', type=str, default='target_predictor', choices=['target_predictor', 'process_predictor'], help="Model to use, ['VAE', 'AE', 'Predictor']")
parser.add_argument('--k', type=int, default=32, help="Num of nearest neighbors to use")
parser.add_argument('--batch_size', type=int, default=4, help="Size of batch")
parser.add_argument('--epochs', type=int, default=200, help="number of episode to train")
parser.add_argument('--lr_mamba', type=float, default=5e-4, help="learning rate, with sgd, mamba default 1e-2, AE default 1e-3")
parser.add_argument('--lr_encoder', type=float, default=5e-4, help="learning rate, with sgd, encoder default 1e-2, AE default 1e-3")
parser.add_argument('--cuda', type=bool, default=True, help="enables CUDA training")
parser.add_argument('--num_points', type=int, default=512, help='num of points to use')
parser.add_argument('--num_teeth', type=int, default=28, help='teeth num')
parser.add_argument('--num_workers', type=int, default=8, help="num of workers")
parser.add_argument('--dropout', type=float, default=0.2, help='dropout rate')
parser.add_argument('--emb_dims', type=int, default=1024, help='Dimension of embeddings')
parser.add_argument('--output_channels', type=int, default=256, help="the dimension of features for pointclouds")
parser.add_argument('--state_input_dim', type=int, default=7, help="dimension of input state, 7 for target model, 12 for process model")
parser.add_argument('--state_output_dim', type=int, default=256, help="dimension of state embedding")
parser.add_argument('--latent_dim', type=int, default=1024, help="dimension of latent vector")
parser.add_argument('--use_sgd', type=bool, default=True, help="True if use sgd")
parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum")
parser.add_argument('--mamba_weight_decay', type=float, default=0.05, help="weight decay for mamba")
parser.add_argument('--T_max', type=int, default=300, help="epochs for cosLR")
parser.add_argument('--weight_decay', type=float, default=1e-4, help="weight decay of optimizer")
parser.add_argument('--gamma', type=float, default=0.95, help="gamma of scheduler")
parser.add_argument('--log_dir', type=str, default='log/far_near_loss', help="dir to save log file")
parser.add_argument('--seed', type=int, default=42, help="random seed")
parser.add_argument('--config', type=str, default='/home/pzh/ToothMamba/toothmamba/cfgs/tooth_mamba_target.yaml', help="pose preditor config")      # 决定训练终末位模型还是路径模型
parser.add_argument('--train_from_ckpt', type=bool, default=False, help='whether to train from checkpoint')         # 是否加载预训练模型
parser.add_argument('--predictor_ckpt', type=str, default='/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/Predictor/version_1006/checkpoints/epoch=115-step=4872.ckpt', help='predictor model checkpoint path')
parser.add_argument('--encoder_ckpt', type=str, default='/mnt/sda/pro/personal/tooth_vae/log/ToothVAE/version_55', help="encoder save path")
# dataset parameters
parser.add_argument('--provide_final_state', type=bool, default=True, help="whether to provide final state")
parser.add_argument('--use_bone', type=bool, default=False, help="whether to use bone data")
parser.add_argument('--rotate_threshold', type=float, default=0.2, help="max rotate angle for single axis")
parser.add_argument('--trans_threshold', type=float, default=1.0, help="max translate distance for single axis")
parser.add_argument('--bidirection_prediction', type=bool, default=False, help="predict form both start and target")
parser.add_argument('--data_path', type=str, default="/home/pzh/ToothMamba/toothmamba/dataset_csv", help="root dir of dataset")
parser.add_argument('--val_split_ratio', type=float, default=0.1, help="ratio to split validation data from train set")
parser.add_argument('--test_split_ratio', type=float, default=0.1, help="ratio to split test data from whole dataset")
parser.add_argument('--result_path', type=str, default="/mnt/mydisk1/pzh/toothmamba/result/", help="path to save pcd result")
parser.add_argument('--plan_path', type=str, default="/mnt/mydisk1/pzh/auto_tooth_arrangement-master/dataset", help="path to load plan")
parser.add_argument('--sdf_loss_weight', type=float, default=0.1, help="weight for online SDF collision loss")
parser.add_argument('--sdf_margin', type=float, default=0.2, help="clearance margin in mm for online SDF collision loss")
parser.add_argument('--sdf_query_points', type=int, default=64, help="query points per tooth for online SDF collision loss")
parser.add_argument('--sdf_obstacle_points', type=int, default=128, help="obstacle surface points per tooth for online SDF collision loss")
# DVAE parameters
parser.add_argument('--group_size', type=int, default=32, help="size of a point group")
parser.add_argument('--num_group', type=int, default=64, help="num_points after fps")
parser.add_argument('--encoder_dim', type=int, default=256, help="dvae encoder dim")
parser.add_argument('--token_dim', type=int, default=256, help="dimension of token")
parser.add_argument('--num_token', type=int, default=1024, help="token nums")
parser.add_argument('--decoder_dim', type=int, default=256, help="dimension of decoder")

args = parser.parse_args()

seed_everything(args.seed, True)

if args.model == 'target_predictor':
    config = cfg_from_yaml_file(args.config)
    experiment = TargetPredictor(args, config)
    model_name = "TargetPredictor"
elif args.model == 'process_predictor':
    config = cfg_from_yaml_file(args.config)
    experiment = ProcessPredictor(args, config)
    model_name = "ProcessPredictor"

tb_logger = TensorBoardLogger(save_dir=args.log_dir, name=model_name)
data = VAETeethDataset(args)
data.setup()
# strategy = DeepSpeedStrategy()
strategy = DDPStrategy()
runner = Trainer(logger=tb_logger,
                 gradient_clip_val=0.5,
                 check_val_every_n_epoch=2,
                 callbacks=[
                     LearningRateMonitor(),
                     ModelCheckpoint(save_top_k=2,
                                     dirpath =os.path.join(tb_logger.log_dir, "checkpoints"),
                                     monitor= "val_loss",
                                     save_last= True),
                 ],
                 strategy = strategy,
                 gpus=[2, 3],
                 max_epochs=args.epochs)

Path(f"{tb_logger.log_dir}/Samples").mkdir(exist_ok=True, parents=True)
Path(f"{tb_logger.log_dir}/Reconstructions").mkdir(exist_ok=True, parents=True)


print(f"======= Training ToothVAE =======")
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1355', "checkpoints", "epoch=165-step=5810.ckpt") # N=16 without loss mask
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1393', "checkpoints", "epoch=59-step=9000.ckpt")
# ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1720', "checkpoints", "last.ckpt")
# runner.fit(experiment, ckpt_path=ckpt_path, datamodule=data)
runner.fit(experiment, datamodule=data)

# ckpt_path = os.path.join(tb_logger.log_dir, "checkpoints", "last.ckpt")
print(f"======= Testing ToothVAE")
# ckpt_path = os.path.join('/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_47', "checkpoints", "epoch=17-step=7398.ckpt")
# ckpt_path = os.path.join('/home/pzh/ToothMamba/toothmamba/log/TargetPredictor/version_53', "checkpoints", "epoch=23-step=9864.ckpt")
# runner.test(model=experiment, ckpt_path=ckpt_path, datamodule=data)
