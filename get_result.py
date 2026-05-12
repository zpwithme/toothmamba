import argparse
import os
import yaml
from experiment import VAExperiment, AExperiment, Predictor, ColLoss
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
parser.add_argument('--model', type=str, default='Predictor', choices=['VAE', 'AE', 'Predictor', 'ColLossPredictor'], help="Model to use, ['VAE', 'AE', 'Predictor', 'ColLossPredictor']")
parser.add_argument('--k', type=int, default=20, help="Num of nearest neighbors to use")
parser.add_argument('--batch_size', type=int, default=1, help="Size of batch")
parser.add_argument('--epochs', type=int, default=150, help="number of episode to train")
parser.add_argument('--lr_mamba', type=float, default=3e-4, help="learning rate, with sgd, mamba default 1e-2, AE default 1e-3")
parser.add_argument('--lr_encoder', type=float, default=3e-4, help="learning rate, with sgd, encoder default 1e-2, AE default 1e-3")
parser.add_argument('--cuda', type=bool, default=True, help="enables CUDA training")
parser.add_argument('--num_points', type=int, default=512, help='num of points to use')
parser.add_argument('--num_teeth', type=int, default=28, help='teeth num')
parser.add_argument('--num_workers', type=int, default=8, help="num of workers")
parser.add_argument('--dropout', type=float, default=0.2, help='dropout rate')
parser.add_argument('--emb_dims', type=int, default=1024, help='Dimension of embeddings')
parser.add_argument('--output_channels', type=int, default=512, help="the dimension of features")
parser.add_argument('--latent_dim', type=int, default=384, help="dimension of latent vector")
parser.add_argument('--use_sgd', type=bool, default=True, help="True if use sgd")
parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum")
parser.add_argument('--mamba_weight_decay', type=float, default=0.05, help="weight decay for mamba")
parser.add_argument('--T_max', type=int, default=300, help="epochs for cosLR")
parser.add_argument('--weight_decay', type=float, default=1e-4, help="weight decay of optimizer")
parser.add_argument('--gamma', type=float, default=0.95, help="gamma of scheduler")
parser.add_argument('--log_dir', type=str, default='log', help="dir to save log file")
parser.add_argument('--seed', type=int, default=42, help="random seed")
parser.add_argument('--config', type=str, default='cfgs/tooth_mamba.yaml', help="pose preditor config")
parser.add_argument('--train_from_ckpt', type=bool, default=False, help='whether to train from checkpoint')
parser.add_argument('--predictor_ckpt', type=str, default='/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/Predictor/version_1006/checkpoints/epoch=115-step=4872.ckpt', help='predictor model checkpoint path')
parser.add_argument('--encoder_ckpt', type=str, default='/mnt/mydisk/pzh/tooth_vae/log/ToothVAE/version_55', help="encoder save path")
parser.add_argument('--collision_loss_ckpt', type=str, default='/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/ColLossPredictor/version_6/checkpoints/last.ckpt')
parser.add_argument('--use_ColLoss', type=bool, default=False, help="Whether to use Collision Loss")
parser.add_argument('--ColLoss_config', type=str, default='cfgs/Collision_mamba.yaml', help="the mamba config of Collision Loss")
# dataset parameters
parser.add_argument('--data_path', type=str, default="dataset_csv", help="root dir of dataset")
parser.add_argument('--fps_dataset', type=bool, default=True, help="whether to use simplified fps data")
parser.add_argument('--val_split_ratio', type=float, default=0.2, help="ratio to split validation data from train set")
parser.add_argument('--test_split_ratio', type=float, default=0.2, help="ratio to split test data from whole dataset")
parser.add_argument('--train_single_tooth', type=bool, default=False, help="train each type of tooth independently")
parser.add_argument('--train_missing_tooth', type=bool, default=True, help="whether to use missing tooth dataset")
parser.add_argument('--single_tooth_idx', type=int, default=5, help="meaningful if train single tooth, represent the index of tooth to train")
parser.add_argument('--result_path', type=str, default="result", help="path to save pcd result")

args = parser.parse_args()

config = cfg_from_yaml_file(args.config)

seed_everything(args.seed, True)

if args.model == 'VAE':
    experiment = VAExperiment(args)
    model_name = "ToothVAE"
elif args.model == 'AE':
    experiment = AExperiment(args)
    model_name = "ToothAE"
elif args.model == 'Predictor':
    config = cfg_from_yaml_file(args.config)
    experiment = Predictor(args, config)
    model_name = "Predictor"   
elif args.model == 'ColLossPredictor':
    config = cfg_from_yaml_file(args.config)
    experiment = ColLoss(args, config)
    model_name = 'ColLossPredictor' 

data = VAETeethDataset(args)
data.setup()
# strategy = DeepSpeedStrategy()
strategy = DDPStrategy()
# ckpt_path = '/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/ColLossPredictor/version_6/checkpoints/last.ckpt'
# hparams_path = '/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/ColLossPredictor/version_6/hparams.yaml'

# hparam_config = cfg_from_yaml_file(hparams_path)
# config = cfg_from_yaml_file(args.config)
# experiment = ColLoss(hparam_config.args, config).load_from_checkpoint(ckpt_path)
ckpt_path = os.path.join('/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/Predictor/version_1006', "checkpoints", "last.ckpt")
# ckpt_path = os.path.join('/mnt/mydisk1/zp/tooth_vae/log/Predictor/version_270', "checkpoints", "epoch=12-step=962.ckpt")

# checkpoint_callback = ModelCheckpoint(dirpath=ckpt_path)
runner = Trainer(check_val_every_n_epoch=1,
                 callbacks=[
                     LearningRateMonitor(),
                     ModelCheckpoint(save_top_k=2,
                                     monitor= "val_loss",
                                     save_last= True),
                 ],
                 strategy = strategy,
                 gpus=[0],
                 max_epochs=args.epochs)

#runner.fit(model=experiment, ckpt_path=ckpt_path, datamodule=data)

print(f"======= Testing ToothVAE")
runner.test(model=experiment, ckpt_path=ckpt_path, datamodule=data)
