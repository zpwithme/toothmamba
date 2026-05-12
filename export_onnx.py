import argparse
import os
import torch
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
parser.add_argument('--k', type=int, default=32, help="Num of nearest neighbors to use")
parser.add_argument('--batch_size', type=int, default=1, help="Size of batch")
parser.add_argument('--epochs', type=int, default=200, help="number of episode to train")
parser.add_argument('--lr_mamba', type=float, default=5e-4, help="learning rate, with sgd, mamba default 1e-2, AE default 1e-3")
parser.add_argument('--lr_encoder', type=float, default=5e-4, help="learning rate, with sgd, encoder default 1e-2, AE default 1e-3")
parser.add_argument('--cuda', type=bool, default=True, help="enables CUDA training")
parser.add_argument('--num_points', type=int, default=512, help='num of points to use')
parser.add_argument('--num_teeth', type=int, default=28, help='teeth num')
parser.add_argument('--num_workers', type=int, default=8, help="num of workers")
parser.add_argument('--dropout', type=float, default=0.2, help='dropout rate')
parser.add_argument('--emb_dims', type=int, default=1024, help='Dimension of embeddings')
parser.add_argument('--output_channels', type=int, default=128, help="the dimension of features for pointclouds")
parser.add_argument('--state_input_dim', type=int, default=12, help="dimension of input state, 12 default means 6 for start pos and pca, 6 for end pos and pca")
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
parser.add_argument('--config', type=str, default='cfgs/tooth_mamba.yaml', help="pose preditor config")
parser.add_argument('--train_from_ckpt', type=bool, default=False, help='whether to train from checkpoint')
parser.add_argument('--predictor_ckpt', type=str, default='/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/Predictor/version_1006/checkpoints/epoch=115-step=4872.ckpt', help='predictor model checkpoint path')
parser.add_argument('--encoder_ckpt', type=str, default='/mnt/sda/pro/personal/tooth_vae/log/ToothVAE/version_55', help="encoder save path")
parser.add_argument('--collision_loss_ckpt', type=str, default='/mnt/mydisk1/zp/toothmamba190/tooth_vae/log/ColLossPredictor/version_6/checkpoints/last.ckpt', help="collision loss model save path")
parser.add_argument('--use_ColLoss', type=bool, default=False, help="Whether to use Collision Loss")
parser.add_argument('--ColLoss_config', type=str, default='cfgs/Collision_mamba.yaml', help="the mamba config of Collision Loss")
# dataset parameters
parser.add_argument('--provide_final_state', type=bool, default=True, help="whether to provide final state")
parser.add_argument('--rotate_threshold', type=float, default=0.2, help="max rotate angle for single axis")
parser.add_argument('--trans_threshold', type=float, default=1.0, help="max translate distance for single axis")
parser.add_argument('--bidirection_prediction', type=bool, default=True, help="predict form both start and target")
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
experiment = Predictor(args, config)
ckpt_path = os.path.join('/mnt/mydisk1/pzh/toothmamba/log/Predictor/version_1853', "checkpoints", "epoch=51-step=19084.ckpt")
experiment.load_Predictor(ckpt_path)
experiment.cuda()
point_sample = torch.randn((1, 28, 512, 3)).cuda()
center_sample = torch.randn((1, 33, 28, 3)).cuda()
pca_sample = torch.randn((1, 33, 28, 3)).cuda()
input_sample = (point_sample, center_sample, pca_sample)

state_sample = torch.randn((1, 33, 28, 12)).cuda()
model_point_sample = torch.randn(28, 3, 512).cuda()
model_sample = (state_sample, model_point_sample)
trace_model = torch.jit.trace(experiment.model, model_sample)

predictor_point_sample = torch.randn((1, 28, 3, 512)).cuda()
state_embedding_sample = torch.randn((1, 33, 28, 128)).cuda()
tooth_embedding_sample = torch.randn((1, 33, 28, 128)).cuda()
point_embedding_sample = torch.randn((1, 33, 28, 64, 128)).cuda()
center_sample = torch.randn((1, 28, 3)).cuda()
predictor_sample = (predictor_point_sample, state_embedding_sample, tooth_embedding_sample, point_embedding_sample, center_sample)
trace_predictor = torch.jit.script(experiment.predictor)

save_path = '/mnt/mydisk1/pzh/toothmamba/export_model/torch_script'
if not os.path.exists(save_path):
    os.mkdir(save_path)
model_path = os.path.join(save_path, 'encoder.pt')
predictor_path = os.path.join(save_path, 'predictor.pt')
torch.jit.save(trace_model, model_path)
torch.jit.save(trace_predictor, predictor_path)

# save_path = os.path.join(save_path, '32_step_predictor.onnx')
# torch.onnx.export(experiment, input_sample, save_path, export_params=True)
# # experiment.to_onnx(save_path, input_sample, export_params=True)