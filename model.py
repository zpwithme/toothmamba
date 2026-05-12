import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from utils import get_graph_feature
from message import build_model_from_cfg

# encoder
class DGCNN(nn.Module):
    def __init__(self, args):
        super(DGCNN, self).__init__()
        self.args = args
        self.k = args.k
        self.output_channels = args.output_channels

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(args.emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(3*2, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, args.emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.linear1 = nn.Linear(args.emb_dims*2, 256, bias=False)
        self.bn6 = nn.BatchNorm1d(256)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.linear2 = nn.Linear(256, 512)
        self.bn7 = nn.BatchNorm1d(512)
        self.dp2 = nn.Dropout(p=args.dropout)
        self.linear3 = nn.Linear(512, self.output_channels)

    def forward(self, x):
        batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]


        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)

        point_feature = torch.cat((x, x), 1).transpose(-1, -2).contiguous()
        # point_feature = point_feature[:,::8,:]
        point_feature = self.linear1(point_feature).transpose(-1, -2).contiguous()
        point_feature = F.leaky_relu(self.bn6(point_feature), negative_slope=0.2)
        point_feature = self.dp1(point_feature)
        point_feature = self.linear2(point_feature.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
        point_feature = F.leaky_relu(self.bn7(point_feature), negative_slope=0.2)
        point_feature = self.dp2(point_feature)
        point_feature = self.linear3(point_feature.transpose(-1, -2).contiguous())

        global_feature = torch.cat((x1, x2), 1)
        global_feature = F.leaky_relu(self.bn6(self.linear1(global_feature)), negative_slope=0.2)
        global_feature = self.dp1(global_feature)
        global_feature = F.leaky_relu(self.bn7(self.linear2(global_feature)), negative_slope=0.2)
        global_feature = self.dp2(global_feature)
        global_feature = self.linear3(global_feature)

        return point_feature, global_feature        # (batch_size, output_channels)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
        nn.Linear(frequency_embedding_size, hidden_size, bias=True),
        nn.SiLU(),
        nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    
class ToothEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.UseBone = getattr(args, 'use_bone', False)  # 默认为False
        self.TimeStep = False
        if args.model == 'process_predictor':
            self.TimeStep = True
        self.state_input_dim = args.state_input_dim
        self.state_output_dim = args.state_output_dim
        self.state_encoder1 = nn.Linear(self.state_input_dim, 256)
        self.bn = nn.BatchNorm2d(256) if self.TimeStep else nn.BatchNorm1d(256)
        self.act = nn.GELU()
        self.dp = nn.Dropout(p=args.dropout)
        self.state_encoder2 = nn.Linear(256, self.state_output_dim)
        self.points_encoder = DGCNN(args)
        if self.UseBone:
            self.BoneL_encoder = DGCNN(args)
            self.BoneU_encoder = DGCNN(args)
        self.timestep_encoder = TimestepEmbedder(self.state_output_dim)

    def forward(self, state, raw_tooth_norm, boneL=None, boneU=None):
        if self.TimeStep:
            B, S, T, _ = state.shape
            timestep = torch.arange(0, S).to(state)
            raw_tooth_point_embedding, raw_tooth_embedding = self.points_encoder(raw_tooth_norm)
            # x1 = torch.mean(raw_tooth_embedding)
            # v1 = torch.var(raw_tooth_embedding)
            # x2 = torch.mean(raw_tooth_point_embedding)
            # v2 = torch.var(raw_tooth_point_embedding)
            # raw_tooth_embedding = raw_tooth_embedding / 50
            raw_tooth_point_embedding = raw_tooth_point_embedding.view(B, T, -1, self.args.output_channels).unsqueeze(1).expand(-1, S, -1, -1, -1)
            raw_tooth_embedding = raw_tooth_embedding.view(B, T, -1).unsqueeze(1).expand(-1, S, -1, -1)
            
            state_embedding = self.state_encoder1(state)
            state_embedding = state_embedding.transpose(-1, 1).contiguous()
            state_embedding = self.act(self.bn(state_embedding).transpose(-1, 1).contiguous())
            state_embedding = self.state_encoder2(self.dp(state_embedding))
            # x3 = torch.mean(state_embedding)
            # v3 = torch.var(state_embedding)
            timestep_embedding = self.timestep_encoder(timestep)
            timestep_embedding = timestep_embedding.unsqueeze(0).expand(B, -1, -1).unsqueeze(2).expand(-1, -1, T, -1)
            state_embedding = state_embedding + timestep_embedding
            # tooth_embedding = torch.concatenate((state_embedding, raw_tooth_embedding), dim=-1)
        else:
            B, T, _ = state.shape
            raw_tooth_point_embedding, raw_tooth_embedding = self.points_encoder(raw_tooth_norm)
            raw_tooth_point_embedding = raw_tooth_point_embedding.view(B, T, -1, self.args.output_channels)
            raw_tooth_embedding = raw_tooth_embedding.view(B, T, -1)

            state_embedding = self.state_encoder1(state)
            state_embedding = state_embedding.transpose(-1, 1).contiguous()
            state_embedding = self.act(self.bn(state_embedding).transpose(-1, 1).contiguous())
            state_embedding = self.state_encoder2(self.dp(state_embedding))
            if self.UseBone:
                _, boneL_embedding = self.BoneL_encoder(boneL)
                _, boneU_embedding = self.BoneU_encoder(boneU)
                bone_embedding = boneL_embedding + boneU_embedding
                state_embedding = state_embedding + bone_embedding.unsqueeze(1).expand(-1, T, -1)

        return state_embedding, raw_tooth_embedding, raw_tooth_point_embedding
      
class VAEncoder(nn.Module):
    def __init__(self, args):
        super(VAEncoder, self).__init__()
        self.output_channels = args.output_channels
        self.latent_dim = args.latent_dim
        self.feature = DGCNN(args)
        self.mu = nn.Linear(self.output_channels, self.latent_dim)
        self.logstd = nn.Linear(self.output_channels, self.latent_dim)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        _, x = self.feature(x)
        x = self.LeakyReLU(x)
        mu = self.mu(x)
        logstd = self.logstd(x)

        return mu, logstd
    
class AEncoder(nn.Module):
    def __init__(self, args):
        super(AEncoder, self).__init__()
        self.output_channels = args.output_channels
        self.latent_dim = args.latent_dim
        self.feature = DGCNN(args)
        self.linear = nn.Linear(self.output_channels, self.latent_dim)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        _, x = self.feature(x)
        x = self.LeakyReLU(x)
        x = self.linear(x)

        return x

class Decoder(nn.Module):
    def __init__(self, args):
        super(Decoder, self).__init__()
        self.input_dim = args.latent_dim
        self.num_points = args.num_points

        self.linear1 = nn.Linear(self.input_dim, 256)
        self.linear2 = nn.Linear(256, 512)
        self.linear3 = nn.Linear(512, self.num_points * 3)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        x = self.LeakyReLU(self.linear1(x))
        x = self.LeakyReLU(self.linear2(x))
        x = self.linear3(x)
        result = x.view(-1, 3, self.num_points)     # 与DGCNN的输入对应

        return result

class Tooth_VAE(nn.Module):
    def __init__(self, args):
        super(Tooth_VAE, self).__init__()

        self.Encoder = VAEncoder(args)
        self.Decoder = Decoder(args)

    def reparameterization(self, mu, logstd):
        std = torch.exp(0.5 * logstd)
        eps = torch.randn_like(std)

        return eps * std + mu

    def forward(self, x):
        mu, log_std = self.Encoder(x)
        z = self.reparameterization(mu, log_std)
        PointCloud = self.Decoder(z)

        return PointCloud, mu, log_std
    
class Tooth_AE(nn.Module):
    def __init__(self, args):
        super(Tooth_AE, self).__init__()
        self.Encoder = AEncoder(args)
        self.Decoder = Decoder(args)

    def forward(self, x):
        latent = self.Encoder(x)
        PointCloud = self.Decoder(latent)

        return PointCloud
    
      