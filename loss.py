import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import nearest_point_distance, nearest_all_point_distance


class GeometricReconstructionLoss(nn.Module):
    def __init__(self):
        super(GeometricReconstructionLoss, self).__init__()

    def forward(self, pred_points, target_points):
        # points shape: (batch_size, num_dims, num_points)
        num_points = pred_points.size(2)
        recon_loss = (nearest_all_point_distance(pred_points, target_points) + nearest_all_point_distance(target_points, pred_points)) / 2
        
        mean_recon_loss = torch.mean(recon_loss)
        point_loss = mean_recon_loss / num_points


        return mean_recon_loss, point_loss
    
class KLDLoss(nn.Module):
    def __init__(self):
        super(KLDLoss, self).__init__()

    def forward(self, mu, log_var):
        return torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)
    