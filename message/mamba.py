from typing import Optional, Tuple
import math
from functools import partial
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from timm.models.layers import DropPath, trunc_normal_
from utils import apply_transform

from mamba_ssm.modules.mamba_simple import Mamba

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None
    
from .build import MODELS
from util.logger import *
from message.attention import FinalToothAtten


def _init_weights(
        module,
        n_layer,
        initializer_range=0.02,  # Now only used for embedding layer.
        rescale_prenorm_residual=True,
        n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Mamba Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)

class Block(nn.Module):
    def __init__(
            self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False, residual_in_fp32=False, drop_path=0.
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Mamba block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)

        # drop path 
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(self, hidden_states: Tensor, residual: Optional[Tensor] = None, inference_params=None):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        if not self.fused_add_norm:
            residual = (self.drop_path(hidden_states) + residual) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                self.drop_path(hidden_states),
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
    
def create_block(
        d_model,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        rms_norm=False,
        residual_in_fp32=False,
        fused_add_norm=False,
        layer_idx=None,
        drop_path=0.,
        device=None,
        dtype=None, ):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}

    mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = Block(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
        drop_path=drop_path,
    )
    block.layer_idx = layer_idx
    return block


class MixerModel(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_layer: int,
            ssm_cfg=None,
            norm_epsilon: float = 1e-5,
            rms_norm: bool = False,
            initializer_cfg=None,
            fused_add_norm=False,
            residual_in_fp32=False,
            drop_out_in_block: int = 0.,
            drop_path: int = 0.1,
            device=None,
            dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32

        # self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)

        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    drop_path=drop_path,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.drop_out_in_block = nn.Dropout(drop_out_in_block) if drop_out_in_block > 0. else nn.Identity()

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, input_ids, inference_params=None):
        hidden_states = input_ids  # + pos
        residual = None
        hidden_states = hidden_states
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params
            )
            hidden_states = self.drop_out_in_block(hidden_states)
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_add_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        return hidden_states

@MODELS.register_module()
class TargetPosMamba(nn.Module):
    def __init__(self, config, **kwargs):
        super(TargetPosMamba, self).__init__()
        self.config = config

        self.pos_dim = config.point_dim
        self.state_dim = config.state_dims
        self.trans_dim = self.pos_dim + self.state_dim
        self.depth = config.depth
        
        self.gdc_dim = config.dgc_dim

        self.use_gdc_token = False if not hasattr(self.config, "use_gdc_token") else self.config.use_cls_token
        self.drop_path = 0. if not hasattr(self.config, "drop_path") else self.config.drop_path
        self.rms_norm = False if not hasattr(self.config, "rms_norm") else self.config.rms_norm
        self.drop_out_in_block = 0. if not hasattr(self.config, "drop_out_in_block") else self.config.drop_out_in_block

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 256),
            nn.GELU(),
            nn.Linear(256, self.pos_dim)
        )
        
        self.final_atten = FinalToothAtten(d_model = self.trans_dim, layers = 2, h=4, d_ff = 2048, dropout=0.2)

        self.blocks = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks2 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks3 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks4 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)

        self.norm = nn.LayerNorm(self.trans_dim)
        self.norm2 = nn.LayerNorm(self.trans_dim)
        self.norm3 = nn.LayerNorm(self.trans_dim)
        self.norm4 = nn.LayerNorm(self.trans_dim)



        self.drop_out = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out2 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out3 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out4 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        
        self.linear21 = nn.Linear(self.trans_dim, self.trans_dim)
        self.linear22 = nn.Linear(self.trans_dim, 3)
        self.linear23 = nn.Linear(self.trans_dim, 4)

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Mamba')

            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Mamba')


            print_log(f'[Mamba] Successful Loading the ckpt from {bert_ckpt_path}', logger='Mamba')
        else:
            print_log('Training from scratch!!!', logger='Mamba')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, raw_tooth, state_embedding, tooth_embedding, toothpoint_embedding):

        up_down_idx = [1,1+14,2,2+14,3,3+14,4,4+14,5,5+14,6,6+14,7,7+14,8,8+14,9,9+14,10,10+14,11,11+14,12,12+14,13,13+14,14,14+14]   
        up_down_idx = torch.tensor(up_down_idx) - 1
        original_idx = torch.argsort(up_down_idx)

        raw_tooth = raw_tooth.transpose(-1,-2)
        raw_tooth_copy = raw_tooth

        mask = torch.sum(raw_tooth, dim = [-1,-2]) == 0
        mask = mask.unsqueeze(-1).unsqueeze(-1)
        
        traversal_order1 = raw_tooth[:, :, :, 1].argsort(dim = -1)

        raw_tooth = self.pos_embed(raw_tooth)

        B, T, N, _ = raw_tooth.shape
        tooth_embedding = tooth_embedding.view(B,T,self.pos_dim).unsqueeze(2).expand(-1,-1,N,-1)
        state_embedding = state_embedding.view(B,T,self.state_dim).unsqueeze(2).expand(-1,-1,N,-1)
        toothpoint_embedding = toothpoint_embedding.view(B,T,N,self.pos_dim)

        point_embedding = raw_tooth + tooth_embedding + toothpoint_embedding
        point_embedding = torch.cat((point_embedding, state_embedding), dim=-1)
        point_embedding = ~mask * point_embedding
        
        sorted_points = torch.gather(point_embedding, 2, traversal_order1.unsqueeze(-1).expand(-1,-1,-1,self.trans_dim))

        sorted_points_updown = sorted_points[:,up_down_idx]

        sorted_points = sorted_points.view(B, T*N, self.trans_dim)
        sorted_points_reverse = torch.flip(sorted_points, dims=[1]) 

        sorted_points_updown = sorted_points_updown.view(B, T*N, self.trans_dim)
        sorted_points_updown_reverse = torch.flip(sorted_points_updown, dims=[1])
        
        all_points = sorted_points
        
        x = self.drop_out(all_points)
        x = self.blocks(x)
        x = self.norm(x)
        
        x2 = self.drop_out2(sorted_points_reverse)
        x2 = self.blocks2(x2)
        x2 = self.norm2(x2)
        
        x3 = self.drop_out3(sorted_points_updown)
        x3 = self.blocks3(x3)
        x3 = self.norm3(x3)
        
        x4 = self.drop_out4(sorted_points_updown_reverse)
        x4 = self.blocks4(x4)
        x4 = self.norm4(x4)
        
        x = x.view(B, T, N, self.trans_dim)
        x2 = torch.flip(x2, dims=[1])
        x2 = x2.view(B, T, N, self.trans_dim)
        
        x3 = x3.view(B, T, N, self.trans_dim)
        x3 = x3[:, original_idx]
        
        x4 = torch.flip(x4, dims=[1])
        x4 = x4.view(B, T, N, self.trans_dim)
        x4 = x4[:, original_idx]
            
        x = (x + x2 + x3 + x4) / 4
        
        x = torch.mean(x,dim = 2)

        x = self.final_atten((x))
        
        x = F.relu(self.linear21(x))
        transv = 10*F.tanh(self.linear22(x))
        x = F.tanh(self.linear23(x))
        dofx = torch.nn.functional.normalize(x, dim=-1)
        
        return transv, dofx
    
@MODELS.register_module()
class ToothPointMamba(nn.Module):
    def __init__(self, config, **kwargs):
        super(ToothPointMamba, self).__init__()
        # mamba 层数可以深一点，大概depth=6，trans_dim=512
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        
        self.trans_max_std = config.trans_max_std
        self.trans_min_std = config.trans_min_std
        self.rot_max_std = config.rot_max_std
        self.rot_min_std = config.rot_min_std
        self.bidirection_predict = config.bidirection_prediction
        
        self.gdc_dim = config.dgc_dim

        self.encoder_dims = config.encoder_dims

        self.point_feature = self.config.point_level_feature
        self.use_gdc_token = False if not hasattr(self.config, "use_gdc_token") else self.config.use_cls_token
        self.drop_path = 0. if not hasattr(self.config, "drop_path") else self.config.drop_path
        self.rms_norm = False if not hasattr(self.config, "rms_norm") else self.config.rms_norm
        self.drop_out_in_block = 0. if not hasattr(self.config, "drop_out_in_block") else self.config.drop_out_in_block

        self.pos_embed = nn.Sequential(
            nn.Linear(self.encoder_dims, 256),
            nn.GELU(),
            nn.Linear(256, self.trans_dim)
        )
        
        self.final_atten = FinalToothAtten(d_model = self.trans_dim, layers = 2, h=4, d_ff = 2048, dropout=0.2)
        self.final_atten2 = FinalToothAtten(d_model = self.trans_dim, layers = 2, h=4, d_ff = 2048, dropout=0.2)
        # self.final_atten3 = FinalToothAtten(d_model = self.trans_dim, layers = 2, h=4, d_ff = 2048, dropout=0.2)

        self.blocks = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks2 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks3 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks4 = MixerModel(d_model=self.trans_dim,
                                 n_layer=self.depth,
                                 rms_norm=self.rms_norm,
                                 drop_out_in_block=self.drop_out_in_block,
                                 drop_path=self.drop_path)
        
        self.blocks5 = MixerModel(d_model=self.trans_dim,
                                  n_layer=self.depth,
                                  rms_norm=self.rms_norm,
                                  drop_out_in_block=self.drop_out_in_block,
                                  drop_path=self.drop_path)

        self.norm = nn.LayerNorm(self.trans_dim)
        self.norm2 = nn.LayerNorm(self.trans_dim)
        self.norm3 = nn.LayerNorm(self.trans_dim)
        self.norm4 = nn.LayerNorm(self.trans_dim)
        self.norm5 = nn.LayerNorm(self.trans_dim)


        self.drop_out = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out2 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out3 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out4 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.drop_out5 = nn.Dropout(config.drop_out) if "drop_out" in config else nn.Dropout(0)
        self.feedward = nn.Linear(self.trans_dim, self.trans_dim)
        # self.feedforward = nn.Sequential(
        #     nn.Linear(self.trans_dim, self.trans_dim * 4),
        #     nn.ReLU(),
        #     nn.Linear(self.trans_dim * 4, self.trans_dim)
        # )
        self.steps_pred = nn.Linear(self.trans_dim, 1)
        if self.bidirection_predict:
            self.trans_mean = nn.Linear(self.trans_dim, 6)
            self.rot_mean = nn.Linear(self.trans_dim, 6)
            self.trans_std = nn.Linear(self.trans_dim, 6)
            self.rot_std = nn.Linear(self.trans_dim, 6)
        else:
            self.trans_mean = nn.Linear(self.trans_dim, 3)
            self.rot_mean = nn.Linear(self.trans_dim, 3)
            self.trans_std = nn.Linear(self.trans_dim, 3)
            self.rot_std = nn.Linear(self.trans_dim, 3)

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Mamba')

            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Mamba')


            print_log(f'[Mamba] Successful Loading the ckpt from {bert_ckpt_path}', logger='Mamba')
        else:
            print_log('Training from scratch!!!', logger='Mamba')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def get_point_level_embedding(self, tooth_point_embedding, tooth_embedding, state_embedding, mask, traversal_order, up_down_idx):
        B, S, T, N, C = tooth_point_embedding.shape
        tooth_embedding = tooth_embedding.unsqueeze(-2).expand(-1, -1, -1, N, -1)
        state_embedding = state_embedding.unsqueeze(-2).expand(-1, -1, -1, N, -1)
        mask = mask.unsqueeze(1).expand(-1, S, -1).unsqueeze(-1).expand(-1, -1, -1, N).unsqueeze(-1)

        tooth_embedding = tooth_embedding + tooth_point_embedding
        tooth_embedding = ~mask * torch.cat((state_embedding, tooth_embedding), dim=-1)
        B, S, T, N, C = tooth_embedding.shape
        
        sorted_tooth = torch.gather(tooth_embedding, 2, traversal_order.unsqueeze(1).expand(-1,S,-1).unsqueeze(-1).expand(-1,-1,-1,N).unsqueeze(-1).expand(-1,-1,-1,-1,C)).view(-1,T,N,C).view(B*S, -1, C)
        sorted_tooth_updown = torch.gather(tooth_embedding, 2, up_down_idx.unsqueeze(0).expand(B,-1).unsqueeze(1).expand(B,S,-1).unsqueeze(-1).expand(-1,-1,-1,N).unsqueeze(-1).expand(-1,-1,-1,-1,C)).view(-1,T,N,C).view(B*S,-1,C)
        sorted_tooth_reverse = torch.flip(sorted_tooth, dims=[1])
        sorted_tooth_updown_reverse = torch.flip(sorted_tooth_updown, dims=[1])

        return sorted_tooth, sorted_tooth_updown, sorted_tooth_reverse, sorted_tooth_updown_reverse
    
    def get_tooth_level_embedding(self, tooth_embedding, state_embedding, mask, traversal_order, up_down_idx):
        # tooth_embedding = self.pos_embed(tooth_embedding)
        B, S, T, C = tooth_embedding.shape
        mask = mask.unsqueeze(1).expand(-1, S, -1).unsqueeze(-1)
        
#        print(f'raw_tooth_sort:{raw_tooth[:,-1,1,:]}, sum of tooth_embedding:{tooth_embedding[:,-1,:]}')
        tooth_embedding = torch.cat((state_embedding, tooth_embedding), dim=-1)
        tooth_embedding = ~mask * tooth_embedding
        B, S, T, C = tooth_embedding.shape

        sorted_tooth = torch.gather(tooth_embedding, 2, traversal_order.unsqueeze(1).expand(-1,S,-1).unsqueeze(-1).expand(-1,-1,-1,C)).view(-1,T,C)
        sorted_tooth_updown = torch.gather(tooth_embedding, 2, up_down_idx.unsqueeze(0).expand(B,-1).unsqueeze(1).expand(B,S,-1).unsqueeze(-1).expand(-1,-1,-1,C)).view(-1,T,C)
        sorted_tooth_reverse = torch.flip(sorted_tooth, dims=[1])
        sorted_tooth_updown_reverse = torch.flip(sorted_tooth_updown, dims=[1])

        return sorted_tooth, sorted_tooth_updown, sorted_tooth_reverse, sorted_tooth_updown_reverse

    def forward(self, raw_tooth, state_embedding, tooth_embedding, tooth_point_embedding, center):
        raw_tooth = raw_tooth.transpose(-1,-2)
        mask = torch.sum(raw_tooth, dim = [-1,-2]) == 0
        up_down_idx = [0,0+14,1,1+14,2,2+14,3,3+14,4,4+14,5,5+14,6,6+14,7,7+14,8,8+14,9,9+14,10,10+14,11,11+14,12,12+14,13,13+14]
        up_down_idx = torch.tensor(up_down_idx)
        up_down_idx = up_down_idx.to(center.device)
        original_idx = torch.argsort(up_down_idx)
        B, S, T, C = tooth_embedding.shape
        traversal_order = center[:, :, 1].argsort(dim = -1)
        if self.point_feature:
            sorted_tooth, sorted_tooth_updown, sorted_tooth_reverse, sorted_tooth_updown_reverse = self.get_point_level_embedding(tooth_point_embedding, tooth_embedding, state_embedding, mask, traversal_order, up_down_idx)
        else:
            sorted_tooth, sorted_tooth_updown, sorted_tooth_reverse, sorted_tooth_updown_reverse = self.get_tooth_level_embedding(tooth_embedding, state_embedding, mask, traversal_order, up_down_idx)
        C = sorted_tooth.shape[-1]
        all_tooth = sorted_tooth
        x = self.drop_out(all_tooth)
        x = self.blocks(x)
        # for name, param in self.blocks.named_parameters():
        #     print(f"Parameter: {name} has values: {torch.mean(param.data)}")
        x = self.norm(x)
        # assert not torch.isnan(x).any()
        # x = x.view(B,N,T,C)
        
        x2 = self.drop_out2(sorted_tooth_reverse)
        x2 = self.blocks2(x2)
        x2 = self.norm2(x2)
        # assert not torch.isnan(x2).any()
        # x2 = x2.view(B,N,T,C)
        
        x3 = self.drop_out3(sorted_tooth_updown)
        x3 = self.blocks3(x3)
        x3 = self.norm3(x3)
        # assert not torch.isnan(x3).any()
        # x3 = x3.view(B,N,T,C)
        
        x4 = self.drop_out4(sorted_tooth_updown_reverse)
        x4 = self.blocks4(x4)
        x4 = self.norm4(x4)
        # assert not torch.isnan(x4).any()
        # x4 = x4.view(B,N,T,C)

        if self.point_feature:
            N = tooth_point_embedding.shape[-2]
            x = x.view(B*S,T,N,C)
            x2 = torch.flip(x2, dims=[1])
            x2 = x2.view(B*S,T,N,C)
            x3 = x3.view(B*S,T,N,C)
            x3 = x3[:, original_idx]
            
            x4 = torch.flip(x4, dims=[1])
            x4 = x4.view(B*S,T,N,C)
            x4 = x4[:, original_idx]
            
            x = (x + x2 + x3 + x4) / 4
            x = torch.mean(x, dim=-2)
        else:
            x2 = torch.flip(x2, dims=[1])
            x3 = x3[:, original_idx]
            
            x4 = torch.flip(x4, dims=[1])
            x4 = x4[:, original_idx]
            
            x = (x + x2 + x3 + x4) / 4
        
        x = self.drop_out5(x)
        x = self.blocks5(x)
        x = self.norm5(x)

        x = self.final_atten(x)
        # assert not torch.isnan(x).any()
        
        x = x.view(B, S, T, C).transpose(1, 2)
        x = x.reshape(-1, S, C)
        # 是否可以做一个特殊的mask，让step同时从两个端点像中心生成，attention可以关注到两端所有已生成的step
        # train的时候每个step生成两个trans，一个指向下一步，一个指向上一步，计算loss时对前半段计算下一步的loss，对后半段计算上一步的loss
        # forward attention
        attn_mask = torch.tril(torch.ones(S, S)).to(center.device)
        if self.bidirection_predict:
            backward_attn_mask = torch.fliplr(attn_mask)
            attn_mask = torch.max(attn_mask, backward_attn_mask)
            attn_mask[S//2:] = torch.flip(attn_mask, dims=[0])[S//2:]
        x = self.final_atten2(x, attn_mask)
        # backward attention
        # backward_attn_mask = torch.triu(torch.ones(S, S)).to(center.device)
        # back = self.final_atten3(x, backward_attn_mask)
        
        x = x.view(B, T, S, C).transpose(1, 2)
        
        x = F.relu(self.feedward(x))
        step_states = torch.mean(x, dim=2)  # [B, T, C]
        steps = self.steps_pred(step_states)
        hidden_state = x
        trans_mean = F.tanh(self.trans_mean(x))
        rot_mean =  F.tanh(self.rot_mean(x))
        trans_std = F.sigmoid(self.trans_std(x)) * (self.trans_max_std - self.trans_min_std) + self.trans_min_std
        rot_std = F.sigmoid(self.rot_std(x)) * (self.rot_max_std - self.rot_min_std) + self.rot_min_std
        # transv = 10*F.tanh(self.linear22(x))
        # dofx = 1.5*F.tanh(self.linear23(x))
        # dofx = torch.nn.functional.normalize(x, dim=-1)
        
        # pred_points = apply_transform(raw_tooth_copy, transv, dofx, center)
        
        return trans_mean, rot_mean, trans_std, rot_std, steps, hidden_state

