# -*- coding: utf-8 -*-
"""
Created on Thu Aug 31 14:57:38 2023

@author: COCHE User
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from model.Lora_layer_default import *
from ablation_model.lsnet_ablation import LSNet

def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2
def Cutmix(x, y, device, alpha=0.75):
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size()[0]).to(device)
    x = x.permute(0,2,1,3)
    y_a = y
    y_b = y[rand_index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_mix = lam * y_a + (1 - lam) * y_b
    return  x.permute(0,2,1,3), y_mix
def Cutmix_student(x, y, device, alpha=0.75,valid_lead_num=12):
    if valid_lead_num == 1:
        x_mix = torch.zeros_like(x,device=device) + x.data
        activate_lead = [0]
        x = x[:, activate_lead, :, :]
    elif valid_lead_num == 3:
        x_mix = torch.zeros_like(x, device=device) + x.data
        activate_lead = [1,6,10]
        x = x[:, activate_lead, :, :]
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size()[0]).to(device)
    x = x.permute(0,2,1,3)
    y_a = y
    y_b = y[rand_index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_mix = lam * y_a + (1 - lam) * y_b
    if valid_lead_num < 12:
        x_mix[:, activate_lead, :, :] = x.permute(0,2,1,3)
    else:
        x_mix = x.permute(0,2,1,3)
    return  x_mix, y_mix
def rand_interval(L, lam):
    cut_rat = np.sqrt(1. - lam) 
    cut_len = int(L * cut_rat)  
    cx = np.random.randint(L)
    bbx1 = np.clip(cx - cut_len // 2, 0, L)
    bbx2 = np.clip(cx + cut_len // 2, 0, L)
    return bbx1, bbx2
def Cutmix_ECG(x, y, device, alpha=0.75):
    if alpha <= 0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size()[0]).to(device)
    target_a = y
    target_b = y[rand_index]
    L = x.size()[2]
    bbx1, bbx2 = rand_interval(L, lam)
    x[:, :, bbx1:bbx2] = x[rand_index, :, bbx1:bbx2]
    actual_lam = 1. - ((bbx2 - bbx1) / L)
    y_mixed = target_a * actual_lam + target_b * (1. - actual_lam)
    return x, y_mixed
def Cutmix_ECG_student(x, y, device, alpha=0.75, valid_lead_num=12):
    if alpha <= 0:
        return x, y
    if valid_lead_num == 1:
        x_mix = torch.zeros_like(x, device=device) + x.data
        activate_lead = [0]
        x = x[:, activate_lead, :]
    elif valid_lead_num == 3:
        x_mix = torch.zeros_like(x, device=device) + x.data
        activate_lead = [1,6,10]
        x = x[:, activate_lead, :]

    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size()[0]).to(device)
    target_a = y
    target_b = y[rand_index]
    L = x.size()[2]
    bbx1, bbx2 = rand_interval(L, lam)
    x[:, :, bbx1:bbx2] = x[rand_index, :, bbx1:bbx2]
    actual_lam = 1. - ((bbx2 - bbx1) / L)
    y_mixed = target_a * actual_lam + target_b * (1. - actual_lam)
    if valid_lead_num < 12:
        x_mix[:, activate_lead, :] = x
    else:
        x_mix = x
    return x_mix, y_mixed
def mask_ecg_signal(signal, valid_lead_num):
    if valid_lead_num == 1:
        mask_lead = np.arange(1,12)
        if signal.dim() == 4:
            signal[:, mask_lead, :, :] = 0
        else:
            signal[:, mask_lead, :] = 0
        return signal
    elif valid_lead_num == 3:
        mask_lead = [0, 2, 3, 4, 5, 7, 8, 9, 11]
        if signal.dim() == 4:
            signal[:, mask_lead, :, :] = 0
        else:
            signal[:, mask_lead, :] = 0
        return signal
    else:
        return signal

class PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim, max_len=200):
        super(PositionalEncoding, self).__init__()
        positional_encoding = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        positional_encoding[:, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('positional_encoding', positional_encoding)

    def forward(self, x):
        x = x + self.positional_encoding[:x.size(1), :]
        return x

class TransformerLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads,rank_list, dropout_coef, seq_length=96,information='fisher'):
        super(TransformerLayer, self).__init__()
        config = {'n_head':num_heads, 'r':rank_list[0], 'lora_attn_alpha':1,'lora_dropout':0.0} 
        self.self_attention = Attention(hidden_dim, seq_length, config, scale=True,information=information, dropout_coef = dropout_coef)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc1 = Linear(hidden_dim, 4 * hidden_dim,r=rank_list[1],information=information, dropout_coef = dropout_coef)
        self.fc2 = Linear(4 * hidden_dim, hidden_dim,r=rank_list[2],information=information, dropout_coef = dropout_coef)
    
    def feed_forward(self,x):
        x = F.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
    def compute_grad_layer(self):
        grad_list=[self.self_attention.c_attn.estimate_grad(),self.fc1.estimate_grad(),self.fc2.estimate_grad()]
        return grad_list
    
    def freeze_A_grad_layer(self):
        self.self_attention.c_attn.lora_A.requires_grad = False
        self.fc1.lora_A.requires_grad = False
        self.fc2.lora_A.requires_grad = False
        return 
    
    def forward(self, x):
        x = x + self.self_attention(self.norm1(x))[0]
        x = x + self.feed_forward(self.norm2(x))
        return x

    def reset_rank_state(self):
        self.self_attention.c_attn.enable_deactivation = not self.self_attention.c_attn.enable_deactivation
        self.fc1.enable_deactivation = not self.fc1.enable_deactivation
        self.fc2.enable_deactivation = not self.fc2.enable_deactivation
        return

    def merge_layer(self):
        self.self_attention.c_attn.merge()
        self.fc1.merge()
        self.fc2.merge()
        return

class MyResidualBlock(nn.Module):
    def __init__(self,input_complexity,output_complexity,stride,downsample,rank_list,dropout_coef,information='fisher'):
        super(MyResidualBlock,self).__init__()
        self.downsample = downsample
        self.stride = stride if self.downsample else 1
        K = 9
        P = (K-1)//2
        self.conv1 = Conv2d(in_channels=input_complexity,
                               out_channels=output_complexity,
                               kernel_size=(1,K),
                               stride=(1,self.stride),
                               padding=(0,P),
                               bias=True,r=rank_list[0],information=information,dropout_coef=dropout_coef)
        self.bn1 = nn.BatchNorm2d(output_complexity)
        self.conv2 = Conv2d(in_channels=output_complexity,
                               out_channels=output_complexity,
                               kernel_size=(1,K),
                               padding=(0,P),
                               bias=True,r=rank_list[1],information=information,dropout_coef=dropout_coef)
        self.bn2 = nn.BatchNorm2d(output_complexity)
        if self.downsample:
            self.idfunc_0 = nn.AvgPool2d(kernel_size=(1,self.stride),stride=(1,self.stride))
            self.conv3 = Conv2d(in_channels=input_complexity,
                                      out_channels=output_complexity,
                                      kernel_size=(1,1),
                                      bias=True,r=rank_list[2],information=information,dropout_coef=dropout_coef)

    def forward(self, x):
        identity = x
        x = F.leaky_relu(self.bn1(self.conv1(x)))       
        x = F.leaky_relu(self.bn2(self.conv2(x)))
        if self.downsample:
            identity = self.idfunc_0(identity)
            identity = self.conv3(identity)
        x = x+identity
        return x
    
    def compute_grad_layer(self):
        grad_list=[self.conv1.estimate_grad(),self.conv2.estimate_grad(),self.conv3.estimate_grad()]
        return grad_list
    
    def freeze_A_grad_layer(self):
        self.conv1.lora_A.requires_grad = False
        self.conv2.lora_A.requires_grad = False
        self.conv3.lora_A.requires_grad = False
        return 

    def reset_rank_state(self):
        self.conv1.enable_deactivation = not self.conv1.enable_deactivation
        self.conv2.enable_deactivation = not self.conv2.enable_deactivation
        self.conv3.enable_deactivation = not self.conv3.enable_deactivation
        return

    def merge_layer(self):
        self.conv1.merge()
        self.conv2.merge()
        self.conv3.merge()
        return

class NN_default(nn.Module):
    def __init__(self,nOUT,complexity,inputchannel,input_length=1152,
                 num_layers=35,rank_list=32,information='fisher',
                 num_encoder_layers=3,dropout_coef=0.2,pos_max_len=200):
        super(NN_default,self).__init__()
        stride = 4
        self.input_length = input_length
        self.num_layers = num_layers
        self.num_encoder_layers=num_encoder_layers
        self.num_classifier_layers=2
        assert (num_layers-3*self.num_encoder_layers-self.num_classifier_layers) % 3 == 0
        if isinstance(rank_list, int):
            self.rank_list = (np.zeros(num_layers)+rank_list).astype(int)
        else:
            self.rank_list = rank_list
            
        self.encoder_layers = nn.ModuleList(
                [MyResidualBlock(inputchannel, complexity, stride, downsample=True, rank_list=self.rank_list[0:3],information=information,dropout_coef=dropout_coef)])
        self.encoder_layers += nn.ModuleList(
                [MyResidualBlock(complexity, complexity, stride, downsample=True, rank_list=self.rank_list[3*(i+1):3*(i+2)],information=information,dropout_coef=dropout_coef) for i in range(self.num_encoder_layers-1)])
        
        self.classifier = nn.ModuleList(
            [Linear(complexity,complexity, r=self.rank_list[num_layers-2-i],merge_weights=False,information=information,dropout_coef=dropout_coef) for i in range(self.num_classifier_layers-1)]
        )
        self.classifier += nn.ModuleList([Linear(complexity,nOUT, r=0,merge_weights=False,information=information,dropout_coef=dropout_coef)])
        
        seq_len = self.input_length // (4 ** self.num_encoder_layers)
        seq_len = max(seq_len, 96)
        self.num_transformer_layers=self.num_layers-(3*self.num_encoder_layers+self.num_classifier_layers)
        self.transformer_layers = nn.ModuleList(
            [TransformerLayer(complexity, num_heads=16,seq_length=seq_len,rank_list=self.rank_list[3*(i+self.num_encoder_layers):3*(i+1+self.num_encoder_layers)],information=information,dropout_coef=dropout_coef) for i in range(self.num_transformer_layers // 3)]
        )
        self.position_encoding = PositionalEncoding(complexity,max_len=pos_max_len)
        self.pool = nn.AdaptiveMaxPool1d(output_size=1)
        self.Pretrained = False
        
    def compute_grad(self):
        grad_list=[]
        for layer in self.encoder_layers:
            grad_list.extend(layer.compute_grad_layer())
        for layer in self.transformer_layers:
            grad_list.extend(layer.compute_grad_layer())
        for layer in self.classifier:
            if layer.r > 0:
                grad_list.extend([layer.estimate_grad()])
        return grad_list

    def network_rank_state_reset(self):
        for layer in self.encoder_layers:
            layer.reset_rank_state()
        for layer in self.transformer_layers:
            layer.reset_rank_state()

    def get_network_rank_state_reset(self):
        return self.encoder_layers[0].conv1.enable_deactivation

    def merge_net(self):
        for layer in self.encoder_layers:
            layer.merge_layer()
        for layer in self.transformer_layers:
            layer.merge_layer()
        for layer in self.classifier:
            if layer.r > 0:
                layer.merge()
        return

    def freeze_A_grad(self):
        for layer in self.encoder_layers:
            layer.freeze_A_grad_layer()
        for layer in self.transformer_layers:
            layer.freeze_A_grad_layer()
        for layer in self.classifier:
            layer.lora_A.requires_grad = False
        return 
    
    def feature_extraction(self, x, semi_flag = False):
        if x.dim() == 3:
            x = x.unsqueeze(2)
        for layer in self.encoder_layers:
            x = layer(x)
        if semi_flag:
            x = x[0:len(x)//2,:,:,:]
        x = x.squeeze(2).permute(0, 2, 1)
        x = self.position_encoding(x)
        for layer in self.transformer_layers:
            x = layer(x)
        x = x.permute(0, 2, 1)
        return x

    def forward(self, x, semi_flag = False):
        x = self.feature_extraction(x, semi_flag)
        out = self.pool(x).squeeze(2)
        for layer in self.classifier:
            out = layer(out)
        return out

class LSTrans_default(nn.Module):
    def __init__(self, nOUT, out_channels, in_channels, input_length,
                 num_layers, num_encoder_layers=1,
                 rank_list=32, information='fisher', 
                 dropout_coef=0.2, pos_max_len=200,
                 ablation_odd='none', ablation_even='none'):
        super(LSTrans_default, self).__init__()
        self.input_length = input_length
        self.num_layers = num_layers
        self.num_encoder_layers = num_encoder_layers
        self.num_classifier_layers = 2
        lsnet_rank_usage = 4 * self.num_encoder_layers
        assert (num_layers - lsnet_rank_usage - self.num_classifier_layers) % 3 == 0

        if isinstance(rank_list, int):
            self.rank_list = (np.zeros(num_layers) + rank_list).astype(int)
        else:
            self.rank_list = rank_list

        self.encoder = LSNet(
            in_channels=in_channels, 
            input_length=self.input_length,
            embed_dim=[64, 128, 256, out_channels],  
            rank_list=self.rank_list[0:4],
            information=information,
            ablation_odd=ablation_odd,
            ablation_even=ablation_even
        )

        self.num_transformer_layers = self.num_layers - (lsnet_rank_usage + self.num_classifier_layers)
        seq_len = self.input_length // (4 ** self.num_encoder_layers)
        seq_len = max(seq_len, 96)
        self.position_encoding = PositionalEncoding(out_channels, max_len=pos_max_len)
        self.transformer_layers = nn.ModuleList([
            TransformerLayer(out_channels, num_heads=16, seq_length=seq_len, 
                             rank_list=self.rank_list[(3*i+lsnet_rank_usage):(3*(i+1)+lsnet_rank_usage)], 
                             information=information, dropout_coef=dropout_coef) 
            for i in range(self.num_transformer_layers // 3)
        ])
        self.pool = nn.AdaptiveMaxPool1d(output_size=1)

    def compute_grad(self):
        grad_list = []
        if hasattr(self.encoder, 'compute_grad_layer'):
            grad_list.extend(self.encoder.compute_grad_layer())
        for layer in self.transformer_layers:
            grad_list.extend(layer.compute_grad_layer())
        return grad_list

    def network_rank_state_reset(self):
        if hasattr(self.encoder, 'reset_rank_state'):
            self.encoder.reset_rank_state()
        for layer in self.transformer_layers:
            layer.reset_rank_state()

    def merge_net(self):
        if hasattr(self.encoder, 'merge_layer'):
            self.encoder.merge_layer()
        for layer in self.transformer_layers:
            layer.merge_layer()

    def freeze_A_grad(self):
        if hasattr(self.encoder, 'freeze_A_grad_layer'):
            self.encoder.freeze_A_grad_layer()
        for layer in self.transformer_layers:
            layer.freeze_A_grad_layer()

    def feature_extraction(self, x):
        x = self.encoder(x)
        x = x.permute(0, 2, 1)
        x = self.position_encoding(x) 
        for layer in self.transformer_layers:
            x = layer(x) 
        x = x.permute(0, 2, 1)
        return x

class LSTransECG(nn.Module):
    def __init__(self, nOUT, out_channels, in_channels, input_length,
                 num_layers, num_encoder_layers=1,
                 rank_list=32, information='fisher',
                 dropout_coef=0.2,
                 pos_max_len=200,
                 backbone=LSTrans_default,
                 ablation_odd='none',
                 ablation_even='none'):
        super(LSTransECG,self).__init__()
        self.num_classifier_layers = 2
        if isinstance(rank_list, int):
            self.rank_list = (np.zeros(num_layers) + rank_list).astype(int)
        else:
            self.rank_list = rank_list
   
        self.backbone = backbone(nOUT, out_channels, in_channels,
                                 input_length,
                                 num_layers, num_encoder_layers,
                                 rank_list, information, 
                                 dropout_coef, pos_max_len,
                                 ablation_odd=ablation_odd,
                                 ablation_even=ablation_even)
        self.classifier = nn.ModuleList([
            Linear(out_channels, out_channels, r=self.rank_list[num_layers-2-i], 
                   merge_weights=False, information=information, dropout_coef=dropout_coef) 
            for i in range(self.num_classifier_layers - 1)
        ])
        self.classifier += nn.ModuleList([
            Linear(out_channels, nOUT, r=0, merge_weights=False, 
                   information=information, dropout_coef=dropout_coef)
        ])
        self.pool = nn.AdaptiveMaxPool1d(output_size=1)

    def compute_grad(self):
        grad_list = []
        if hasattr(self.backbone, 'compute_grad'):
            grad_list.extend(self.backbone.compute_grad())
        for layer in self.classifier:
            if layer.r > 0:
                grad_list.extend([layer.estimate_grad()])
        return grad_list

    def merge_net(self):
        self.backbone.merge_net()
        for layer in self.classifier:
            if layer.r > 0:
                layer.merge()

    def freeze_A_grad(self):
        self.backbone.freeze_A_grad()
        for layer in self.classifier:
            if hasattr(layer, 'lora_A'):
                layer.lora_A.requires_grad = False

    def network_rank_state_reset(self):
        self.backbone.network_rank_state_reset()

    def feature_extraction(self, x):
        return self.backbone.feature_extraction(x) 
        
    def forward(self, x):
        x = self.feature_extraction(x)
        out = self.pool(x).squeeze(2)
        for layer in self.classifier:
            out = layer(out)
        return out