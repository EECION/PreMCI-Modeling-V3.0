#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np
from typing import Dict, Tuple, Optional, Any


class FourierAugmentation(nn.Module):
    
    def __init__(self, tau: float = 0.4):
        super().__init__()
        self.tau = tau
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fft_x1 = torch.fft.fft2(x1, dim=(-2, -1))
        fft_x2 = torch.fft.fft2(x2, dim=(-2, -1))
        
        amp_x1, phase_x1 = torch.abs(fft_x1), torch.angle(fft_x1)
        amp_x2, phase_x2 = torch.abs(fft_x2), torch.angle(fft_x2)
        
        enhanced_amp_x1 = (1 - self.tau) * amp_x1 + self.tau * amp_x2
        enhanced_amp_x2 = (1 - self.tau) * amp_x2 + self.tau * amp_x1
        
        enhanced_fft_x1 = enhanced_amp_x1 * torch.exp(1j * phase_x1)
        enhanced_fft_x2 = enhanced_amp_x2 * torch.exp(1j * phase_x2)
        
        enhanced_x1 = torch.fft.ifft2(enhanced_fft_x1, dim=(-2, -1)).real
        enhanced_x2 = torch.fft.ifft2(enhanced_fft_x2, dim=(-2, -1)).real
        
        return enhanced_x1, enhanced_x2


class BackboneNetwork(nn.Module):
    
    def __init__(self, backbone: str = 'ResNet50-512', num_classes: int = 8):
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes
        
        if backbone == 'ResNet50-512':
            self.feature_dim = 512
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.fc = nn.Linear(2048, 512)

        elif backbone == 'ResNet50-64':
            self.feature_dim = 64
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.fc = nn.Linear(2048, 64)
            
        elif backbone == 'ViT-B-768':
            self.feature_dim = 768
            self.backbone = nn.Sequential(
                nn.AdaptiveAvgPool2d((14, 14)),
                nn.Flatten(),
                nn.Linear(14*14*3, 1024),
                nn.ReLU(),
                nn.Linear(1024, 768)
            )
            self.fc = nn.Identity()
            
        elif backbone == 'Swin-T-768':
            self.feature_dim = 768
            self.backbone = nn.Sequential(
                nn.AdaptiveAvgPool2d((7, 7)),
                nn.Flatten(),
                nn.Linear(7*7*3, 1024),
                nn.ReLU(),
                nn.Linear(1024, 768)
            )
            self.fc = nn.Identity()
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if len(features.shape) > 2:
            features = features.view(features.size(0), -1)
        features = self.fc(features)
        
        features = F.normalize(features, p=2, dim=1)
        
        return features


class MARLModule(nn.Module):
    
    def __init__(self, feature_dim: int, num_classes: int, gamma: float = 256.0):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.gamma = gamma
        
        self.sketch_proxies = nn.Parameter(torch.randn(num_classes, feature_dim))
        self.natural_proxies = nn.Parameter(torch.randn(num_classes, feature_dim))
        self.hybrid_proxies = nn.Parameter(torch.randn(num_classes, feature_dim))

        nn.init.xavier_uniform_(self.sketch_proxies, gain=0.5)
        nn.init.xavier_uniform_(self.natural_proxies, gain=0.5)
        nn.init.xavier_uniform_(self.hybrid_proxies, gain=0.5)
    
    def forward(self, sketch_features, natural_features, targets=None):
         batch_size = sketch_features.size(0)
         device = sketch_features.device
         
         if targets is None:
             return {
                 'loss_unified_metric': torch.tensor(0.0, device=device),
                 'loss_intra_modal': torch.tensor(0.0, device=device),
                 'loss_cross_modal': torch.tensor(0.0, device=device),
                 'loss_hybrid': torch.tensor(0.0, device=device),
                 'loss_single_modal': torch.tensor(0.0, device=device)
             }
         
         combined_features = (sketch_features + natural_features) / 2
         loss_unified_metric = self.compute_unified_metric_loss(
             combined_features, self.hybrid_proxies, targets
         )
         
         loss_intra_modal = self.compute_in_modal_loss(
             sketch_features, natural_features, targets
         )
         
         loss_cross_m1, loss_cross_m2 = self.compute_cross_modal_loss(
             sketch_features, natural_features, targets
         )
         loss_cross_modal = loss_cross_m1 + loss_cross_m2
         
         loss_hybrid = self.compute_hybrid_loss(
             sketch_features, natural_features, targets
         )
         
         loss_single_m1, loss_single_m2 = self.compute_single_modal_loss(
             sketch_features, natural_features, targets
         )
         loss_single_modal = loss_single_m1 + loss_single_m2
         
         return {
             'loss_unified_metric': loss_unified_metric,
             'loss_intra_modal': loss_intra_modal,
             'loss_cross_modal': loss_cross_modal,
             'loss_hybrid': loss_hybrid,
             'loss_single_modal': loss_single_modal
         }
        
    def compute_unified_metric_loss(self, features: torch.Tensor, proxies: torch.Tensor, 
                                   labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.size(0)
        
        features = F.normalize(features, p=2, dim=1)
        proxies = F.normalize(proxies, p=2, dim=1)
        
        similarities = torch.matmul(features, proxies.t())
        
        total_loss = 0.0
        valid_samples = 0
        
        for i in range(batch_size):
            anchor_label = labels[i]
            anchor_similarities = similarities[i]
            
            positive_sim = anchor_similarities[anchor_label]
            
            negative_mask = torch.arange(self.num_classes, device=device) != anchor_label
            negative_sims = anchor_similarities[negative_mask]
            
            if len(negative_sims) == 0:
                continue
            
            k = min(5, len(negative_sims))
            hard_negative_sims, _ = torch.topk(negative_sims, k, largest=True)
            
            gamma_scaled_positive = self.gamma * positive_sim
            gamma_scaled_negatives = self.gamma * hard_negative_sims

            max_scaled = torch.max(gamma_scaled_positive, gamma_scaled_negatives.max())
            exp_positive = torch.exp(gamma_scaled_positive - max_scaled)
            exp_negatives = torch.exp(gamma_scaled_negatives - max_scaled)

            numerator = exp_positive
            denominator = exp_positive + exp_negatives.sum()

            sample_loss = -(torch.log(exp_positive + 1e-8) - torch.log(denominator + 1e-8))
            total_loss += sample_loss
            valid_samples += 1
        
        if valid_samples == 0:
            return torch.tensor(0.0, device=device)
        
        return total_loss / valid_samples
    
    def compute_in_modal_loss(self, sketch_features: torch.Tensor, natural_features: torch.Tensor,
                             labels: torch.Tensor) -> torch.Tensor:
        unique_labels = torch.unique(labels)
        for label in unique_labels:
            mask = labels == label
            if mask.sum() > 0:
                sketch_avg = sketch_features[mask].mean(dim=0)
                natural_avg = natural_features[mask].mean(dim=0)
                self.sketch_proxies.data[label] = F.normalize(sketch_avg, p=2, dim=0)
                self.natural_proxies.data[label] = F.normalize(natural_avg, p=2, dim=0)
                
                hybrid_proxy = (self.sketch_proxies.data[label] + self.natural_proxies.data[label]) / 2
                self.hybrid_proxies.data[label] = F.normalize(hybrid_proxy, p=2, dim=0)
        
        sketch_loss = self.compute_unified_metric_loss(sketch_features, self.hybrid_proxies, labels)
        natural_loss = self.compute_unified_metric_loss(natural_features, self.hybrid_proxies, labels)
        
        return (sketch_loss + natural_loss) / 2
    
    def compute_cross_modal_loss(self, sketch_features: torch.Tensor, natural_features: torch.Tensor,
                                labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        unique_labels = torch.unique(labels)
        for label in unique_labels:
            mask = labels == label
            if mask.sum() > 0:
                sketch_avg = sketch_features[mask].mean(dim=0)
                natural_avg = natural_features[mask].mean(dim=0)
                self.sketch_proxies.data[label] = F.normalize(sketch_avg, p=2, dim=0)
                self.natural_proxies.data[label] = F.normalize(natural_avg, p=2, dim=0)
        
        cross_m1_loss = self.compute_unified_metric_loss(natural_features, self.sketch_proxies, labels)
        cross_m2_loss = self.compute_unified_metric_loss(sketch_features, self.natural_proxies, labels)
        
        return cross_m1_loss, cross_m2_loss
    
    def compute_single_modal_loss(self, sketch_features: torch.Tensor, natural_features: torch.Tensor,
                                   labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        single_m1_loss = self.compute_unified_metric_loss(sketch_features, self.sketch_proxies, labels)
        single_m2_loss = self.compute_unified_metric_loss(natural_features, self.natural_proxies, labels)
        
        return single_m1_loss, single_m2_loss
    
    def compute_hybrid_loss(self, sketch_features: torch.Tensor, natural_features: torch.Tensor,
                           labels: torch.Tensor) -> torch.Tensor:
        combined_features = (sketch_features + natural_features) / 2
        hybrid_loss = self.compute_unified_metric_loss(combined_features, self.hybrid_proxies, labels)
        
        return hybrid_loss


class CGIEModule(nn.Module):
    
    def __init__(self, feature_dim: int, gamma: float = 256.0):
        super().__init__()
        self.feature_dim = feature_dim
        self.gamma = gamma
    
    def forward(self, original_sketch_features, enhanced_sketch_features, 
                original_natural_features, enhanced_natural_features, targets=None):
        if targets is None:
            device = original_sketch_features.device
            return {
                'loss_causal_sketch': torch.tensor(0.0, device=device),
                'loss_causal_natural': torch.tensor(0.0, device=device)
            }
        
        loss_causal_sketch = self.compute_causal_loss(
            original_sketch_features, enhanced_sketch_features, modality='sketch'
        )
        loss_causal_natural = self.compute_causal_loss(
            original_natural_features, enhanced_natural_features, modality='natural'
        )
        
        return {
            'loss_causal_sketch': loss_causal_sketch,
            'loss_causal_natural': loss_causal_natural
        }
    
    def l2_normalize(self, features: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(features, p=2, dim=1)
        
        return normalized
    
    def compute_causal_loss(self, original_features: torch.Tensor, enhanced_features: torch.Tensor, 
                           modality: str) -> torch.Tensor:
        device = original_features.device
        N, D = original_features.shape
        
        if N <= 1 or D <= 1:
            return torch.tensor(0.0, device=device)
        
        orig_mean = original_features.mean(dim=0, keepdim=True)
        orig_std = original_features.std(dim=0, keepdim=True) + 1e-8
        orig_zscore = (original_features - orig_mean) / orig_std
        
        enh_mean = enhanced_features.mean(dim=0, keepdim=True)
        enh_std = enhanced_features.std(dim=0, keepdim=True) + 1e-8
        enh_zscore = (enhanced_features - enh_mean) / enh_std
        
        orig_norm = self.l2_normalize(orig_zscore)
        enh_norm = self.l2_normalize(enh_zscore)
        
        total_loss = 0.0
        valid_dims = 0
        
        for j in range(D):
            v_j = orig_norm[:, j]
            tilde_v_j = enh_norm[:, j]
            
            c_jj = F.cosine_similarity(v_j.unsqueeze(0), tilde_v_j.unsqueeze(0), dim=1).squeeze()
            
            negative_sims = []
            for l in range(D):
                if l != j:
                    tilde_v_l = enh_norm[:, l]
                    c_jl = F.cosine_similarity(v_j.unsqueeze(0), tilde_v_l.unsqueeze(0), dim=1).squeeze()
                    negative_sims.append(c_jl)
            
            if len(negative_sims) == 0:
                continue
            
            gamma_scaled_positive = self.gamma * c_jj
            gamma_scaled_negatives = torch.stack([self.gamma * sim for sim in negative_sims])

            max_scaled = torch.maximum(gamma_scaled_positive, gamma_scaled_negatives.max())
            exp_positive = torch.exp(gamma_scaled_positive - max_scaled)
            exp_negatives = torch.exp(gamma_scaled_negatives - max_scaled)

            numerator = exp_positive
            denominator = exp_positive + exp_negatives.sum()

            dim_loss = -(torch.log(numerator + 1e-8) - torch.log(denominator + 1e-8))
            total_loss += dim_loss
            valid_dims += 1
        
        if valid_dims == 0:
            return torch.tensor(0.0, device=device)
        
        return total_loss / valid_dims


class CIRLModel(nn.Module):

    def __init__(self, backbone: str = 'ResNet50-512', num_classes: int = 8,
                 lambda_in: float = 1.0, lambda_cross: float = 1.0,
                 lambda_hybrid: float = 1.0, lambda_single: float = 1.0,
                 lambda_causal: float = 1.0, gamma: float = 256.0, tau: float = 0.4):
        super().__init__()

        self.backbone_name = backbone
        self.num_classes = num_classes
        self.feature_dim = 512 if 'ResNet50-512' in backbone else 64 if 'ResNet50-64' in backbone else 768

        self.gamma = gamma
        self.tau = tau

        self.lambda_weights = {
            'in': lambda_in,
            'cross_m1': lambda_cross,
            'cross_m2': lambda_cross,
            'hybrid': lambda_hybrid,
            'single_m1': lambda_single,
            'single_m2': lambda_single,
            'causal_m1': lambda_causal,
            'causal_m2': lambda_causal
        }
        
        self.fourier_aug = FourierAugmentation(tau=self.tau)
        
        self.backbone_shared = BackboneNetwork(self.backbone_name, self.num_classes)

        self.backbone_sketch = self.backbone_shared
        self.backbone_natural = self.backbone_shared
        self.backbone_enh_sketch = self.backbone_shared
        self.backbone_enh_natural = self.backbone_shared
        
        self.feature_dim = self.backbone_sketch.feature_dim
        
        self.marl = MARLModule(self.feature_dim, self.num_classes, self.gamma)
        self.cgie = CGIEModule(self.feature_dim, self.gamma)
        
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

        nn.init.xavier_uniform_(self.classifier.weight, gain=0.5)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, data_dict: Dict[str, torch.Tensor], 
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        structure_images = data_dict.get('structure', data_dict.get('sketch'))
        dynamics_images = data_dict.get('dynamics', data_dict.get('natural'))
        batch_size = structure_images.size(0)

        enhanced_sketch, enhanced_natural = self.fourier_aug(structure_images, dynamics_images)

        orig_sketch_features = self.backbone_sketch(structure_images)
        orig_natural_features = self.backbone_natural(dynamics_images)
        enh_sketch_features = self.backbone_enh_sketch(enhanced_sketch)
        enh_natural_features = self.backbone_enh_natural(enhanced_natural)
        
        logits = self.classifier(orig_sketch_features)
        
        results = {
            'features': orig_sketch_features,
            'logits': logits,
            'orig_sketch_features': orig_sketch_features,
            'orig_natural_features': orig_natural_features,
            'enh_sketch_features': enh_sketch_features,
            'enh_natural_features': enh_natural_features
        }
        
        if labels is not None:
            losses = self.compute_losses(
                orig_sketch_features, orig_natural_features,
                enh_sketch_features, enh_natural_features,
                labels
            )
            results.update(losses)
        
        return results
    
    def compute_losses(self, orig_sketch_features: torch.Tensor, orig_natural_features: torch.Tensor,
                      enh_sketch_features: torch.Tensor, enh_natural_features: torch.Tensor,
                      labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        device = orig_sketch_features.device

        loss_in = self.marl.compute_in_modal_loss(orig_sketch_features, orig_natural_features, labels)

        loss_cross_m1, loss_cross_m2 = self.marl.compute_cross_modal_loss(
            orig_sketch_features, orig_natural_features, labels
        )

        loss_single_m1, loss_single_m2 = self.marl.compute_single_modal_loss(
            orig_sketch_features, orig_natural_features, labels
        )

        loss_hybrid = self.marl.compute_hybrid_loss(orig_sketch_features, orig_natural_features, labels)

        loss_causal_m1 = self.cgie.compute_causal_loss(
            orig_sketch_features, enh_sketch_features, 'sketch'
        )

        loss_causal_m2 = self.cgie.compute_causal_loss(
            orig_natural_features, enh_natural_features, 'natural'
        )

        total_loss = (
            self.lambda_weights['in'] * loss_in +
            self.lambda_weights['cross_m1'] * loss_cross_m1 +
            self.lambda_weights['cross_m2'] * loss_cross_m2 +
            self.lambda_weights['hybrid'] * loss_hybrid +
            self.lambda_weights['single_m1'] * loss_single_m1 +
            self.lambda_weights['single_m2'] * loss_single_m2 +
            self.lambda_weights['causal_m1'] * loss_causal_m1 +
            self.lambda_weights['causal_m2'] * loss_causal_m2
        )

        return {
            'total_loss': total_loss,
            'loss_in': loss_in,
            'loss_cross_m1': loss_cross_m1,
            'loss_cross_m2': loss_cross_m2,
            'loss_hybrid': loss_hybrid,
            'loss_single_m1': loss_single_m1,
            'loss_single_m2': loss_single_m2,
            'loss_causal_m1': loss_causal_m1,
            'loss_causal_m2': loss_causal_m2
        }
    
    def get_config(self) -> Dict[str, Any]:
        return {
            'backbone': self.backbone_name,
            'num_classes': self.num_classes,
            'feature_dim': self.feature_dim,
            'lambda_weights': self.lambda_weights,
            'tau': self.tau,
            'gamma': self.gamma
        }