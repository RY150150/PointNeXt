import torch
import torch.nn as nn
from .attention_modules import GeometryPriorEncoder, HeightGeometryAttention, BoundaryAuxiliaryHead


class SimplePointSeg(nn.Module):
    def __init__(self, in_channels=3, width=128, num_classes=6):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(in_channels, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
                                 nn.Conv1d(64, width, 1), nn.BatchNorm1d(width), nn.ReLU())
        self.cls = nn.Conv1d(width, num_classes, 1)
        self.width = width

    def forward_features(self, x):
        return self.enc(x)

    def forward(self, x):
        return self.cls(self.forward_features(x))


class GeoBucketNet(nn.Module):
    def __init__(self, num_classes=6, in_channels=3, use_geometry_features=True, use_hga=True,
                 use_boundary_head=True, boundary_loss_weight=0.5):
        super().__init__()
        self.backbone = SimplePointSeg(in_channels=in_channels, num_classes=num_classes)
        self.geo_encoder = GeometryPriorEncoder()
        self.use_geometry_features = use_geometry_features
        self.use_hga = use_hga
        self.use_boundary_head = use_boundary_head
        self.boundary_loss_weight = boundary_loss_weight
        self.hga = HeightGeometryAttention(self.backbone.width, geo_dim=6 if use_geometry_features else 3)
        self.boundary_head = BoundaryAuxiliaryHead(self.backbone.width) if use_boundary_head else None
        self.cls = nn.Conv1d(self.backbone.width, num_classes, 1)

    def forward(self, points, features=None):
        x = points.transpose(1, 2)
        if features is not None and features.numel() > 0:
            x = torch.cat([x, features.transpose(1, 2)], dim=1)
        feat = self.backbone.forward_features(x)
        if self.use_hga:
            geo = self.geo_encoder(points, features if self.use_geometry_features else None)
            feat = self.hga(feat, geo)
        seg_logits = self.cls(feat)
        out = {'seg_logits': seg_logits}
        if self.use_boundary_head and self.boundary_head is not None:
            out['boundary_logits'] = self.boundary_head(feat)
        return out
