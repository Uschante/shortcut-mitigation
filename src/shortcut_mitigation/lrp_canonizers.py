"""
Rewrites parts of the model into a form where Zennit can propagate relevance correctly.
"""

import torch
from zennit.canonizers import AttributeCanonizer, CompositeCanonizer, SequentialMergeBatchNorm
from zennit.layer import Sum
from timm.models.resnet import Bottleneck as ResNetBottleneckTimm
from typing import Optional, Dict

class ResNetBottleneckCanonizer(AttributeCanonizer):
    """
    Canonizer specifically for bottlenecks of timm's ResNet50
    """

    def __init__(self):
        super().__init__(self._attribute_map)
    
    @classmethod
    def _attribute_map(
        cls,
        name: str,
        module: torch.nn.Module
    ) -> Optional[Dict]:
        if not isinstance(module, ResNetBottleneckTimm):
            return None
        
        attributes = {
            "forward": cls.forward.__get__(module),
            "canonizer_sum": Sum(),
        }

        return attributes
        
    @staticmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.drop_block(x)
        x = self.act2(x)
        x = self.aa(x)

        x = self.conv3(x)
        x = self.bn3(x)

        if self.se is not None:
            x = self.se(x)

        if self.drop_path is not None:
            x = self.drop_path(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        x = torch.stack([shortcut, x], dim=-1)
        x = self.canonizer_sum(x)
        x = self.act3(x)

        return x
    
class ResNetCanonizer(CompositeCanonizer):
    """
    Canonizer for timm's ResNet50.
    This applies SequentialMergeBatchNorm as well as add a Sum module to the Bottleneck modules 
    and overload their forward method to use the Sum module instead of simply adding two tensors, such that forward and backward hooks may be applied
    """

    def __init__(self):
        super().__init__((
            SequentialMergeBatchNorm(),
            ResNetBottleneckCanonizer(),
        ))