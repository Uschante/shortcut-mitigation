"""
Creates timm architecture

-> configure classifier
-> optionally load trained weights
-> add four identity inspection layers
-> make the forward pass execute those layers
-> return CRP-ready model
"""

import timm
import torch
from timm.models import checkpoint_seq
from shortcut_mitigation.helper import InspectionLayer


def get_resnet50(
    model_name: str,
    ckpt_path: str,
    pretrained: bool= False,
    num_classes: int | None = None
) -> torch.nn.Module:
    
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes
    )
    
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    checkpoint = {
        key.removeprefix("module."): value
        for key, value in checkpoint.items()
    }

    model.load_state_dict(checkpoint, strict=True)
    
    model.block_0 = InspectionLayer()
    model.block_1 = InspectionLayer()
    model.block_2 = InspectionLayer()
    model.block_3 = InspectionLayer()

    model.forward_features = forward_features_.__get__(model)
    return model

def forward_features_(self, x: torch.Tensor) -> torch.Tensor:

    if self.grad_checkpointing:
        raise RuntimeError(
            "Gradient checkpointing must be disabled for CRP because "
            "the checkpointed forward path bypasses the inspection layers."
        )
    
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.act1(x)
    x = self.maxpool(x)

    x = self.layer1(x)
    x = self.block_0(x)
    x = self.layer2(x)
    x = self.block_1(x)
    x = self.layer3(x)
    x = self.block_2(x)
    x = self.layer4(x)
    x = self.block_3(x)
    
    return x