import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from utils.helpers import replace_submodules

# All ViT-based backbone names (for use in MultiImageObsEncoder routing)
VIT_BACKBONES = {
    # DINOv2
    'dinov2_vit_small', 'dinov2_vit_base',
    'dinov2_vit_small_reg', 'dinov2_vit_base_reg',
    # SigLIP
    'siglip_vit_base_patch16',
    'siglip_vit_so400m_patch14',
    'siglip_vit_large_patch16',
    # SigLIP2 (NaFlexViT)
    'siglip2_vit_base_patch16',
    'siglip2_vit_so400m_patch16',
}

# Map our short names → timm model IDs
_TIMM_MODEL_MAP = {
    # DINOv2
    'dinov2_vit_small':     'vit_small_patch14_dinov2',
    'dinov2_vit_base':      'vit_base_patch14_dinov2',
    'dinov2_vit_small_reg': 'vit_small_patch14_reg4_dinov2',
    'dinov2_vit_base_reg':  'vit_base_patch14_reg4_dinov2',
    # SigLIP (gap = global average pooling variant, good for single-vector output)
    'siglip_vit_base_patch16':   'vit_base_patch16_siglip_gap_256',
    'siglip_vit_so400m_patch14': 'vit_so400m_patch14_siglip_gap_224',
    'siglip_vit_large_patch16':  'vit_large_patch16_siglip_gap_256',
    # SigLIP2 (NaFlexViT)
    'siglip2_vit_base_patch16':   'naflexvit_base_patch16_siglip',
    'siglip2_vit_so400m_patch16': 'naflexvit_so400m_patch16_siglip',
}

# Backbone embed dims
_VIT_EMBED_DIMS = {
    'dinov2_vit_small': 384, 'dinov2_vit_base': 768,
    'dinov2_vit_small_reg': 384, 'dinov2_vit_base_reg': 768,
    'siglip_vit_base_patch16': 768,
    'siglip_vit_so400m_patch14': 1152,
    'siglip_vit_large_patch16': 1024,
    'siglip2_vit_base_patch16': 768,
    'siglip2_vit_so400m_patch16': 1152,
}

# Patch sizes for computing valid crop dimensions
_VIT_PATCH_SIZES = {
    'dinov2_vit_small': 14, 'dinov2_vit_base': 14,
    'dinov2_vit_small_reg': 14, 'dinov2_vit_base_reg': 14,
    'siglip_vit_base_patch16': 16,
    'siglip_vit_so400m_patch14': 14,
    'siglip_vit_large_patch16': 16,
    'siglip2_vit_base_patch16': 16,
    'siglip2_vit_so400m_patch16': 16,
}


class CropRandomizer(nn.Module):
    """Random crop during training, center crop during eval."""

    def __init__(self, input_shape, crop_height, crop_width):
        super().__init__()
        assert len(input_shape) == 3  # (C, H, W)
        self.input_shape = input_shape
        self.crop_height = crop_height
        self.crop_width = crop_width

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        if self.training:
            # Random crop per batch element
            top = torch.randint(0, H - self.crop_height + 1, (B,))
            left = torch.randint(0, W - self.crop_width + 1, (B,))
            crops = []
            for i in range(B):
                crops.append(x[i, :,
                             top[i]:top[i] + self.crop_height,
                             left[i]:left[i] + self.crop_width])
            return torch.stack(crops, dim=0)
        else:
            # Center crop
            top = (H - self.crop_height) // 2
            left = (W - self.crop_width) // 2
            return x[:, :,
                     top:top + self.crop_height,
                     left:left + self.crop_width]


class ViTEncoder(nn.Module):
    """Single-image encoder using a pre-trained ViT backbone (DINOv2, SigLIP, SigLIP2).

    The backbone is frozen by default. A learned projection maps the
    backbone's embedding to the desired output dimension. FiLM conditioning
    is applied on the projection MLP.
    """

    def __init__(self, input_shape, crop_shape=None, out_dim=64,
                 vision_backbone='dinov2_vit_small', film_dim=0,
                 freeze_backbone=True, pretrained=True):
        super().__init__()
        assert len(input_shape) == 3  # (C, H, W)
        assert vision_backbone in _TIMM_MODEL_MAP, \
            f"Unknown ViT backbone: {vision_backbone}. Choose from {list(_TIMM_MODEL_MAP)}"

        import timm

        timm_name = _TIMM_MODEL_MAP[vision_backbone]
        self.backbone = timm.create_model(
            timm_name, pretrained=pretrained,
            num_classes=0, dynamic_img_size=True)
        self.embed_dim = _VIT_EMBED_DIMS[vision_backbone]
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Learned projection: embed_dim → out_dim
        # Two-layer MLP with GELU for expressiveness on top of frozen features
        self.projection = nn.Sequential(
            nn.Linear(self.embed_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

        # Crop randomizer — adjust crop shape to be divisible by patch size
        patch_size = _VIT_PATCH_SIZES[vision_backbone]
        self.crop_randomizer = None
        if crop_shape is not None:
            crop_h = (crop_shape[0] // patch_size) * patch_size
            crop_w = (crop_shape[1] // patch_size) * patch_size
            if crop_h < patch_size:
                crop_h = patch_size
            if crop_w < patch_size:
                crop_w = patch_size
            self.crop_randomizer = CropRandomizer(
                input_shape, crop_h, crop_w)
            self._crop_shape = (crop_h, crop_w)
        else:
            self._crop_shape = None

        self._patch_size = patch_size
        self._input_shape = input_shape

        # FiLM conditioning on the projection output
        self.film_dim = film_dim
        self.film_generator = None
        if film_dim > 0:
            # scale + bias for the final out_dim features
            self.film_generator = nn.Linear(film_dim, out_dim * 2)
            # Zero-init so FiLM starts as identity: x * (1+0) + 0 = x
            nn.init.zeros_(self.film_generator.weight)
            nn.init.zeros_(self.film_generator.bias)

        # Use the model's own normalization stats (e.g. ImageNet for DINOv2,
        # [0.5,0.5,0.5] for SigLIP/SigLIP2)
        from timm.data import resolve_data_config
        data_cfg = resolve_data_config(self.backbone.pretrained_cfg)
        self.register_buffer('_img_mean',
                             torch.tensor(data_cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('_img_std',
                             torch.tensor(data_cfg['std']).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        # Keep backbone frozen in eval mode even when policy is training
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x, film_cond=None):
        # x: (B, C, H, W) in [-1, 1] (already normalized by dataset normalizer)
        if self.crop_randomizer is not None:
            x = self.crop_randomizer(x)
        else:
            # Ensure input is divisible by patch size via center crop
            _, _, H, W = x.shape
            ps = self._patch_size
            new_h = (H // ps) * ps
            new_w = (W // ps) * ps
            if new_h != H or new_w != W:
                top = (H - new_h) // 2
                left = (W - new_w) // 2
                x = x[:, :, top:top + new_h, left:left + new_w]

        # Undo dataset normalizer ([-1,1] -> [0,1]) then apply backbone stats
        x = (x + 1.0) / 2.0
        x = (x - self._img_mean) / self._img_std

        # Extract features
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(x)  # (B, embed_dim)
        else:
            features = self.backbone(x)

        # Project with optional FiLM
        out = self.projection(features)
        if film_cond is not None and self.film_generator is not None:
            sb = self.film_generator(film_cond)
            scale, bias = sb.chunk(2, dim=-1)
            out = out * (1 + scale) + bias

        return out


class ResNetEncoder(nn.Module):
    """Single-image encoder using ResNet with GroupNorm."""

    # Backbone output dimensions before fc layer
    BACKBONE_OUT_DIMS = {
        'resnet18': 512,
        'resnet34': 512,
        'resnet50': 2048,
    }

    # Per-stage output channel dimensions
    STAGE_DIMS = {
        'resnet18': [64, 128, 256, 512],
        'resnet34': [64, 128, 256, 512],
        'resnet50': [256, 512, 1024, 2048],
    }

    def __init__(self, input_shape, crop_shape=None, out_dim=64,
                 use_group_norm=True, vision_backbone='resnet18',
                 film_dim=0):
        super().__init__()
        assert len(input_shape) == 3  # (C, H, W)
        assert vision_backbone in self.BACKBONE_OUT_DIMS, \
            f"Unknown backbone: {vision_backbone}. Choose from {list(self.BACKBONE_OUT_DIMS)}"

        backbone_fn = getattr(torchvision.models, vision_backbone)
        resnet = backbone_fn(weights=None)
        resnet.fc = nn.Identity()

        if use_group_norm:
            resnet = replace_submodules(
                root_module=resnet,
                predicate=lambda m: isinstance(m, nn.BatchNorm2d),
                func=lambda m: nn.GroupNorm(
                    num_groups=m.num_features // 16,
                    num_channels=m.num_features)
            )

        self.backbone = resnet
        backbone_out_dim = self.BACKBONE_OUT_DIMS[vision_backbone]
        self.projection = nn.Linear(backbone_out_dim, out_dim) \
            if out_dim != backbone_out_dim else nn.Identity()

        self.crop_randomizer = None
        if crop_shape is not None:
            self.crop_randomizer = CropRandomizer(
                input_shape, crop_shape[0], crop_shape[1])

        # FiLM conditioning: language embedding modulates features
        # after each ResNet stage via learned scale + bias.
        self.film_dim = film_dim
        self.film_generators = None
        if film_dim > 0:
            stage_dims = self.STAGE_DIMS[vision_backbone]
            self.film_generators = nn.ModuleList([
                nn.Linear(film_dim, dim * 2)
                for dim in stage_dims
            ])
            # Zero-init so FiLM starts as identity: x * (1+0) + 0 = x
            for gen in self.film_generators:
                nn.init.zeros_(gen.weight)
                nn.init.zeros_(gen.bias)

    def forward(self, x, film_cond=None):
        # x: (B, C, H, W) in [0, 1]
        # film_cond: optional (B, film_dim) language embedding for FiLM
        if self.crop_randomizer is not None:
            x = self.crop_randomizer(x)

        if film_cond is not None and self.film_generators is not None:
            # Manual forward through ResNet stages with FiLM
            bb = self.backbone
            x = bb.conv1(x)
            x = bb.bn1(x)
            x = bb.relu(x)
            x = bb.maxpool(x)
            for layer, film_gen in zip(
                [bb.layer1, bb.layer2, bb.layer3, bb.layer4],
                self.film_generators
            ):
                x = layer(x)
                sb = film_gen(film_cond)
                scale, bias = sb.chunk(2, dim=-1)
                x = x * (1 + scale[..., None, None]) + bias[..., None, None]
            x = bb.avgpool(x)
            features = torch.flatten(x, 1)
        else:
            features = self.backbone(x)  # (B, backbone_out_dim)

        return self.projection(features)  # (B, out_dim)


class MultiImageObsEncoder(nn.Module):
    """Encodes multiple image obs + low-dim obs into a single feature vector."""

    def __init__(self, shape_meta, img_crop_shape=(76, 76),
                 img_encoder_out_dim=64, use_group_norm=True,
                 vision_backbone='resnet18', film_dim=0,
                 freeze_backbone=True, pretrained=True):
        super().__init__()

        self.rgb_keys = sorted([
            k for k, v in shape_meta['obs'].items()
            if v.get('type', 'low_dim') == 'rgb'
        ])
        self.low_dim_keys = sorted([
            k for k, v in shape_meta['obs'].items()
            if v.get('type', 'low_dim') == 'low_dim'
        ])

        use_vit = vision_backbone in VIT_BACKBONES

        # Create one encoder per RGB key
        self.rgb_encoders = nn.ModuleDict()
        for key in self.rgb_keys:
            shape = tuple(shape_meta['obs'][key]['shape'])
            if use_vit:
                self.rgb_encoders[key.replace('.', '_')] = ViTEncoder(
                    input_shape=shape,
                    crop_shape=img_crop_shape,
                    out_dim=img_encoder_out_dim,
                    vision_backbone=vision_backbone,
                    film_dim=film_dim,
                    freeze_backbone=freeze_backbone,
                    pretrained=pretrained,
                )
            else:
                self.rgb_encoders[key.replace('.', '_')] = ResNetEncoder(
                    input_shape=shape,
                    crop_shape=img_crop_shape,
                    out_dim=img_encoder_out_dim,
                    use_group_norm=use_group_norm,
                    vision_backbone=vision_backbone,
                    film_dim=film_dim,
                )

        self.key_shape_map = {
            k: tuple(v['shape']) for k, v in shape_meta['obs'].items()
        }
        self._rgb_key_map = {
            k: k.replace('.', '_') for k in self.rgb_keys
        }

        # Compute output dim
        total_dim = len(self.rgb_keys) * img_encoder_out_dim
        for key in self.low_dim_keys:
            total_dim += int(shape_meta['obs'][key]['shape'][0])
        self._output_dim = total_dim

    def forward(self, obs_dict, film_cond=None):
        # obs_dict: {key: (B, *shape)}
        # film_cond: optional (B, film_dim) language embedding for FiLM
        features = []
        for key in self.rgb_keys:
            enc_key = self._rgb_key_map[key]
            features.append(self.rgb_encoders[enc_key](
                obs_dict[key], film_cond=film_cond))
        for key in self.low_dim_keys:
            features.append(obs_dict[key])
        return torch.cat(features, dim=-1)

    def output_shape(self):
        return (self._output_dim,)
