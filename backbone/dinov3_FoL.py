import torch
import torch.nn as nn
import importlib
import sys
from pathlib import Path


DINOV3_ARCHS = {
    "dinov3_vits16": 384,
    "dinov3_vitb16": 768,
    "dinov3_vitl16": 1024,
}

DINOV3_DEFAULT_WEIGHTS = {
    "dinov3_vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


def resolve_local_path(path, project_root):
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()

    candidates = [project_root / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_local_dinov3_backbone(repo_path, model_name, weights_path):
    repo_path = str(repo_path)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    backbones = importlib.import_module("dinov3.hub.backbones")
    model_fn = getattr(backbones, model_name)
    return model_fn(weights=str(weights_path))


class DINOv3(nn.Module):
    """
    DINOv3 backbone wrapper for FoL.

    The returned tuple matches the existing DINOv2 wrapper:
        f: patch feature map [B, C, H // patch_size, W // patch_size]
        t: CLS token [B, C]
        att_cls_to_patches_mean: CLS-to-patch attention mask [B, num_patches]
    """

    def __init__(
        self,
        model_name="dinov3_vitl16",
        num_trainable_blocks=4,
        norm_layer=False,
        return_token=False,
        dinov3_repo_path=None,
        dinov3_weights_path=None,
    ):
        super().__init__()

        assert model_name in DINOV3_ARCHS.keys(), f"Unknown model name {model_name}"
        project_root = Path(__file__).resolve().parents[1]
        if dinov3_repo_path is None:
            dinov3_repo_path = project_root / "dinov3-main"
        if dinov3_weights_path is None:
            weights_name = DINOV3_DEFAULT_WEIGHTS.get(model_name)
            if weights_name is None:
                raise ValueError(f"No default DINOv3 weights configured for {model_name}")
            dinov3_weights_path = project_root / "dinov3-main" / "dinov3" / "weight" / weights_name

        dinov3_repo_path = resolve_local_path(dinov3_repo_path, project_root)
        dinov3_weights_path = resolve_local_path(dinov3_weights_path, project_root)
        if not dinov3_repo_path.exists():
            raise FileNotFoundError(f"DINOv3 repo path does not exist: {dinov3_repo_path}")
        if not dinov3_weights_path.exists():
            raise FileNotFoundError(f"DINOv3 weights path does not exist: {dinov3_weights_path}")

        self.model = load_local_dinov3_backbone(dinov3_repo_path, model_name, dinov3_weights_path)
        self.num_channels = DINOV3_ARCHS[model_name]
        self.num_trainable_blocks = num_trainable_blocks
        self.norm_layer = norm_layer
        self.return_token = return_token
        self.patch_size = getattr(self.model, "patch_size", 16)
        self.num_extra_tokens = 1 + getattr(self.model, "n_storage_tokens", 0)

    def _make_rope(self, grid_h, grid_w):
        if getattr(self.model, "rope_embed", None) is None:
            return None
        return self.model.rope_embed(H=grid_h, W=grid_w)

    def _apply_norm(self, x):
        if not self.norm_layer:
            return x

        if getattr(self.model, "untie_cls_and_patch_norms", False):
            x_norm_cls_reg = self.model.cls_norm(x[:, : self.num_extra_tokens])
            x_norm_patch = self.model.norm(x[:, self.num_extra_tokens :])
            return torch.cat((x_norm_cls_reg, x_norm_patch), dim=1)
        return self.model.norm(x)

    def _cls_to_patch_attention(self, blk, x, rope_sincos):
        y = blk.norm1(x)
        B, N, C = y.shape
        qkv = blk.attn.qkv(y).reshape(B, N, 3, blk.attn.num_heads, C // blk.attn.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [tensor.transpose(1, 2) for tensor in (q, k, v)]

        if rope_sincos is not None and hasattr(blk.attn, "apply_rope"):
            q, k = blk.attn.apply_rope(q, k, rope_sincos)

        att = (q @ k.transpose(-2, -1)) * blk.attn.scale
        att = att.softmax(dim=-1)
        att_cls_to_patches = att[:, :, 0, self.num_extra_tokens :]
        return att_cls_to_patches.sum(dim=1)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, 3, H, W]. H and W should be divisible by 16 for dinov3_vitl16.
        """

        B = x.shape[0]
        x, (grid_h, grid_w) = self.model.prepare_tokens_with_masks(x)
        rope_sincos = self._make_rope(grid_h, grid_w)
        blocks = list(self.model.blocks)
        if self.num_trainable_blocks < 0 or self.num_trainable_blocks > len(blocks):
            raise ValueError(
                f"num_trainable_blocks must be in [0, {len(blocks)}], got {self.num_trainable_blocks}"
            )

        if self.num_trainable_blocks == 0:
            frozen_blocks = blocks
            trainable_blocks = []
        else:
            frozen_blocks = blocks[: -self.num_trainable_blocks]
            trainable_blocks = blocks[-self.num_trainable_blocks :]

        with torch.no_grad():
            for blk in frozen_blocks:
                x = blk(x, rope_sincos)
        x = x.detach()

        att_cls_to_patches_mean = None
        for i, blk in enumerate(trainable_blocks):
            if i == len(trainable_blocks) - 1:
                att_cls_to_patches_mean = self._cls_to_patch_attention(blk, x, rope_sincos)
            x = blk(x, rope_sincos)

        if att_cls_to_patches_mean is None:
            att_cls_to_patches_mean = x.new_zeros(B, grid_h * grid_w)

        x = self._apply_norm(x)

        t = x[:, 0]
        f = x[:, self.num_extra_tokens :]
        f = f.reshape((B, grid_h, grid_w, self.num_channels)).permute(0, 3, 1, 2)

        if self.return_token:
            return f, t, att_cls_to_patches_mean
        return f
