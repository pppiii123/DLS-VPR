# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
import torch
import torch.nn as nn
from pathlib import Path

DINOV2_ARCHS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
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


class DINOv2(nn.Module):
    """
    DINOv2 model

    Args:
        model_name (str): The name of the model architecture
            should be one of ('dinov2_vits14', 'dinov2_vitb14', 'dinov2_vitl14', 'dinov2_vitg14')
        num_trainable_blocks (int): The number of last blocks in the model that are trainable.
        norm_layer (bool): If True, a normalization layer is applied in the forward pass.
        return_token (bool): If True, the forward pass returns both the feature map and the token.
    """

    def __init__(
        self,
        model_name="dinov2_vitb14",
        num_trainable_blocks=2,
        norm_layer=False,
        return_token=False,
        dinov2_repo_path=None,
        dinov2_weights_path=None,
    ):
        super().__init__()

        assert model_name in DINOV2_ARCHS.keys(), f"Unknown model name {model_name}"
        project_root = Path(__file__).resolve().parents[1]
        if dinov2_repo_path is None:
            dinov2_repo_path = project_root / "facebookresearch_dinov2_main"
        if dinov2_weights_path is None:
            dinov2_weights_path = (
                project_root
                / "facebookresearch_dinov2_main"
                / "dinov2"
                / "weight"
                / f"{model_name}_pretrain.pth"
            )

        dinov2_repo_path = resolve_local_path(dinov2_repo_path, project_root)
        dinov2_weights_path = resolve_local_path(dinov2_weights_path, project_root)
        if not dinov2_repo_path.exists():
            raise FileNotFoundError(f"DINOv2 repo path does not exist: {dinov2_repo_path}")
        if not dinov2_weights_path.exists():
            raise FileNotFoundError(f"DINOv2 weights path does not exist: {dinov2_weights_path}")

        self.model = torch.hub.load(
            str(dinov2_repo_path),
            model_name,
            source="local",
            weights=str(dinov2_weights_path),
        )
        self.num_channels = DINOV2_ARCHS[model_name]  # 768
        self.num_trainable_blocks = num_trainable_blocks  # 4
        self.norm_layer = norm_layer  # True
        self.return_token = return_token  # True
        total_blocks = len(self.model.blocks)
        if not 1 <= self.num_trainable_blocks <= total_blocks:
            raise ValueError(
                f"num_trainable_blocks must be in [1, {total_blocks}], "
                f"got {self.num_trainable_blocks}"
            )
        # Match parameter flags to the actual forward graph. The original code
        # used no_grad for early blocks but still handed every backbone tensor to
        # the optimizer, obscuring the trainable count and optimizer grouping.
        self.model.requires_grad_(False)
        for block in self.model.blocks[-self.num_trainable_blocks :]:
            block.requires_grad_(True)
        if self.norm_layer:
            self.model.norm.requires_grad_(True)
        patch_size = self.model.patch_size
        if isinstance(patch_size, (tuple, list)):
            self.patch_size = (int(patch_size[0]), int(patch_size[1]))
        else:
            self.patch_size = (int(patch_size), int(patch_size))

    def forward(self, x):
        """
        The forward method for the DINOv2 class

        Parameters:
            x (torch.Tensor): The input tensor [B, 3, H, W]. H and W should be divisible by 14.

        Returns:
            f (torch.Tensor): The feature map [B, C, H // 14, W // 14].
            t (torch.Tensor): The token [B, C]. This is only returned if return_token is True.
        """

        B, C, H, W = x.shape
        x = self.model.prepare_tokens_with_masks(x)

        frozen_blocks = self.model.blocks[: -self.num_trainable_blocks]
        trainable_blocks = self.model.blocks[-self.num_trainable_blocks :]

        # Disable gradients for all but the configured final blocks.
        with torch.no_grad():
            for blk in frozen_blocks:
                x = blk(x)  # Process the input through the first blocks without updating them
        x = x.detach()

        # Extract CLS attention from the final trainable block. The previous
        # ``i == 3`` condition only worked when exactly four blocks were trained.
        for i, blk in enumerate(trainable_blocks):
            if i == len(trainable_blocks) - 1:
                y = blk.norm1(x)
                B, N, C = y.shape
                qkv = (
                    blk.attn.qkv(y)
                    .reshape(B, N, 3, blk.attn.num_heads, C // blk.attn.num_heads)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k = qkv[0], qkv[1]

                att = (q @ k.transpose(-2, -1)) * blk.attn.scale
                att = att.softmax(dim=-1)
                att_cls_to_patches = att[:, :, 0, 1:]
                att_cls_to_patches_mean = att_cls_to_patches.sum(dim=1)

            x = blk(x)

        if self.norm_layer:
            x = self.model.norm(x)

        t = x[:, 0]
        f = x[:, 1:]

        patch_h, patch_w = self.patch_size
        grid_h, grid_w = H // patch_h, W // patch_w
        expected_tokens = grid_h * grid_w
        if f.size(1) != expected_tokens:
            raise ValueError(
                f"DINOv2 returned {f.size(1)} patch tokens, but input {(H, W)} "
                f"and patch size {self.patch_size} imply {expected_tokens}."
            )
        f = f.reshape((B, grid_h, grid_w, self.num_channels)).permute(0, 3, 1, 2)
        if self.return_token:
            return f, t, att_cls_to_patches_mean
        return f
