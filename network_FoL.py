# Adapted from FoL (Apache-2.0) for DLS-VPR. See NOTICE.md.
import torch
from torch import nn
import torch.nn.functional as F
from backbone.dinov2_FoL import DINOv2
from backbone.dinov3_FoL import DINOv3
from aggregators.FoL import FoL
from msrd import (
    SemanticPrivilegedRegionPool,
)


FOUNDATION_DEFAULT_MODEL_NAMES = {
    "dinov2": "dinov2_vitl14",
    "dinov3": "dinov3_vitl16",
}


class FoLNet(nn.Module):
    """DLS-VPR with a training-only landmark projection and pooling branch."""

    def __init__(
        self,
        foundation_model="dinov2",
        model_name=None,
        num_trainable_blocks=4,
        use_semantic_privileged_training=False,
        semantic_privileged_region_dim=128,
        semantic_privileged_hidden_dim=256,
        topk_patches=225,
        dino_repo_path=None,
        dino_weights_path=None,
        dinov2_repo_path=None,
        dinov2_weights_path=None,
        dinov3_repo_path=None,
        dinov3_weights_path=None,
    ):
        super().__init__()

        foundation_model = foundation_model.lower()
        if foundation_model not in FOUNDATION_DEFAULT_MODEL_NAMES:
            raise ValueError(f"Unknown foundation_model {foundation_model}")
        if model_name is None:
            model_name = FOUNDATION_DEFAULT_MODEL_NAMES[foundation_model]

        if foundation_model == "dinov2":
            self.backbone = DINOv2(
                model_name=model_name,
                num_trainable_blocks=num_trainable_blocks,
                return_token=True,
                norm_layer=True,
                dinov2_repo_path=dino_repo_path or dinov2_repo_path,
                dinov2_weights_path=dino_weights_path or dinov2_weights_path,
            )
        else:
            self.backbone = DINOv3(
                model_name=model_name,
                num_trainable_blocks=num_trainable_blocks,
                return_token=True,
                norm_layer=True,
                dinov3_repo_path=dino_repo_path or dinov3_repo_path,
                dinov3_weights_path=dino_weights_path or dinov3_weights_path,
            )
        num_channels = self.backbone.num_channels
        self.aggregator = FoL(
            num_channels=num_channels,
            num_clusters=64,
            cluster_dim=128,
            token_dim=256,
            topk_patches=topk_patches,
        )
        self.upconv = torch.nn.ConvTranspose2d(
            in_channels=num_channels, out_channels=256, kernel_size=3, stride=2, padding=1
        )
        self.upconv2 = torch.nn.ConvTranspose2d(
            in_channels=256, out_channels=128, kernel_size=3, stride=2, padding=1
        )
        self.relu = nn.ReLU(inplace=True)
        self.use_semantic_privileged_training = bool(use_semantic_privileged_training)
        self.semantic_privileged_branch = None
        if self.use_semantic_privileged_training:
            cpu_rng_state = torch.random.get_rng_state()
            self.semantic_privileged_branch = SemanticPrivilegedRegionPool(
                in_channels=num_channels,
                region_dim=semantic_privileged_region_dim,
                hidden_dim=semantic_privileged_hidden_dim,
            )
            torch.random.set_rng_state(cpu_rng_state)

    def forward(
        self,
        x,
        test=False,
        semantic_teacher_batch=None,
    ):
        backbone_outputs = self.backbone(x)
        mask1 = backbone_outputs[2]
        mask_guide = torch.where(mask1 >= 0.01, mask1, torch.zeros_like(mask1))

        (
            x,
            local_f,
            mask,
            loss_kl_1,
            loss_kl_2,
            mix_matrix,
            weak_supervision_info,
        ) = self.aggregator(
            backbone_outputs,
            mask_guide,
            test=test,
        )

        x0 = self.upconv(local_f)
        x0 = self.relu(x0)
        x0 = self.upconv2(x0)

        x0 = x0.permute(0, 2, 3, 1)
        local_all = torch.nn.functional.normalize(x0, p=2, dim=-1)
        semantic_outputs = None
        if (
            self.semantic_privileged_branch is not None
            and not test
            and semantic_teacher_batch is not None
        ):
            required = {
                "region_masks",
                "region_valid_mask",
                "region_qualities",
                "region_ids",
            }
            if not required.issubset(semantic_teacher_batch):
                missing = sorted(required - set(semantic_teacher_batch))
                raise ValueError(f"semantic teacher batch is missing privileged fields: {missing}")
            if semantic_outputs is None:
                semantic_outputs = {}
            semantic_outputs.update(
                self.semantic_privileged_branch(
                    backbone_outputs[0],
                    semantic_teacher_batch["region_masks"],
                    semantic_teacher_batch["region_valid_mask"],
                    semantic_teacher_batch["region_qualities"],
                    semantic_teacher_batch["region_ids"],
                )
            )
        local_feature_separate = x0.detach()
        local_feature_separate = torch.nn.functional.normalize(local_feature_separate, p=2, dim=-1)

        BS, H, W, C = x0.shape
        mask2 = mix_matrix.reshape(BS, mask.shape[1], mask.shape[2]).float()
        mask_interpolated = F.interpolate(
            mask2.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=True
        ).squeeze(1)
        mask_separate = mask_interpolated
        mask = nn.functional.interpolate(mask.unsqueeze(1), size=(H, W), mode="nearest").squeeze(1)
        local_f_flat = x0.view(x0.size(0), -1, x0.size(-1))
        mask_flat = mask.view(mask.size(0), -1)
        indices = mask_flat.nonzero(as_tuple=True)
        selected_batch_tokens = local_f_flat[indices]
        split_sizes = mask_flat.sum(dim=1).to(torch.int).tolist()
        selected_tokens = selected_batch_tokens.split(split_sizes)

        if H > 80:
            max_len = 3600
        elif H > 70:
            max_len = 3500
        elif H > 40:
            max_len = 1000
        else:
            max_len = H * W

        selected_tokens = list(selected_tokens)
        max_len = max(max_len, max(tokens.size(0) for tokens in selected_tokens))
        padded_first_token = torch.cat(
            [
                selected_tokens[0],
                torch.zeros(
                    (max_len - selected_tokens[0].size(0), selected_tokens[0].size(1)),
                    device=selected_tokens[0].device,
                    dtype=selected_tokens[0].dtype,
                ),
            ],
            dim=0,
        )
        selected_tokens[0] = padded_first_token
        padded_tokens = torch.nn.utils.rnn.pad_sequence(
            selected_tokens, batch_first=True, padding_value=0
        )

        local_feature = torch.nn.functional.normalize(padded_tokens, p=2, dim=-1)
        if test:
            return x, local_feature
        if weak_supervision_info is not None:
            weak_supervision_info.append(local_all)
        return (
            x,
            local_feature,
            loss_kl_1,
            loss_kl_2,
            [local_feature_separate, mask_separate],
            weak_supervision_info,
            mask_guide,
            semantic_outputs,
        )
