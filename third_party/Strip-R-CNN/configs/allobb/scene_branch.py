"""Strip R-CNN + 瓦片级「有无建筑」分类分支（与 configs/gzda/scene_branch.py 同一实现）。

Architecture follows gzda_joint/gzda_joint/models/scene_head.py. Labels are
computed after geometric augmentation so rotated-away boxes are not positives.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmrotate.models.builder import ROTATED_DETECTORS
from mmrotate.models.detectors.strip_rcnn import StripRCNN


class SceneHead(nn.Module):
    def __init__(self, in_channels=256, num_levels=5, hidden_channels=512,
                 dropout=0.1, loss_weight=0.2, min_pos_instances=3):
        super().__init__()
        self.num_levels = num_levels
        self.loss_weight = loss_weight
        self.min_pos_instances = min_pos_instances
        self.fc1 = nn.Linear(in_channels * num_levels, hidden_channels)
        self.norm = nn.LayerNorm(hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, features):
        if len(features) != self.num_levels:
            raise ValueError('Unexpected number of FPN feature levels')
        pooled = torch.cat([F.adaptive_avg_pool2d(f, 1).flatten(1)
                            for f in features], dim=1)
        return self.fc2(self.drop(F.gelu(self.norm(self.fc1(pooled)))))

    def loss(self, features, gt_bboxes):
        if self.loss_weight == 0.0:      # 场景头被冻结：不产生任何梯度
            return {'loss_scene_cls': features[0].sum() * 0}
        logits = self(features)
        counts = torch.tensor([len(boxes) for boxes in gt_bboxes],
                              device=logits.device)
        labels = torch.full_like(counts, -1)
        labels[counts == 0] = 0
        labels[counts >= self.min_pos_instances] = 1
        valid = labels >= 0
        loss = (F.cross_entropy(logits[valid], labels[valid])
                if valid.any() else logits.sum() * 0)
        return {'loss_scene_cls': self.loss_weight * loss}


@ROTATED_DETECTORS.register_module()
class StripRCNNScene(StripRCNN):
    """freeze_scene=True  -> 场景头参数冻结且 loss 权重归零（检测照常训，指标照常算）
       freeze_detector=True + scene_only=True -> 只训场景头（检测头/backbone 冻结并跳过其 loss）
    """

    def __init__(self, scene_head, freeze_scene=False, freeze_detector=False,
                 scene_only=False, **kwargs):
        super().__init__(**kwargs)
        self.scene_head = SceneHead(**scene_head)
        self.scene_only = scene_only
        if freeze_scene:
            for p_ in self.scene_head.parameters():
                p_.requires_grad = False
            self.scene_head.loss_weight = 0.0
        if freeze_detector:
            for name, p_ in self.named_parameters():
                if not name.startswith('scene_head'):
                    p_.requires_grad = False

    def forward_train(self, img, img_metas, gt_bboxes, gt_labels,
                      gt_bboxes_ignore=None, gt_masks=None, proposals=None,
                      **kwargs):
        features = self.extract_feat(img)
        losses = self.scene_head.loss(features, gt_bboxes)
        if self.scene_only:            # 只训场景头：跳过检测分支的 loss 计算
            return losses
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal', self.test_cfg.rpn)
            rpn_losses, proposal_list = self.rpn_head.forward_train(
                features, img_metas, gt_bboxes, gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore, proposal_cfg=proposal_cfg,
                **kwargs)
            losses.update(rpn_losses)
        else:
            proposal_list = proposals
        losses.update(self.roi_head.forward_train(
            features, img_metas, proposal_list, gt_bboxes, gt_labels,
            gt_bboxes_ignore, gt_masks, **kwargs))
        return losses

    def simple_test(self, img, img_metas, proposals=None, rescale=False,
                    return_scene=False):
        features = self.extract_feat(img)
        if proposals is None:
            proposals = self.rpn_head.simple_test_rpn(features, img_metas)
        detections = self.roi_head.simple_test(
            features, proposals, img_metas, rescale=rescale)
        if not return_scene:
            return detections
        probs = self.scene_head(features).softmax(dim=1).detach().cpu().numpy()
        return [dict(bbox_results=det, scene_prob=prob)
                for det, prob in zip(detections, probs)]

    def predict_scene(self, img):
        """Return [P(no building), P(building)] for preprocessed image batches."""
        return self.scene_head(self.extract_feat(img)).softmax(dim=1)
