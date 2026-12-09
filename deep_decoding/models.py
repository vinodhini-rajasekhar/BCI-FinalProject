"""Deep decoders trained on data pooled across subjects.

Both models start with a subject layer: a learned 208 x 208 sensor mixing matrix per subject
(initialised to the identity), so one shared network can absorb individual differences in head
position and anatomy (Defossez et al., 2023; d'Ascoli et al., 2024). A subject not seen in training
gets the mean of the learned matrices (used for leave-subject-out tests).

EEGNet           Lawhern et al. (2018): temporal conv -> depthwise spatial conv -> separable conv,
                 widened for a large pooled dataset (F1=16, D=4, F2=64).
CNNTransformer   d'Ascoli et al. (2024)-style: subject layer -> residual dilated 1-D conv blocks
                 (Defossez brain module) -> transformer encoder over time -> [CLS] -> output.
                 Not a reproduction: no spatial attention over sensor positions (every subject has
                 the same 208-sensor KIT system) and smaller widths.

Output size is the number of classes (cross-entropy) or the embedding size (contrastive loss).
"""

import math

import torch
import torch.nn as nn


class SubjectLayer(nn.Module):
    def __init__(self, n_subjects, n_ch):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(n_ch).repeat(n_subjects, 1, 1))

    def forward(self, x, subj):
        # subj == -1 marks a subject not seen in training: use the average matrix
        w = self.weight[subj.clamp(min=0)]
        unseen = subj < 0
        if unseen.any():
            w = torch.where(unseen[:, None, None], self.weight.mean(0, keepdim=True), w)
        return torch.bmm(w, x)


class EEGNet(nn.Module):
    def __init__(self, n_subjects, n_ch, n_times, n_out, F1=16, D=4, F2=64, k1=25, k2=9,
                 p1=2, p2=4, dropout=0.25):
        super().__init__()
        self.subject = SubjectLayer(n_subjects, n_ch)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),   # depthwise spatial filter
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, p1)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, k2), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, p2)),
            nn.Dropout(dropout),
        )
        n_flat = F2 * ((n_times // p1) // p2)
        self.head = nn.Linear(n_flat, n_out)

    def forward(self, x, subj):
        x = self.subject(x, subj).unsqueeze(1)          # (B, 1, C, T)
        x = self.block2(self.block1(x))
        return self.head(x.flatten(1))


class ConvBlock(nn.Module):
    """Residual block of two dilated convs (Defossez et al., 2023), GELU, batch norm."""

    def __init__(self, d, dilation, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, d, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(d, d, 3, padding=dilation * 2, dilation=dilation * 2),
            nn.BatchNorm1d(d), nn.GELU(),
        )

    def forward(self, x):
        return x + self.net(x)


class CNNTransformer(nn.Module):
    def __init__(self, n_subjects, n_ch, n_times, n_out, d_model=256, n_conv=4, n_layers=4,
                 n_heads=4, dropout=0.2, downsample=2):
        super().__init__()
        self.subject = SubjectLayer(n_subjects, n_ch)
        self.inp = nn.Sequential(nn.Conv1d(n_ch, d_model, 1), nn.GELU())
        self.convs = nn.Sequential(*[ConvBlock(d_model, 2 ** (i % 3), dropout) for i in range(n_conv)])
        # strided conv halves the time axis -> 25 tokens (phonemes) / 50 tokens (words) at 50 Hz
        self.down = nn.Conv1d(d_model, d_model, downsample, stride=downsample)
        n_tok = n_times // downsample
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_out))

    def forward(self, x, subj):
        x = self.inp(self.subject(x, subj))
        x = self.down(self.convs(x)).transpose(1, 2)            # (B, tokens, d)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        x = self.transformer(x)
        return self.head(x[:, 0])


MODELS = {"eegnet": EEGNet, "cnntransformer": CNNTransformer}


class ClipLoss(nn.Module):
    """CLIP-style contrastive loss (Radford et al., 2021), brain -> embedding direction, as used by
    Defossez et al. (2023) and d'Ascoli et al. (2024).

    Each brain output must pick its own target embedding among the targets in the batch. Targets
    that are (near-)identical to it, e.g. the same word heard again or by another subject, count as
    positives too, so they are not pushed apart. The temperature is learned."""

    def __init__(self, init_temp=0.07, same_thresh=0.999):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temp)))
        self.same_thresh = same_thresh

    def forward(self, z, t):
        z = nn.functional.normalize(z.float(), dim=-1)
        t = nn.functional.normalize(t.float(), dim=-1)
        logits = self.logit_scale.clamp(max=math.log(100)).exp() * z @ t.T
        same = (t @ t.T) > self.same_thresh
        target = same.float() / same.sum(1, keepdim=True)
        return -(target * logits.log_softmax(1)).sum(1).mean()
