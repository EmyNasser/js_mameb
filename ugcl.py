"""Uncertainty-Guided Contrastive Learning (UGCL) loss.

Term 1 - cross-entropy            L_ce      (standard classification)
Term 2 - uncertainty-guided supervised contrastive loss (L_supcon)
Term 3 - uncertainty calibration  L_unc     (predictive entropy alignment)

L_ugcl = L_ce + lam_supcon * L_supcon + lam_unc * L_unc + lam_aux * L_aux

L_supcon is the Supervised Contrastive loss (Khosla et al., 2020) over the
penultimate features, re-weighted by confidence exp(-beta * u) so that
highly uncertain samples contribute less to the contrastive pull.
L_unc aligns the estimated per-sample uncertainty with the normalised
predictive entropy of the class distribution (calibration objective).
L_aux is the router load-balancing auxiliary loss returned by the blocks
(aggregated before this module is called).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class UGCLLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, beta: float = 2.0,
                 lam_supcon: float = 0.1, lam_unc: float = 0.3,
                 lam_aux: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.beta = beta
        self.lam_supcon = lam_supcon
        self.lam_unc = lam_unc
        self.lam_aux = lam_aux

    def forward(self, logits: Tensor, labels: Tensor, features: Tensor,
                uncertainty: Tensor, aux_loss: Tensor = None) -> dict:
        """logits/features : [B, nclass]/[B, D]; labels : [B]; u : [B]."""
        l_ce = F.cross_entropy(logits, labels)

        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1)
        entropy_norm = entropy / math_log(probs.size(-1))
        l_unc = F.mse_loss(uncertainty, entropy_norm)

        # --- uncertainty-guided supervised contrastive -------------------
        B = features.size(0)
        norm_f = F.normalize(features, dim=-1)
        sim = torch.mm(norm_f, norm_f.t()) / self.temperature          # [B, B]
        pos = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
        pos.fill_diagonal_(0.0)
        eps = torch.eye(B, device=sim.device)
        exp_sim = torch.exp(sim - sim.max(dim=1, keepdim=True).values.detach())
        conf = torch.exp(-self.beta * uncertainty).unsqueeze(1)        # [B, 1]
        n_pos = pos.sum(1)
        if bool((n_pos > 0).any()):
            num = (exp_sim * pos * conf).sum(1)                        # [B]
            den = (exp_sim * (1 - eps)).sum(1)                         # [B]
            ratio = num.clamp_min(1e-8) / den.clamp_min(1e-8)
            logp = torch.log(ratio)
            l_supcon = -(logp / n_pos.clamp_min(1)).mean()
        else:
            l_supcon = features.new_zeros(())

        aux = aux_loss if aux_loss is not None else logits.new_zeros(())
        total = (l_ce + self.lam_supcon * l_supcon +
                 self.lam_unc * l_unc + self.lam_aux * aux)
        return {
            "total": total, "ce": l_ce, "supcon": l_supcon,
            "unc_reg": l_unc, "aux": aux,
        }


def math_log(x: int) -> float:
    import math
    return math.log(x)