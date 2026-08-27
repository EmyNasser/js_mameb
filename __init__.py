"""JS-MoMEB (Jump-Scan Mixture-of-Experts Mamba) package.

A hyperspectral image classification model that combines
    * adaptive jump-scanning Mamba spatial experts selected by an
      uncertainty-conditioned top-k Mixture-of-Experts router,
    * shared spectral Mamba experts,
    * dynamic perturbation fusion and uncertainty-aware refinement,
    * the UGCL (Uncertainty-Guided Contrastive Learning) loss.
"""
from .js_momeb import JS_MoMEB as JS_MoMEB
from .js_momeb_block import JS_MoMEBBlock as JS_MoMEBBlock
from .ugcl import UGCLLoss as UGCLLoss
from .utils import count_parameters as count_parameters

# Default hyper-parameters used for the reported experiments.
DEFAULT_CONFIG = dict(
    n_bands=30,
    patch_size=9,
    d_model=64,
    num_blocks=3,
    num_experts=4,
    top_k=1,
    num_spectral=2,
    d_core=64,
    n_state=16,
    d_jump=16,
    jump_radius=4,
    kernel=3,
    spectral_d_core=48,
    num_ffb=2,
    num_uarb=2,
    dropout=0.4,
)

__all__ = ["JS_MoMEB", "JS_MoMEBBlock", "UGCLLoss", "count_parameters",
           "DEFAULT_CONFIG"]