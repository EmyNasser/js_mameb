# JS-MoMEB (Jump-Scan Mixture-of-Experts Mamba)

Hyperspectral image (HSI) classification with:

* **adaptive jump-scanning** AJS-Mamba spatial experts,
* an **uncertainty-conditioned top-k mixture-of-experts** router
  (only the selected spatial experts are executed per patch),
* **shared spectral Mamba experts** (band-axis scan, shared across blocks),
* **Dynamic Perturbation Fusion (DPF)** merging spatial and spectral
  branches under uncertainty guidance,
* **Feature Fusion Blocks (FFB)** and **Uncertainty-Aware Refinement
  Blocks (UARB)**,
* the **UGCL** loss (uncertainty-guided contrastive learning +
  uncertainty calibration + router load-balancing auxiliary).

## Modules

| File | Role |
|---|---|
| `js_momeb.py` | main model + classification head |
| `js_momeb_block.py` | JS-MoMEB block composition |
| `router.py` | MoERouter + TopKRouter (uncertainty-conditioned) |
| `spatial_experts.py` | top-k AJS-Mamba spatial experts |
| `spectral_experts.py` | shared spectral Mamba experts |
| `ajs_mamba.py` | AJS-Mamba core |
| `jump_offset_predictor.py` | jump offsets + affinity |
| `adaptive_jump_scan.py` | permutation / inverse-permutation |
| `dpf.py` | Dynamic Perturbation Fusion |
| `uncertainty.py` | UncertaintyEstimator |
| `ffb.py` | Feature Fusion Blocks |
| `uarb.py` | Uncertainty-Aware Refinement |
| `ugcl.py` | UGCL loss |
| `ssm_scan.py` | fast pure-PyTorch selective scan (custom autograd) |
| `utils.py` | RMSNorm / parameter helpers |

## Usage

```python
from models.js_momeb import JS_MoMEB, UGCLLoss, count_parameters

model = JS_MoMEB(n_bands=30, patch_size=9, n_classes=16)
print(count_parameters(model))
logits, feat, uncertainty, shapes = model(x, debug=True)  # x: [B, 30, 9, 9]
loss = UGCLLoss()(logits, y, feat, uncertainty, model.last_aux_loss)
```

Train end-to-end with:

```bash
python train.py --model js_momeb --dataset IndianPines --debug_shapes
```

See `runs/JS-MoMEB/SOURCE_SNAPSHOT/` for the exact code used in the final
experiments.