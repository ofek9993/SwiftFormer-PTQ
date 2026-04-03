"""
QuIP (Quantization with Incoherence Processing) algorithm files.
Adapted from QuIP-main to support Conv2d layers in addition to nn.Linear.

Key adaptations for SwiftFormer:
  - method.py: Conv2d weight flatten/reshape support in preproc/postproc
  - method.py: F.unfold-based Hessian collection for Conv2d in add_batch()
  - near.py / gptq.py: unchanged, inherit Conv2d support from method.py
"""
from .quant import Quantizer
from .method import QuantMethod
from .near import Nearest
from .gptq import GPTQ
