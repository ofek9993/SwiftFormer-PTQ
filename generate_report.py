"""
generate_report.py — Generates a full PDF report of the SwiftFormer quantization pipeline.
Run inside Docker:  docker exec swiftformer_dev python3 /workspace/generate_report.py
"""

import json
import os

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.colors import HexColor, black, white, grey
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, Preformatted, HRFlowable,
)
from reportlab.lib import colors

# ===========================================================================
# Configuration
# ===========================================================================
OUTPUT_PDF = '/workspace/quantization_report.pdf'

# Load experimental results
def load_json(path):
    with open(path) as f:
        return json.load(f)

results_rtn    = load_json('/workspace/eval_results_in1khf_rtn_linearpw_n1000.json')
results_rot    = load_json('/workspace/eval_results_in1khf_quip_linearpw_rtn_calib128_rescale_n872.json')
results_gptq_norot = load_json('/workspace/eval_results_in1khf_quip_linearpw_gptq_norot_calib128_rescale_n872.json')
results_gptq_rot   = load_json('/workspace/eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n872.json')

# ===========================================================================
# Styles
# ===========================================================================
styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    'Title2', parent=styles['Title'], fontSize=22, spaceAfter=6,
    textColor=HexColor('#1a237e'),
))
styles.add(ParagraphStyle(
    'Subtitle', parent=styles['Normal'], fontSize=12, spaceAfter=12,
    textColor=HexColor('#455a64'), alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    'H1', parent=styles['Heading1'], fontSize=16, spaceBefore=18,
    spaceAfter=8, textColor=HexColor('#1a237e'),
    borderPadding=(0, 0, 4, 0),
))
styles.add(ParagraphStyle(
    'H2', parent=styles['Heading2'], fontSize=13, spaceBefore=14,
    spaceAfter=6, textColor=HexColor('#283593'),
))
styles.add(ParagraphStyle(
    'H3', parent=styles['Heading3'], fontSize=11, spaceBefore=10,
    spaceAfter=4, textColor=HexColor('#3949ab'),
))
styles.add(ParagraphStyle(
    'Body', parent=styles['Normal'], fontSize=10, leading=14,
    spaceAfter=6, alignment=TA_JUSTIFY,
))
styles.add(ParagraphStyle(
    'BodyIndent', parent=styles['Normal'], fontSize=10, leading=14,
    spaceAfter=6, leftIndent=18, alignment=TA_JUSTIFY,
))
styles.add(ParagraphStyle(
    'CodeBlock', parent=styles['Code'], fontSize=7.5, leading=10,
    spaceAfter=8, spaceBefore=4, leftIndent=12,
    backColor=HexColor('#f5f5f5'),
    borderColor=HexColor('#e0e0e0'),
    borderWidth=0.5, borderPadding=6,
    fontName='Courier',
))
styles.add(ParagraphStyle(
    'Caption', parent=styles['Normal'], fontSize=9, leading=11,
    spaceAfter=10, spaceBefore=2, textColor=HexColor('#616161'),
    alignment=TA_CENTER, italic=True,
))
styles.add(ParagraphStyle(
    'BulletBody', parent=styles['Normal'], fontSize=10, leading=14,
    spaceAfter=3, leftIndent=24, bulletIndent=12, bulletFontSize=10,
))

# ===========================================================================
# Helpers
# ===========================================================================

def p(text, style='Body'):
    return Paragraph(text, styles[style])

def code(text):
    return Preformatted(text, styles['CodeBlock'])

def bullet(text):
    return Paragraph('<bullet>&bull;</bullet> ' + text, styles['BulletBody'])

def spacer(h=6):
    return Spacer(1, h)

def hr():
    return HRFlowable(width='100%', thickness=0.5, color=HexColor('#bdbdbd'),
                       spaceBefore=6, spaceAfter=6)

def make_table(data, col_widths=None, header=True):
    """Create a styled table. First row = header if header=True."""
    style_cmds = [
        ('FONTSIZE', (0, 0), (-1, -1), 8.5),
        ('LEADING', (0, 0), (-1, -1), 11),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.4, HexColor('#bdbdbd')),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]
    if header:
        style_cmds += [
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1a237e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ]
        # Alternate row colors
        for i in range(1, len(data)):
            if i % 2 == 0:
                style_cmds.append(('BACKGROUND', (0, i), (-1, i), HexColor('#f5f5f5')))
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle(style_cmds))
    return t


def pct(v):
    return '%.2f%%' % (v * 100)

def pct1(v):
    return '%.1f%%' % (v * 100)

# ===========================================================================
# Build Document
# ===========================================================================

story = []

# ===== TITLE PAGE =====
story.append(Spacer(1, 60))
story.append(p('Post-Training Quantization of SwiftFormer-S', 'Title2'))
story.append(p('An Ablation Study: RTN, Butterfly Rotation, and GPTQ on a Mobile Vision Transformer', 'Subtitle'))
story.append(Spacer(1, 20))
story.append(hr())
story.append(Spacer(1, 8))
story.append(p('<b>Model:</b> SwiftFormer-S (MBZUAI/swiftformer-s) &mdash; 6.1M parameters', 'Body'))
story.append(p('<b>Dataset:</b> ImageNet-1k (ILSVRC, HuggingFace streaming) &mdash; 128 calibration + 872 evaluation images', 'Body'))
story.append(p('<b>Quantization scope:</b> nn.Linear + 1&times;1 Pointwise Conv2d (91.7% of weight parameters)', 'Body'))
story.append(p('<b>Bit widths tested:</b> 4-bit, 3-bit, 2-bit', 'Body'))
story.append(p('<b>Framework:</b> PyTorch + QuIP (incoherence processing) + GPTQ (sequential compensation)', 'Body'))
story.append(Spacer(1, 20))

# Table of Contents
story.append(p('<b>Contents</b>', 'H2'))
toc_items = [
    '1. SwiftFormer-S Architecture Overview',
    '2. Layer Classification: What Gets Quantized',
    '3. The Quantization Pipeline (End-to-End)',
    '4. Quantization Methods Explained',
    '5. Experimental Setup',
    '6. Results and Analysis',
    '7. Conclusion',
]
for item in toc_items:
    story.append(p(item, 'Body'))
story.append(PageBreak())


# =====================================================================
# SECTION 1: Architecture Overview
# =====================================================================
story.append(p('1. SwiftFormer-S Architecture Overview', 'H1'))

story.append(p(
    'SwiftFormer is a mobile vision transformer that classifies 224&times;224 images into one of '
    '1,000 ImageNet classes. It replaces the standard O(N&sup2;) self-attention with an efficient '
    'additive attention mechanism that runs in O(N) time, making it practical for mobile deployment.',
))

story.append(p('1.1 High-Level Pipeline', 'H2'))
story.append(p(
    'An input image flows through the model in a factory assembly line of 6 stations:',
))

story.append(code(
    '  [224x224 RGB photo]\n'
    '        |\n'
    '  STATION 1: Stem (two 3x3 Convs) -- shrink to 56x56\n'
    '        |\n'
    '  STATION 2: Stage 1 (3 blocks, dim=48)  -- find edges, textures\n'
    '        |\n'
    '  STATION 3: Stage 2 (3 blocks, dim=64)  -- find shapes, parts\n'
    '        |\n'
    '  STATION 4: Stage 3 (9 blocks, dim=168) -- find objects\n'
    '        |\n'
    '  STATION 5: Stage 4 (6 blocks, dim=224) -- understand the scene\n'
    '        |\n'
    '  STATION 6: Classification Head (Linear) -- 1000 scores\n'
    '                                     highest score = prediction'
))

story.append(p('1.2 The Two Block Types', 'H2'))

story.append(p('<b>ConvEncoder</b> &mdash; used in the early blocks of each stage:', 'Body'))
story.append(code(
    '  # models/swiftformer.py line 92-103\n'
    '  def forward(self, x):\n'
    '      input = x\n'
    '      x = self.dwconv(x)   # DW-Conv 3x3: per-channel spatial scan\n'
    '      x = self.norm(x)     # BatchNorm\n'
    '      x = self.pwconv1(x)  # PW-Conv 1x1: mix channels (expand 4x)\n'
    '      x = self.act(x)      # GELU activation\n'
    '      x = self.pwconv2(x)  # PW-Conv 1x1: mix channels (shrink back)\n'
    '      return input + x     # residual connection'
))
story.append(p(
    'The <b>DW-Conv</b> (depthwise) scans each channel independently with a tiny 3&times;3 filter. '
    'It is the model\'s "eyes" &mdash; purely spatial, very few parameters. '
    'The <b>PW-Conv</b> (pointwise, 1&times;1 kernel) is a full matrix multiply applied at every pixel. '
    'It mixes all channels together &mdash; the "brain" of each block, holding ~80% of total parameters.',
))

story.append(p('<b>SwiftFormerEncoder</b> &mdash; the last block in each stage (the transformer part):', 'Body'))
story.append(code(
    '  # models/swiftformer.py line 252-264\n'
    '  def forward(self, x):\n'
    '      # Sub-block 1: Local Representation (DW-Conv + PW-Conv pair)\n'
    '      x = self.local_representation(x)\n'
    '\n'
    '      # Sub-block 2: Efficient Additive Attention (nn.Linear layers)\n'
    '      #   to_query, to_key: project features into Q and K\n'
    '      #   proj, final:      combine attention output\n'
    '      x = x + self.attn(x)  # self-attention connects distant image regions\n'
    '\n'
    '      # Sub-block 3: MLP (two PW-Conv layers: fc1 expands, fc2 shrinks)\n'
    '      x = x + self.linear(x)'
))
story.append(p(
    'The attention block uses 4 <b>nn.Linear</b> layers (to_query, to_key, proj, final) that look '
    'at the entire image at once, connecting distant regions. This is the core transformer mechanism.',
))

story.append(p('1.3 Why 1&times;1 PW-Conv is Mathematically Identical to nn.Linear', 'H2'))
story.append(p(
    'A Conv2d with kernel_size=(1,1) has weight shape <font face="Courier">[out_C, in_C, 1, 1]</font>. '
    'The two trailing dimensions (1,1) mean "look at exactly one pixel, no neighbors." '
    'At each pixel position it computes: <font face="Courier">output = W @ input</font> where W is '
    '<font face="Courier">[out_C &times; in_C]</font>. This is exactly what nn.Linear does. '
    'The <font face="Courier">1,1</font> is just a PyTorch shape formality.',
))
story.append(PageBreak())


# =====================================================================
# SECTION 2: Layer Classification
# =====================================================================
story.append(p('2. Layer Classification: What Gets Quantized', 'H1'))

story.append(p(
    'Not all layers are worth quantizing. We classify each layer into three possible modes '
    'controlled by the <font face="Courier">--layers</font> flag:',
))

# Layer modes table
layer_modes_data = [
    ['--layers mode', 'What gets quantized', 'Params', 'Coverage'],
    ['linear', 'nn.Linear only (attention + heads)', '787,200', '13.0%'],
    ['linear_pw', 'nn.Linear + 1x1 PW-Conv (MLPs)', '5,550,976', '91.7%'],
    ['all', 'Everything including DW-Conv, 3x3 Conv', '6,053,824', '100.0%'],
]
story.append(make_table(layer_modes_data, col_widths=[80, 190, 70, 55]))
story.append(p('Table 1: Quantization scope by mode. All experiments use linear_pw.', 'Caption'))

story.append(p('2.1 The classify_layer() Decision Function', 'H2'))
story.append(code(
    '  # swiftformer_quip_ptq.py: classify_layer()\n'
    '  def classify_layer(name, module, layers="linear_pw"):\n'
    '      if isinstance(module, nn.Conv2d):\n'
    '          is_depthwise = (module.groups == module.in_channels)\n'
    '          is_pointwise = (module.kernel_size == (1, 1))\n'
    '          if layers == "linear_pw":\n'
    '              if is_pointwise:\n'
    '                  return "path_a"   # quantize with rotation\n'
    '              else:\n'
    '                  return "skip"     # DW-Conv, 3x3: keep FP32\n'
    '      elif isinstance(module, nn.Linear):\n'
    '          return "path_a"           # quantize with rotation\n'
    '      return "skip"'
))
story.append(p(
    '<b>path_a</b> = butterfly rotation + qfn_b (RMS scaling). Used for Linear and 1&times;1 PW-Conv. '
    '<b>path_b</b> = no rotation + qfn_a (min-max). Used for DW-Conv and 3&times;3 Conv (only in --layers all). '
    '<b>skip</b> = layer kept in FP32.',
))

story.append(p('2.2 Layer Inventory', 'H2'))
story.append(p(
    'The 91.7% of parameters quantized under <font face="Courier">linear_pw</font> breaks down as:',
))
layer_inv_data = [
    ['Layer Type', 'Role in Model', 'Count', 'Biggest Example', 'Quantized?'],
    ['PW-Conv 1x1', 'MLP channel mixing', '~70', '[896, 224, 1, 1] = 200K', 'YES (path_a)'],
    ['nn.Linear', 'Attention projections', '12', '[224, 224] = 50K', 'YES (path_a)'],
    ['nn.Linear', 'Classification heads', '2', '[1000, 224] = 224K', 'YES (path_a)'],
    ['DW-Conv 3x3', 'Per-channel spatial scan', '~24', '[224, 1, 3, 3] = 2K', 'NO (skip)'],
    ['Conv 3x3', 'Stem + downsampling', '~5', '[224, 168, 3, 3] = 339K', 'NO (skip)'],
]
story.append(make_table(layer_inv_data, col_widths=[65, 105, 35, 120, 72]))
story.append(p('Table 2: Inventory of quantizable layers in SwiftFormer-S.', 'Caption'))

story.append(p(
    'DW-Conv layers are skipped because they hold negligible parameters (432&ndash;2,016 each) '
    'and have irregular weight distributions where rotation does not help. '
    'The 3&times;3 stem/embedding convolutions are structural downsampling layers kept at full precision.',
))

story.append(p('2.3 PW-Conv Shape Adjustment', 'H2'))
story.append(p(
    'The only code-level difference between quantizing nn.Linear and PW-Conv is a shape fix. '
    'Rotation works on 2D matrices, but Conv2d weights are 4D:',
))
story.append(code(
    '  # method.py: preproc() -- line 180-183\n'
    '  w_orig_shape = w.shape       # e.g. [896, 224, 1, 1]\n'
    '  if w.dim() > 2:\n'
    '      w = w.flatten(1)         # -> [896, 224]  (drop the 1,1)\n'
    '  self.w_orig_shape = w_orig_shape\n'
    '  # ... rotation and quantization happen on [896, 224] ...\n'
    '\n'
    '  # method.py: postproc() -- line 267-268\n'
    '  if hasattr(self, "w_orig_shape") and len(self.w_orig_shape) > 2:\n'
    '      w = w.reshape(self.w_orig_shape)  # -> [896, 224, 1, 1]'
))
story.append(p(
    'For nn.Linear the weight is already 2D, so these checks are no-ops.',
))
story.append(PageBreak())


# =====================================================================
# SECTION 3: The Quantization Pipeline
# =====================================================================
story.append(p('3. The Quantization Pipeline (End-to-End)', 'H1'))

story.append(p(
    'The full pipeline is orchestrated by <font face="Courier">swiftformer_eval_pipeline.py</font>. '
    'Here is the end-to-end flow:',
))

story.append(p('3.1 Step 1: Load Model', 'H2'))
story.append(code(
    '  # swiftformer_eval_pipeline.py: main()\n'
    '  model = AutoModelForImageClassification.from_pretrained(\n'
    '      "MBZUAI/swiftformer-s")\n'
    '  model.eval()\n'
    '  # -> 6.1M parameters, FP32, pretrained on ImageNet-1k'
))
story.append(p(
    'We load the pretrained SwiftFormer-S from HuggingFace. This is our reference FP32 model. '
    'Every quantization experiment works on a <font face="Courier">copy.deepcopy(model)</font> '
    'so the original is never modified.',
))

story.append(p('3.2 Step 2: Stream ImageNet Data', 'H2'))
story.append(code(
    '  # swiftformer_eval_pipeline.py: _build_dataloaders_hf()\n'
    '  ds_stream = load_dataset("ILSVRC/imagenet-1k", split="validation",\n'
    '                           streaming=True, token=token)\n'
    '  # Fetch 128 calibration + 872 evaluation images sequentially\n'
    '  # No 167GB download -- streaming mode fetches on demand'
))
story.append(p(
    'ImageNet-1k validation set is streamed from HuggingFace. The first 128 images go to a '
    '<b>calibration set</b> (for Hessian estimation), the next 872 to the <b>evaluation set</b> '
    '(for accuracy measurement). Non-overlapping sets ensure fair evaluation.',
))

story.append(p('3.3 Step 3: FP32 Baseline Evaluation', 'H2'))
story.append(code(
    '  fp32_logits, fp32_acc = evaluate(\n'
    '      copy.deepcopy(model), eval_loader, device)\n'
    '  # fp32_acc = 78.2% (matches the paper\'s reported ~78%)'
))

story.append(p('3.4 Step 4: BatchNorm Fusion (for Conv layers)', 'H2'))
story.append(p(
    'Before quantization, every Conv2d&rarr;BatchNorm2d pair is fused into a single Conv2d. '
    'The BN\'s scale/shift/mean/variance are folded into the Conv weights:',
))
story.append(code(
    '  # swiftformer_quip_ptq.py: fuse_bn_into_conv()\n'
    '  scale = gamma / sqrt(var + eps)\n'
    '  w_fused = conv.weight * scale.view(-1, 1, 1, 1)\n'
    '  b_fused = scale * (conv.bias - mean) + beta\n'
    '  # BN layer replaced with nn.Identity() -- does nothing at inference'
))
story.append(p(
    '<b>Why fuse?</b> If we quantize the Conv weights before fusing, the BN would undo our '
    'quantization grid. We need the final effective weights (including BN) to be quantized. '
    'Note: this fusion affects mostly DW-Conv and 3&times;3 Conv layers (which we skip), plus a '
    'few embedding projections. The PW-Conv MLP layers and nn.Linear attention layers have no '
    'adjacent BatchNorm, so they are unaffected.',
))

story.append(p('3.5 Step 5: Hessian Calibration (128 images)', 'H2'))
story.append(p(
    'For QuIP and GPTQ, we need to know <b>which input channels matter most</b> for each layer. '
    'We compute this by running 128 real ImageNet images through the model with forward hooks:',
))
story.append(code(
    '  # swiftformer_quip_ptq.py: collect_hessians()\n'
    '  for name, module, _ in quantizable_layers:\n'
    '      qm = Nearest(module)       # wrapper for this layer\n'
    '      # Register a hook: every forward pass captures input activations\n'
    '      def hook(module, inp, out):\n'
    '          qm.add_batch(inp[0].data, out.data)\n'
    '      module.register_forward_hook(hook)\n'
    '\n'
    '  # Run calibration images through the full model\n'
    '  for images, _ in calib_loader:     # 128 images\n'
    '      model(images)                  # all hooks fire simultaneously\n'
    '\n'
    '  # Inside add_batch() (method.py line 117-139):\n'
    '  #   For nn.Linear: inp = inp.t()              -> [in_features, batch]\n'
    '  #   For Conv2d:    inp = Unfold(inp).flatten() -> [in*kH*kW, batch*H*W]\n'
    '  #   Then:  H += inp @ inp.T   (accumulate outer product)\n'
    '  #   After all images: H /= nsamples  (average)'
))
story.append(p(
    'The result is a <b>Hessian matrix H</b> per layer, where H[i,j] measures how correlated '
    'input channels i and j are. The diagonal H[i,i] = average squared activation of channel i. '
    'High diagonal = this channel is active and important. This information guides both the '
    'rescaling step and the GPTQ error compensation.',
))

story.append(p('3.6 Step 6: Per-Layer Quantization Loop', 'H2'))
story.append(p(
    'Each of the ~95 quantizable layers is processed one at a time through a 4-stage pipeline: '
    'rescale &rarr; rotate &rarr; quantize (RTN or GPTQ) &rarr; un-rotate.',
))
story.append(code(
    '  # swiftformer_quip_ptq.py: quantize_model()\n'
    '  for i, (name, module, strategy) in enumerate(quantizable):\n'
    '      # Get the Hessian for this layer (collected in Step 5)\n'
    '      qm = quant_methods[name]\n'
    '\n'
    '      # If using GPTQ, swap class but reuse same H\n'
    '      if use_gptq:\n'
    '          gptq_qm = GPTQ(module)\n'
    '          gptq_qm.H = qm.H   # hand over the calibrated Hessian\n'
    '          qm = gptq_qm\n'
    '\n'
    '      # Run: rescale -> rotate -> quantize -> un-rotate\n'
    '      _quantize_one_layer(qm, strategy, wbits, ...)'
))
story.append(p(
    'After all layers are quantized, the model is evaluated on the 872 evaluation images. '
    'Logits are compared to the FP32 baseline to compute accuracy drop, cosine similarity, '
    'KL divergence, and top-1/top-5 prediction consistency.',
))
story.append(PageBreak())


# =====================================================================
# SECTION 4: Quantization Methods Explained
# =====================================================================
story.append(p('4. Quantization Methods Explained', 'H1'))

story.append(p('4.1 RTN: Round-To-Nearest (Baseline)', 'H2'))
story.append(p(
    'The simplest possible quantization. For each layer, determine a per-channel scale and zero-point '
    'from the weight range, then round every weight independently:',
))
story.append(code(
    '  # swiftformer_eval_pipeline.py: quantize_model_rtn()\n'
    '  for name, module, _ in quantizable:\n'
    '      W = module.weight.data.clone()\n'
    '      q = Quantizer()\n'
    '      q.configure(bits=wbits, perchannel=True, sym=True, qfn="a")\n'
    '      q.find_params(W, weight=True)     # scale = (max-min) / (2^bits - 1)\n'
    '      module.weight.data = q.quantize(W) # round to nearest grid point'
))
story.append(p(
    '<b>qfn="a" (min-max)</b>: finds the minimum and maximum weight per output channel, '
    'sets the quantization grid to span that range with 2<super>bits</super> levels. '
    'Simple and fast but suffers from outlier sensitivity &mdash; one extreme weight stretches '
    'the grid, reducing resolution for all other weights in that channel. '
    'No calibration data, no rotation, no error compensation.',
))

story.append(p('4.2 Diagonal Rescaling', 'H2'))
story.append(p(
    'Before rotation, columns (input channels) can have wildly different magnitudes. '
    'Rescaling balances them using the Hessian diagonal:',
))
story.append(code(
    '  # method.py: preproc() with preproc_rescale=True\n'
    '  diagH  = diag(H)          # importance of each input channel\n'
    '  diagW2 = diag(W.T @ W)    # magnitude of each weight column\n'
    '  scaleWH = sqrt(sqrt(diagH / diagW2))  # geometric balance\n'
    '  W  *= scaleWH             # stretch under-weighted columns\n'
    '  H  /= scaleWH (both dims) # keep H consistent'
))
story.append(p(
    'This ensures that important channels (high H diagonal) are not drowned out by '
    'large-magnitude but unimportant channels during quantization.',
))

story.append(p('4.3 Butterfly Rotation (QuIP Incoherence Processing)', 'H2'))
story.append(p(
    'The key innovation from QuIP. The weight matrix W may have outlier columns &mdash; one column '
    'with much larger values than the rest. When quantizing, the grid step is set by the maximum, '
    'so all the smaller columns get poor resolution. Rotation fixes this:',
))
story.append(code(
    '  # method.py: preproc() with preproc_proj=True (lines 186-204)\n'
    '  U = rand_ortho_butterfly(W.shape[0])  # random orthogonal [rows x rows]\n'
    '  V = rand_ortho_butterfly(W.shape[1])  # random orthogonal [cols x cols]\n'
    '  W_rotated = U @ W @ V.T    # rotate weight matrix\n'
    '  H_rotated = V @ H @ V.T    # rotate Hessian to match'
))
story.append(p(
    '<b>What does rotation do?</b> Multiplying by random orthogonal matrices U and V "spreads" '
    'the energy from outlier columns evenly across all columns. After rotation, every column '
    'has roughly the same magnitude &mdash; the weight distribution becomes approximately Gaussian. '
    'This means the quantization grid is used efficiently, with no wasted range on outliers.',
))
story.append(p(
    'The <b>butterfly structure</b> (product of small 2&times;2 or p&times;p blocks with permutations) '
    'makes the rotation O(n log n) instead of O(n&sup2;) for dense matrix multiplication. '
    'This is important for the larger layers with hundreds of channels.',
))
story.append(p(
    'After quantization, the inverse rotation restores the original weight space:',
))
story.append(code(
    '  # method.py: postproc() (lines 256-268)\n'
    '  W_final = U.T @ W_quantized_rotated @ V   # un-rotate\n'
    '  layer.weight.data = W_final  # stored back in the model'
))

story.append(p('4.4 qfn="b": RMS-Based Symmetric Scaling', 'H2'))
story.append(p(
    'After rotation, weights are approximately Gaussian. For Gaussian data, the optimal '
    'quantization scale is based on the RMS (root mean square), not min-max:',
))
story.append(code(
    '  # quant.py: quantize_qfnb() (line 66-77)\n'
    '  def quantize_qfnb(x, scale, maxq):\n'
    '      scale = 2.4 * x.square().mean().sqrt()  # 2.4 * RMS\n'
    '      q = x / scale                            # normalize to [-1, 1]\n'
    '      q = clamp(round(((q+1)/2) * maxq), 0, maxq)  # map to grid\n'
    '      return (q / maxq * 2 - 1) * scale        # dequantize'
))
story.append(p(
    'The factor 2.4 covers approximately &plusmn;2.4&sigma;, capturing 98.4% of a Gaussian '
    'distribution while keeping the grid dense where most values live.',
))

story.append(p('4.5 GPTQ: Sequential Column Compensation', 'H2'))
story.append(p(
    'Instead of rounding each weight independently (RTN), GPTQ processes columns left-to-right. '
    'After quantizing column i, it adjusts all remaining columns to compensate for the rounding error:',
))
story.append(code(
    '  # gptq.py: fasterquant() (lines 50-90)\n'
    '  Hinv = cholesky_inverse(cholesky(H))\n'
    '\n'
    '  for i1 in range(0, columns, blocksize=128):\n'
    '      for i in range(blocksize):\n'
    '          w = W[:, i]                   # current column\n'
    '          d = Hinv[i, i]                # diagonal (importance)\n'
    '          q = quantizer.quantize(w)     # round to grid\n'
    '          err = (w - q) / d             # weighted error\n'
    '          W[:, i+1:] -= err @ Hinv[i, i+1:]  # compensate\n'
    '\n'
    '  # After: W contains optimally quantized weights that\n'
    '  # minimize total Hessian-weighted error across ALL columns'
))
story.append(p(
    '<b>Why is this better?</b> RTN treats each column as independent, accumulating error. '
    'GPTQ treats quantization as a sequential optimization: each column\'s rounding error is '
    'absorbed by adjusting future columns. The Hessian tells it which future columns matter most. '
    'The result is significantly lower total quantization error, especially at 3-bit and below.',
))

story.append(p('4.6 Pipeline Summary per Layer', 'H2'))
story.append(code(
    '  FP32 weight W [out_C, in_C]     (or [out_C, in_C, 1, 1] for PW-Conv)\n'
    '        |                            (flatten to 2D if Conv2d)\n'
    '        v\n'
    '  [Rescale]   balance column magnitudes using H diagonal\n'
    '        |       W *= scaleWH,  H /= scaleWH\n'
    '        v\n'
    '  [Rotate]    W_rot = U @ W @ V.T\n'
    '        |       spreads outlier energy uniformly across all columns\n'
    '        |       weight distribution becomes approximately Gaussian\n'
    '        v\n'
    '  [Quantize]  RTN: round each weight independently (qfn_b scale)\n'
    '        |     GPTQ: round column-by-column, compensate future columns\n'
    '        v\n'
    '  [Un-rotate] W_final = U.T @ W_quant @ V\n'
    '        |       (reshape back to [out_C, in_C, 1, 1] if Conv2d)\n'
    '        v\n'
    '  Quantized weight stored in layer.weight.data\n'
    '  Model can be used normally -- forward pass is unchanged'
))
story.append(PageBreak())


# =====================================================================
# SECTION 5: Experimental Setup
# =====================================================================
story.append(p('5. Experimental Setup', 'H1'))

story.append(p(
    'We run 4 experiments that progressively add techniques, isolating the contribution of each:',
))

exp_table_data = [
    ['Experiment', 'Method', 'Rotation', 'GPTQ', 'Calibration', 'Calib Images'],
    ['EXP 1', 'RTN (baseline)', 'No', 'No', 'No', '0'],
    ['EXP 2', 'QuIP RTN', 'Yes', 'No', 'Yes (H)', '128'],
    ['EXP 3', 'GPTQ no-rot', 'No', 'Yes', 'Yes (H)', '128'],
    ['EXP 4', 'GPTQ + Rotation', 'Yes', 'Yes', 'Yes (H)', '128'],
]
story.append(make_table(exp_table_data, col_widths=[55, 95, 50, 40, 70, 60]))
story.append(p('Table 3: The 4-experiment ablation study. All use linear_pw (91.7% of params), seed=42.', 'Caption'))

story.append(code(
    '  # run_experiments.sh -- the complete experiment driver\n'
    '  # EXP 1: RTN baseline\n'
    '  python3 swiftformer_eval_pipeline.py --method rtn \\\n'
    '      --wbits 4 3 2 --layers linear_pw --nsamples 1000\n'
    '\n'
    '  # EXP 2: Rotation + rescale + Hessian calibration, RTN quantization\n'
    '  python3 swiftformer_eval_pipeline.py --method quip \\\n'
    '      --wbits 4 3 2 --layers linear_pw --calib --nsamples_calib 128 \\\n'
    '      --rescale --seed 42 --nsamples 872\n'
    '\n'
    '  # EXP 3: GPTQ error compensation, NO rotation\n'
    '  python3 swiftformer_eval_pipeline.py --method quip \\\n'
    '      --wbits 4 3 2 --layers linear_pw --gptq --no_rot \\\n'
    '      --calib --nsamples_calib 128 --rescale --seed 42 --nsamples 872\n'
    '\n'
    '  # EXP 4: Full pipeline -- rotation + GPTQ + calibration\n'
    '  python3 swiftformer_eval_pipeline.py --method quip \\\n'
    '      --wbits 4 3 2 --layers linear_pw --gptq \\\n'
    '      --calib --nsamples_calib 128 --rescale --seed 42 --nsamples 872'
))

story.append(p('5.1 Evaluation Metrics', 'H2'))
story.append(p('For each experiment and bit-width we report:', 'Body'))
story.append(bullet('<b>Top-1 Accuracy</b>: percentage of correct ImageNet predictions.'))
story.append(bullet('<b>Accuracy Drop</b>: FP32 accuracy minus quantized accuracy.'))
story.append(bullet('<b>Cosine Similarity</b>: directional agreement of output logit vectors (1.0 = identical).'))
story.append(bullet('<b>KL Divergence</b>: information-theoretic distance between output probability distributions (0.0 = identical).'))
story.append(bullet('<b>Top-1 Consistency</b>: fraction of images where FP32 and quantized give the same top prediction.'))
story.append(bullet('<b>Top-5 Consistency</b>: fraction where FP32\'s top-1 appears in quantized model\'s top-5.'))
story.append(PageBreak())


# =====================================================================
# SECTION 6: Results
# =====================================================================
story.append(p('6. Results and Analysis', 'H1'))

story.append(p('6.1 Main Results Table', 'H2'))

# Build the big results table
def get_bw(results, bits_str):
    bw = results['bitwidth_results'].get(bits_str, {})
    return bw

header = ['Method', 'Bits', 'FP32 Acc', 'Quant Acc', 'Drop', 'CosSim', 'KL Div', 'Top-1 Cons']
rows_data = [header]

for label, res in [
    ('RTN', results_rtn),
    ('Rot+RTN', results_rot),
    ('GPTQ no-rot', results_gptq_norot),
    ('GPTQ+Rot', results_gptq_rot),
]:
    for bits in ['4', '3', '2']:
        bw = get_bw(res, bits)
        if not bw:
            continue
        rows_data.append([
            label, bits,
            pct(bw['fp32_accuracy']),
            pct(bw['quant_accuracy']),
            pct(bw['accuracy_drop']),
            '%.4f' % bw['cosine_similarity'],
            '%.4f' % bw['kl_divergence'],
            pct(bw['top1_consistency']),
        ])

story.append(make_table(rows_data, col_widths=[68, 28, 52, 52, 44, 48, 48, 58]))
story.append(p('Table 4: Full results across all 4 methods and 3 bit-widths on ImageNet-1k.', 'Caption'))

# ---------- 4-bit analysis ----------
story.append(p('6.2 4-bit Analysis', 'H2'))

four_bit_data = [
    ['Method', 'Accuracy', 'Drop', 'CosSim', 'Top-1 Cons'],
    ['FP32 (reference)', '78.2%', '--', '1.0000', '100.0%'],
    ['RTN', '73.4%', '4.9%', '0.6833', '81.0%'],
    ['Rotation + RTN', '73.1%', '5.2%', '0.8405', '83.9%'],
    ['GPTQ (no rotation)', '76.6%', '1.6%', '0.9460', '90.4%'],
    ['GPTQ + Rotation (full)', '76.9%', '1.3%', '0.9646', '93.1%'],
]
story.append(make_table(four_bit_data, col_widths=[105, 55, 40, 50, 65]))
story.append(p('Table 5: 4-bit comparison. GPTQ+Rotation achieves only 1.3% accuracy drop.', 'Caption'))

story.append(p(
    'At 4-bit, GPTQ is the dominant factor: it reduces the accuracy drop from 4.9% (RTN) to 1.6% '
    'even without rotation. Adding rotation further reduces the drop to 1.3% and pushes cosine '
    'similarity to 0.965 &mdash; the quantized output is nearly indistinguishable from FP32. '
    'Rotation alone (without GPTQ) actually slightly hurts accuracy at 4-bit (5.2% vs 4.9% for RTN), '
    'suggesting that at this bit-width the grid resolution is sufficient, and the benefit of rotation '
    'is only fully realized when paired with GPTQ\'s error compensation.',
))

# ---------- 3-bit analysis ----------
story.append(p('6.3 3-bit Analysis', 'H2'))

three_bit_data = [
    ['Method', 'Accuracy', 'Drop', 'CosSim', 'Top-1 Cons'],
    ['FP32 (reference)', '78.2%', '--', '1.0000', '100.0%'],
    ['RTN', '6.0%', '72.3%', '0.1299', '7.0%'],
    ['Rotation + RTN', '50.0%', '28.2%', '0.5781', '54.8%'],
    ['GPTQ (no rotation)', '68.6%', '9.6%', '0.7390', '76.1%'],
    ['GPTQ + Rotation (full)', '74.7%', '3.6%', '0.8777', '86.2%'],
]
story.append(make_table(three_bit_data, col_widths=[105, 55, 40, 50, 65]))
story.append(p('Table 6: 3-bit comparison. RTN completely collapses; full pipeline retains 74.7%.', 'Caption'))

story.append(p(
    'At 3-bit, differences become dramatic. <b>RTN collapses to 6.0%</b> (random chance on '
    'ImageNet is 0.1%), meaning the model\'s outputs are essentially noise. Rotation alone '
    'recovers it to 50%, GPTQ alone to 68.6%, and the <b>full pipeline (GPTQ + Rotation) achieves '
    '74.7%</b> &mdash; only 3.6% below FP32. This demonstrates that at aggressive bit-widths, '
    'both techniques are necessary: rotation prevents outlier-induced catastrophe, and GPTQ\'s '
    'sequential compensation minimizes the remaining rounding error.',
))

# ---------- 2-bit analysis ----------
story.append(p('6.4 2-bit Analysis', 'H2'))
story.append(p(
    'All methods effectively fail at 2-bit (only 4 quantization levels per weight). '
    'Even the full pipeline drops to 1.5% accuracy. 2-bit quantization for this model architecture '
    'requires more aggressive techniques (e.g., mixed-precision, knowledge distillation, or '
    'quantization-aware training) beyond the scope of this PTQ study.',
))
story.append(PageBreak())

# ---------- Ablation analysis ----------
story.append(p('6.5 Ablation: Contribution of Each Technique', 'H2'))

story.append(p(
    'The 4-experiment design allows us to isolate each technique\'s contribution by subtraction:',
))

ablation_data = [
    ['Technique Isolated', '4-bit Gain', '3-bit Gain', 'How Measured'],
    ['Rotation (alone, no GPTQ)', '-0.3%', '+44.0%', 'EXP2 - EXP1'],
    ['GPTQ (alone, no rotation)', '+3.3%', '+62.6%', 'EXP3 - EXP1'],
    ['Rotation + GPTQ synergy', '+0.3%', '+6.1%', 'EXP4 - EXP3'],
    ['Full pipeline vs RTN', '+3.5%', '+68.7%', 'EXP4 - EXP1'],
]
story.append(make_table(ablation_data, col_widths=[115, 60, 60, 105]))
story.append(p(
    'Table 7: Ablation of each technique\'s accuracy recovery. '
    'Values show accuracy gain (positive = better) relative to the comparison baseline.',
    'Caption'))

story.append(p(
    'Key findings: '
    '<b>(1)</b> At 4-bit, GPTQ does most of the work; rotation provides a small additional boost. '
    '<b>(2)</b> At 3-bit, both techniques contribute substantially, and their combination is '
    'synergistic &mdash; the full pipeline recovers 68.7 percentage points over vanilla RTN. '
    '<b>(3)</b> Rotation without GPTQ can actually hurt at 4-bit, suggesting that the qfn_b (RMS) '
    'scaling introduces a small overhead that is only offset by having GPTQ correct residual errors.',
))
story.append(PageBreak())


# =====================================================================
# SECTION 7: Conclusion
# =====================================================================
story.append(p('7. Conclusion', 'H1'))

story.append(p(
    'This study applied post-training quantization to SwiftFormer-S, a mobile vision transformer, '
    'quantizing 91.7% of its 6.1M parameters (all nn.Linear and 1&times;1 pointwise Conv2d layers). '
    'Through a systematic ablation of four methods, we demonstrated that:',
))

story.append(bullet(
    '<b>At 4-bit</b>, the full QuIP pipeline (butterfly rotation + GPTQ + Hessian calibration) '
    'achieves 76.9% Top-1 accuracy with only 1.3% drop from the 78.2% FP32 baseline. '
    'This represents a <b>4&times; weight compression</b> with negligible quality loss.'
))
story.append(bullet(
    '<b>At 3-bit</b>, the full pipeline achieves 74.7% accuracy (3.6% drop), recovering '
    '68.7 percentage points over plain RTN which collapses to 6%. '
    'This represents a <b>5.3&times; weight compression</b>.'
))
story.append(bullet(
    '<b>GPTQ</b> is the single most impactful technique, contributing 3.3% recovery at 4-bit '
    'and 62.6% at 3-bit.'
))
story.append(bullet(
    '<b>Butterfly rotation</b> is essential at aggressive bit-widths (3-bit) where it prevents '
    'outlier-induced grid waste, but provides only marginal improvement at 4-bit without GPTQ.'
))
story.append(bullet(
    '<b>2-bit</b> quantization remains destructive for all methods tested, suggesting that '
    'PTQ alone is insufficient below 3-bit for this architecture.'
))

story.append(spacer(12))
story.append(p(
    'All code, results, and configurations are available in the repository. '
    'The experiments are fully reproducible via '
    '<font face="Courier">run_experiments.sh</font> with seed=42.',
))

# ===========================================================================
# Build PDF
# ===========================================================================
doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=A4,
    topMargin=1.8*cm,
    bottomMargin=1.8*cm,
    leftMargin=2*cm,
    rightMargin=2*cm,
    title='SwiftFormer-S Post-Training Quantization Report',
    author='Ofek Shaltiel',
)
doc.build(story)
print('PDF generated: %s' % OUTPUT_PDF)
