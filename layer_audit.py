import sys, torch, torch.nn as nn
sys.path.insert(0, '/workspace')
from transformers import AutoModelForImageClassification
from swiftformer_quip_ptq import classify_layer

model = AutoModelForImageClassification.from_pretrained('MBZUAI/swiftformer-s')

rows = []
for name, m in model.named_modules():
    if not isinstance(m, (nn.Linear, nn.Conv2d)):
        continue
    n = m.weight.numel()
    cl = classify_layer(name, m, linear_only=True)
    ca = classify_layer(name, m, linear_only=False)
    if isinstance(m, nn.Linear):
        kind = 'Linear'
    elif m.groups == m.in_channels and m.groups > 1:
        kind = 'DW-Conv'
    elif m.kernel_size == (1, 1):
        kind = 'PW-Conv'
    else:
        kind = f'Conv{m.kernel_size[0]}x{m.kernel_size[0]}'
    rows.append((n, cl, ca, kind, list(m.weight.shape), name))

rows.sort(key=lambda x: -x[0])
total = sum(r[0] for r in rows)

print(f"{'Params':>10}  {'%Tot':>5}  {'NowQuant':>8}  {'FullMode':>8}  {'Type':<8}  {'Shape':<26}  Name")
print('-' * 115)
for n, cl, ca, kind, shape, name in rows:
    now = 'YES' if cl != 'skip' else '-'
    full = ca if ca != 'skip' else '-'
    print(f"{n:>10,}  {n/total*100:>5.1f}%  {now:>8}  {full:>8}  {kind:<8}  {str(shape):<26}  {name}")

print()
quant_now   = sum(r[0] for r in rows if r[1] != 'skip')
quant_full  = sum(r[0] for r in rows if r[2] != 'skip')
print(f"Currently quantized (linear_only): {quant_now:,} params  ({quant_now/total*100:.1f}%)")
print(f"Quantizable (all layers):          {quant_full:,} params  ({quant_full/total*100:.1f}%)")
print(f"Total weight params:               {total:,}")
