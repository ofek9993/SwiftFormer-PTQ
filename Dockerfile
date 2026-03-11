FROM quip

WORKDIR /workspace

# Install SwiftFormer dependencies (on top of existing PyTorch 2.4.1)
RUN pip install --no-cache-dir \
    timm==0.5.4 \
    einops

CMD ["/bin/bash"]
