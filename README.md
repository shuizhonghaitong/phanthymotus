# B-314 R105 (`branch_new`) — Streaming Action Recognition

Clean `branch_new` implementation for B-314 (126-class embodied video action recognition):
- Decoupled 2D Frame Encoder (FP16-weight ONNX, pure CPU `OMP=1`, 0% GR3D)
- Multi-Scale Temporal Conv + Self-Attention Head (FP32 ONNX, dynamic T)
- Dual-distilled from offline foundation teachers (SigLIP-SO400M + DINOv3-ViT-L/16)
- Total `/models` payload `<= 30 MiB`, `N=10` concurrent instances on Jetson Orin 8GB (JP6/JP5).
