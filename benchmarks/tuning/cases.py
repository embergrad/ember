"""Suite kernel shapes, shared by the GPU inventory, comparison and tuner."""

SUITE_VERSION = "1.2"

CASES = (
    "fp32 512 2048 512 0",
    "tf32 64 3136 128 1",
    "tf32 896 896 896 0",
    "bf16 256 4096 4096 1",
    "bf16 64 784 128 1",
    *(f"conv 64 32 14 64 {k} 1 {k // 2} {op}" for k in (3, 5) for op in range(3)),
    *(f"conv 64 32 14 64 1 1 0 {op}" for op in (0, 2)),
    *(f"conv 64 32 14 64 3 2 1 {op}" for op in range(3)),
    "conv 16 64 28 128 5 1 2 1",
    "conv 8 9 11 17 5 1 1 2",
)


# Train on the first cases. Reserve the last shape in each group for validation.
# Matrix dimensions are M K N transpose_B. Convolutions use N C H O K stride pad pass.
GROUPS_1_1 = {
    # Check the adjacent generic path, then hold out the OI-20 tail.
    "rgb3_forward": [f"conv {b} 3 128 16 3 1 1 0" for b in (128, 64, 80)],
    "rgb3_wgrad": [f"conv {b} 3 128 16 3 1 1 2" for b in (128, 64, 80)],
    "pool2_relu_backward": [
        "conv 128 16 128 16 2 2 0 3",
        "conv 128 32 64 32 2 2 0 3",
        "conv 128 64 32 64 2 2 0 3",
        "conv 80 16 128 16 2 2 0 3",
    ],
    "pointwise_forward": [
        "conv 64 32 14 64 1 1 0 0",
        "conv 16 64 28 128 1 1 0 0",
        "conv 8 9 11 17 1 1 0 0",
    ],
    "pointwise_wgrad": [
        "conv 64 32 14 64 1 1 0 2",
        "conv 16 64 28 128 1 1 0 2",
        "conv 8 9 11 17 1 1 0 2",
    ],
    "stride2_forward": [
        "conv 64 32 14 64 3 2 1 0",
        "conv 16 64 28 128 3 2 1 0",
        "conv 8 9 11 17 3 2 0 0",
    ],
    "stride2_wgrad": [
        "conv 64 32 14 64 3 2 1 2",
        "conv 16 64 28 128 3 2 1 2",
        "conv 8 9 11 17 3 2 0 2",
    ],
    "fp32_ordered_min_k": [
        "fp32 512 2048 512 0",
        "fp32 384 3072 384 0",
        "fp32 512 2560 384 1",
    ],
    "tf32_wave_eighths": [
        "tf32 896 896 896 0",
        "tf32 832 832 832 0",
        "tf32 900 900 900 0",
    ],
    "tf32_projection_splits": [
        "tf32 64 3136 128 1",
        "tf32 128 2048 64 1",
        "tf32 64 3072 128 1",
    ],
    "bf16_fill_percent": [
        "bf16 256 784 512 1",
        "bf16 192 1024 768 1",
        "bf16 256 2048 640 1",
    ],
    "conv3_wide_blocks": [
        "conv 64 16 24 32 3 1 1 0",
        "conv 32 16 32 32 3 1 1 0",
        "conv 64 16 20 32 3 1 1 0",
    ],
    "conv5_rows": [
        "conv 64 32 14 64 5 1 2 0",
        "conv 16 64 28 128 5 1 2 1",
        # A wider tile underfills the grid on small input gradients.
        "conv 64 32 14 64 5 1 2 1",
        "conv 8 9 11 17 5 1 2 0",
        "conv 16 32 16 64 5 1 1 0",
    ],
    "wgrad_blocks_per_sm": [
        "conv 64 32 14 64 5 1 2 2",
        "conv 64 32 14 64 3 1 1 2",
        "conv 32 32 16 64 3 1 1 2",
    ],
    "wgrad_min_tiles": [
        "conv 8 16 14 32 3 1 1 2",
        "conv 8 16 16 32 5 1 2 2",
        # Extra splits for small batches can slow a larger reduction.
        "conv 64 32 14 64 3 1 1 2",
        "conv 8 16 15 32 5 1 2 2",
    ],
}

# The 1.1 tail becomes a control. Keep a distinct non-OI shape for validation.
FAMILY_CASES = {
    "rgb3_forward": [
        "conv 16 3 64 32 3 1 1 0",
        "conv 7 3 224 64 3 1 1 0",
        "conv 32 3 128 16 3 1 1 0",
    ],
    "rgb3_wgrad": [
        "conv 32 3 64 32 3 1 1 2",
        "conv 7 3 224 64 3 1 1 2",
        "conv 32 3 128 16 3 1 1 2",
    ],
    "pool2_relu_backward": [
        "conv 7 16 224 16 2 2 0 3",
        "conv 32 32 64 32 2 2 0 3",
        "conv 16 64 48 64 2 2 0 3",
    ],
}
GROUPS = {key: shapes + FAMILY_CASES.get(key, []) for key, shapes in GROUPS_1_1.items()}
