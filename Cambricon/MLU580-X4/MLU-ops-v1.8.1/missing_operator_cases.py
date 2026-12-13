"""Seed cases for the v1.8.1 executors shipped without public fixtures."""

from generate_cases import CPU_DIFF, SEED, tensor


def random_input(name, shape, dtype="FLOAT", lower=0.125):
    return tensor("input", name, shape, dtype, random=(SEED, lower, 1))


def adam_cases():
    for size in (512, 2048):
        types = ("FLOAT", "BFLOAT16", "FLOAT", "FLOAT", "BFLOAT16")
        names = ("param", "param_h", "momentum", "velocity", "grad")
        inputs = [random_input(name, [size], dtype) for name, dtype in zip(names, types)]
        outputs = [tensor("output", name, [size], dtype) for name, dtype in zip(names[:4], types)]
        params = ("adamw_param { lr: 0.01 beta1: 0.9 beta2: 0.999 bias1: 0.1 "
                  "bias2: 0.001 epsilon: 1e-8 weight_decay: 0.01 scale: 1 }")
        yield "adam_w", f"adam_w_fp32_bf16_n{size}", [*inputs, *outputs, params]


def sparse_convolution_cases():
    for size in (32, 128):
        ci, co = 8, 16
        filter_shape = [1, 1, 1, ci, co]
        # One offset with unique, matching input and output indices.
        pairs = tensor("input", "indice_pairs", [1, 2, size], "INT32", values=list(range(size)) * 2)
        features = random_input("features", [size, ci], lower=-1)
        filters = random_input("filters", filter_shape, lower=-1)
        output_grad = random_input("output_grad", [size, co], lower=-1)
        yield "indice_convolution_forward", f"indice_convolution_forward_n{size}_ci{ci}_co{co}", [
            features, filters, pairs, tensor("output", "features_out", [size, co], "FLOAT"),
            f"indice_convolution_forward_param {{ num_active_out: {size} indice_num: {size} }}",
        ]
        # The GTest CPU reference reads H from the filter descriptor's layout.
        yield "indice_convolution_backward_filter", f"indice_convolution_backward_filter_n{size}_ci{ci}_co{co}", [
            features, output_grad, pairs, tensor("output", "filters_grad", [1, 1, ci, co], "FLOAT", layout="HWCN"),
            f"indice_convolution_backward_param {{ indice_num: {size} }}",
        ]


def voxel_pooling_cases():
    for points in (32, 128):
        channels, grid = 8, 16
        coords = [coord for index in range(points) for coord in (index % grid, index // grid, 0)]
        yield "voxel_pooling_forward", f"voxel_pooling_forward_p{points}_c{channels}", [
            tensor("input", "geom_xyz", [1, points, 3], "INT32", values=coords),
            random_input("input_features", [1, points, channels]),
            tensor("output", "output_features", [1, grid, grid, channels], "FLOAT"),
            tensor("output", "pos_memo", [1, points, 3], "INT32"),
            f"voxel_pooling_forward_param {{ batch_size: 1 num_points: {points} num_channels: {channels} "
            f"num_voxel_x: {grid} num_voxel_y: {grid} num_voxel_z: 1 }}",
        ]


def voxelization_cases():
    for points in (32, 128):
        width, max_points = 8, 4
        max_voxels = points // 2
        # Two points per voxel, away from cell boundaries.
        coords = [coord for index in range(points) for coord in (
            (index // 2) % width + (0.25 if index % 2 == 0 else 0.75),
            (index // 2) // width + 0.25, 0.25, 1,
        )]
        yield "voxelization", f"voxelization_p{points}_v{max_voxels}", [
            tensor("input", "points", [points, 4], "FLOAT", values=coords),
            tensor("input", "voxel_size", [3], "FLOAT", values=[1, 1, 1]),
            tensor("input", "coors_range", [6], "FLOAT", values=[0, 0, 0, width, width, 1]),
            tensor("output", "voxels", [max_voxels, max_points, 4], "FLOAT"),
            tensor("output", "coors", [max_voxels, 3], "INT32"),
            tensor("output", "num_points_per_voxel", [max_voxels], "INT32"),
            tensor("output", "voxel_num", [1], "INT32"),
            f"voxelization_param {{ max_points: {max_points} max_voxels: {max_voxels} ndim: 3 deterministic: true }}",
        ]


def seed_cases():
    for generate in (adam_cases, sparse_convolution_cases, voxel_pooling_cases, voxelization_cases):
        for operator, case_id, blocks in generate():
            data = "\n".join((f'op_name: "{operator}"', *blocks, CPU_DIFF, "")).encode("utf-8")
            yield operator, case_id, data
