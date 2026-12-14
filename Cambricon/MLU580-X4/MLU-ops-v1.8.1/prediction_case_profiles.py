"""Shape and parameter sweeps for the 73 remaining v1.8.1 GTest operators."""

import math


SIZES = (8, 16, 32, 64, 128, 256)
CHANNELS = (4, 8, 16, 32, 64, 128)
VECTOR_SIZES = (257, 4096, 16384, 65536, 262144, 1048576)
DATA_FIELDS = ("value_f", "value_i", "value_l", "value_h", "value_ui", "value_ul", "path")


def enum(message, field, name):
    return message.DESCRIPTOR.fields_by_name[field].enum_type.values_by_name[name].number


def literal(tensor, values):
    for field in DATA_FIELDS:
        tensor.ClearField(field)
    tensor.ClearField("random_data")
    dtype = tensor.DESCRIPTOR.fields_by_name["dtype"].enum_type.values_by_number[tensor.dtype].name
    field = "value_l" if dtype in {"DTYPE_INT32", "DTYPE_INT64", "DTYPE_BOOL"} else "value_f"
    getattr(tensor, field).extend(values)


def reshape(tensor, shape):
    """Resize explicit data deterministically and preserve complete trailing rows."""
    previous = [list(getattr(tensor, field)) for field in DATA_FIELDS[:6]]
    tensor.shape.dims[:] = shape
    tensor.shape.ClearField("dim_stride")
    for field, values in zip(DATA_FIELDS[:6], previous):
        if values:
            count = math.prod(shape)
            getattr(tensor, field)[:] = (values * math.ceil(count / len(values)))[:count]


def random_tensor(tensor, shape, lower=0.125, upper=0.875):
    reshape(tensor, shape)
    for field in DATA_FIELDS:
        tensor.ClearField(field)
    random = tensor.random_data
    random.seed = 23
    random.lower_bound = lower
    random.upper_bound = upper
    random.distribution = enum(random, "distribution", "UNIFORM")


def parameter(node):
    return next(value for field, value in node.ListFields()
                if field.name.endswith("_param") and field.name not in {"test_param", "handle_param"})


def set_dtype(node, name):
    for tensor in (*node.input, *node.output):
        old = tensor.DESCRIPTOR.fields_by_name["dtype"].enum_type.values_by_number[tensor.dtype].name
        if old in {"DTYPE_FLOAT", "DTYPE_HALF"}:
            tensor.dtype = enum(tensor, "dtype", name)


def roi_coordinates(tensor, rotated=False):
    width = 6 if rotated else 5
    count = tensor.shape.dims[0]
    row = [0, 4, 4, 4, 4, 0] if rotated else [0, 1, 1, 6, 6]
    reshape(tensor, [count, width])
    literal(tensor, row * count)


def unary(node, index):
    size = VECTOR_SIZES[index // 2]
    for tensor in (*node.input, *node.output):
        random_tensor(tensor, [size])
    set_dtype(node, "DTYPE_FLOAT" if index % 2 == 0 else "DTYPE_HALF")


def point_ops(node, index):
    size, batch = SIZES[index // 2], 1 + index % 2
    op = node.op_name
    if op == "ball_query":
        samples = min(size, 16)
        random_tensor(node.input[0], [batch, size, 3])
        random_tensor(node.input[1], [batch, size * 2, 3])
        reshape(node.output[0], [batch, size, samples])
        node.ball_query_param.nsample = samples
    elif op == "points_in_boxes":
        random_tensor(node.input[0], [batch, size, 3])
        random_tensor(node.input[1], [batch, 4 + index % 2 * 4, 7])
        reshape(node.output[0], [batch, size])
    elif op == "three_nn_forward":
        random_tensor(node.input[0], [batch, size, 3])
        random_tensor(node.input[1], [batch, max(4, size // 2), 3])
        for tensor in node.output:
            reshape(tensor, [batch, size, 3])
    else:
        channels, source_points = 8 + 8 * (index % 2), max(4, size // 2)
        backward = op.endswith("backward")
        random_tensor(node.input[0], [1, channels, size if backward else source_points])
        reshape(node.input[1], [1, size, 3])
        literal(node.input[1], [item % source_points for item in range(size * 3)])
        random_tensor(node.input[2], [1, size, 3], lower=0, upper=1 / 3)
        reshape(node.output[0], [1, channels, source_points if backward else size])


def box_ops(node, index):
    size = SIZES[index // 2]
    if node.op_name == "bbox_overlaps":
        for tensor, count in ((node.input[0], size), (node.input[1], size * 2)):
            reshape(tensor, [count, 4])
            literal(tensor, [v for i in range(count) for v in (i % 8, i // 8, i % 8 + 4, i // 8 + 4)])
        reshape(node.output[0], [size, size * 2])
        node.bbox_overlaps_param.aligned = False
        node.bbox_overlaps_param.mode = index % 2
    elif node.op_name == "box_iou_rotated":
        reshape(node.input[0], [size, 5])
        reshape(node.input[1], [size, 5])
        node.box_iou_rotated_param.aligned = bool(index % 2)
        reshape(node.output[0], [size] if index % 2 else [size, size])
    elif node.op_name == "poly_nms":
        reshape(node.input[0], [size, 9])
        boxes = [v for i in range(size) for v in (
            4 * i, 0, 4 * i + 2, 0, 4 * i + 2, 2, 4 * i, 2, (size - i) / size,
        )]
        literal(node.input[0], boxes)
        reshape(node.output[0], [size])
        reshape(node.output[1], [1])
        node.poly_nms_param.iou_threshold = 0.3 if index % 2 else 0.5
    else:
        # Axis-aligned boxes with unique scores and two overlap regimes.
        group = 1 if index % 2 == 0 else 4
        boxes = [v for i in range(size) for v in (i // group * 4, 0, i // group * 4 + 2, 2)]
        reshape(node.input[0], [size, 4])
        literal(node.input[0], boxes)
        reshape(node.input[1], [size])
        literal(node.input[1], [(size - i) / size for i in range(size)])
        reshape(node.output[0], [size])
        reshape(node.output[1], [1])
        node.nms_param.max_output_boxes = size


def carafe(node, index):
    channels, scale = CHANNELS[index // 2], 2 + index % 2
    p = node.carafe_param
    p.group_size, p.scale_factor, p.kernel_size = 1, scale, 3
    random_tensor(node.input[0], [1, 4, 4, channels])
    random_tensor(node.input[1], [1, 4 * scale, 4 * scale, 9])
    if node.op_name.endswith("backward"):
        random_tensor(node.input[2], [1, 4 * scale, 4 * scale, channels])
        reshape(node.output[0], [1, 4, 4, channels])
        reshape(node.output[1], [1, 4 * scale, 4 * scale, 9])
    else:
        reshape(node.output[0], [1, 4 * scale, 4 * scale, channels])


def dcn(node, index):
    channels, side = CHANNELS[index // 2], 4 + 4 * (index % 2)
    p = node.dcn_param
    p.conv_group, p.deformable_group, p.im2col_step = 1, 1, 1
    for tensor in (*node.input, *node.output):
        name = tensor.id
        if "offset" in name:
            shape = [1, side, side, 18]
        elif "mask" in name:
            shape = [1, side, side, 9]
        elif "weight" in name:
            shape = [channels, 3, 3, channels]
        elif "bias" in name:
            shape = [channels]
        else:
            shape = [1, side, side, channels]
        random_tensor(tensor, shape)


def roi_pool(node, index):
    channels = CHANNELS[index // 2]
    op = node.op_name
    rotated = "rotated" in op
    for tensor in (*node.input, *node.output):
        if len(tensor.shape.dims) == 4:
            shape = list(tensor.shape.dims)
            shape[-1] = channels
            # Keep spatial extents and ROI coordinates consistent.
            random_tensor(tensor, shape) if tensor in node.input and tensor.dtype in {1, 2} else reshape(tensor, shape)
    roi_index = 1
    roi_coordinates(node.input[roi_index], rotated)
    p = parameter(node)
    if hasattr(p, "sampling_ratio"):
        p.sampling_ratio = 1 + index % 2
    if hasattr(p, "sample_ratio"):
        p.sample_ratio = 1 + index % 2
    if hasattr(p, "aligned"):
        p.aligned = bool(index % 2)
    if hasattr(p, "spatial_scale"):
        p.spatial_scale = 1.0 if index % 2 else 0.5
    if op == "roi_pooling_backward":
        # Each argmax must belong to its ROI pooling bin, as in a real forward pass.
        batch, pooled_h, pooled_w, channels = node.input[2].shape.dims
        height, width = node.output[0].shape.dims[1:3]
        scale = p.spatial_scale
        # Choose integer-scaled endpoints and cover the complete input image.
        literal(node.input[1], [0, 0, 0, (width - 1) / scale, (height - 1) / scale] * batch)
        positions = [
            (math.floor(ph * height / pooled_h) * width + math.floor(pw * width / pooled_w))
            for _ in range(batch) for ph in range(pooled_h) for pw in range(pooled_w) for _ in range(channels)
        ]
        literal(node.input[2], positions)


def deform_roi(node, index):
    channels = CHANNELS[index // 2]
    backward = node.op_name.endswith("backward")
    p = parameter(node)
    p.sampling_ratio = 1 + index % 2
    p.spatial_scale = 1.0
    feature = node.input[1] if backward else node.input[0]
    random_tensor(feature, [1, 8, 8, channels])
    roi_coordinates(node.input[2] if backward else node.input[1])
    if backward:
        random_tensor(node.input[0], [1, p.pooled_height, p.pooled_width, channels])
        reshape(node.output[0], [1, 8, 8, channels])
    else:
        reshape(node.output[0], [1, p.pooled_height, p.pooled_width, channels])


def focal(node, index):
    size, classes = SIZES[index // 2], 8 + 8 * (index % 2)
    random_tensor(node.input[0], [size, classes])
    reshape(node.input[1], [size])
    literal(node.input[1], [i % classes for i in range(size)])
    if len(node.input) == 3:
        random_tensor(node.input[2], [classes])
    reshape(node.output[0], [size, classes])


def sparse(node, index):
    size, ci, co = SIZES[index // 2], 8 + 8 * (index % 2), 16
    op = node.op_name
    p = parameter(node)
    p.indice_num[:] = [size]
    p.inverse, p.sub_m = 0, 0
    if op.endswith("backward_data"):
        random_tensor(node.input[0], [size, co])
        random_tensor(node.input[1], [1, 1, ci, co])
        node.input[1].layout = enum(node.input[1], "layout", "LAYOUT_HWCN")
        reshape(node.output[0], [size, ci])
    elif op.endswith("backward_filter"):
        random_tensor(node.input[0], [size, ci])
        random_tensor(node.input[1], [size, co])
        reshape(node.output[0], [1, 1, ci, co])
        node.output[0].layout = enum(node.output[0], "layout", "LAYOUT_HWCN")
    else:
        random_tensor(node.input[0], [size, ci])
        random_tensor(node.input[1], [1, 1, 1, ci, co])
        p.num_active_out = size
        reshape(node.output[0], [size, co])
    reshape(node.input[2], [1, 2, size])
    literal(node.input[2], list(range(size)) * 2)


def moe(node, index):
    size, hidden, experts = SIZES[index // 2], 16 + 16 * (index % 2), 2
    p = parameter(node)
    p.samples, p.hidden, p.capacity, p.num_experts = size, hidden, size, experts
    for tensor in (*node.input, *node.output):
        if tensor.id in {"indices", "locations"}:
            reshape(tensor, [size])
            literal(tensor, [i % experts if tensor.id == "indices" else i // experts for i in range(size)])
        elif tensor.id in {"gates", "grad_gates"}:
            random_tensor(tensor, [size])
        elif tensor.id in {"dispatch", "output"}:
            random_tensor(tensor, [size * experts, hidden])
        else:
            random_tensor(tensor, [size, hidden])


def sync_batchnorm(node, index):
    channels, side = CHANNELS[index // 2], 4 + 4 * (index % 2)
    for tensor in (*node.input, *node.output):
        if len(tensor.shape.dims) == 4:
            random_tensor(tensor, [2, side, side, channels])
        elif tensor.id in {"count", "count_all"}:
            reshape(tensor, list(tensor.shape.dims))
            literal(tensor, [2 * side * side] * math.prod(tensor.shape.dims))
        elif len(tensor.shape.dims) == 2:
            random_tensor(tensor, [tensor.shape.dims[0], channels])
        else:
            random_tensor(tensor, [channels])


def voxel_ops(node, index):
    size, channels = SIZES[index // 2], 4 + 4 * (index % 2)
    op = node.op_name
    if op == "voxelization":
        max_points = 2 + 2 * (index % 2)
        grid = math.ceil(math.sqrt(size))
        reshape(node.input[0], [size, 4])
        literal(node.input[0], [v for i in range(size) for v in (i % grid + .25, i // grid + .25, .25, 1)])
        literal(node.input[2], [0, 0, 0, grid, grid, 1])
        node.voxelization_param.max_voxels = size
        node.voxelization_param.max_points = max_points
        for t, shape in zip(node.output, ([size, max_points, 4], [size, 3], [size], [1])):
            reshape(t, shape)
    elif op == "voxel_pooling_forward":
        grid = math.ceil(math.sqrt(size))
        p = node.voxel_pooling_forward_param
        p.num_points, p.num_channels, p.num_voxel_x, p.num_voxel_y = size, channels, grid, grid
        reshape(node.input[0], [1, size, 3])
        literal(node.input[0], [v for i in range(size) for v in (i % grid, i // grid, 0)])
        random_tensor(node.input[1], [1, size, channels])
        reshape(node.output[0], [1, grid, grid, channels])
        reshape(node.output[1], [1, size, 3])
    elif op == "dynamic_point_to_voxel_forward":
        random_tensor(node.input[0], [size, channels])
        reshape(node.input[1], [size, 3])
        literal(node.input[1], [v for i in range(size) for v in (0, 0, i)])
        shapes = ([size, channels], [size, 3], [size], [size], [1])
        for t, shape in zip(node.output, shapes):
            reshape(t, shape)
    else:
        # One point per voxel gives a consistent MAX-reduction backward input.
        shapes = ([size, channels], [size, channels], [size, channels], [size], [size], [1])
        for tensor, shape in zip(node.input, shapes):
            reshape(tensor, shape)
        features = [(i % 31 + 1) / 32 for i in range(size * channels)]
        literal(node.input[0], [1] * (size * channels))
        literal(node.input[1], features)
        literal(node.input[2], features)
        literal(node.input[3], list(range(size)))
        literal(node.input[4], [1] * size)
        literal(node.input[5], [size])
        reshape(node.output[0], [size, channels])


def configure(node, index):
    """Apply one of twelve deterministic, operator-specific configurations."""
    op = node.op_name
    if op in {"div", "lgamma", "log", "sqrt_backward"}:
        unary(node, index)
    elif op == "adam_w":
        for t in (*node.input, *node.output):
            random_tensor(t, [VECTOR_SIZES[index // 2]])
        node.adamw_param.weight_decay = 0.01 if index % 2 else 0
    elif op in {"ball_query", "points_in_boxes", "three_nn_forward", "three_interpolate_forward", "three_interpolate_backward"}:
        point_ops(node, index)
    elif op in {"bbox_overlaps", "box_iou_rotated", "poly_nms", "nms"}:
        box_ops(node, index)
    elif op.startswith("carafe_"):
        carafe(node, index)
    elif op.startswith("dcn_"):
        dcn(node, index)
    elif op in {"roi_align_backward", "roi_align_rotated_forward", "roi_align_rotated_backward", "roi_pooling_forward", "roi_pooling_backward", "roialign_forward"}:
        roi_pool(node, index)
    elif op.startswith("deform_roi_pool_"):
        deform_roi(node, index)
    elif op.startswith("focal_loss_"):
        focal(node, index)
    elif op.startswith("indice_convolution_"):
        sparse(node, index)
    elif op.startswith("moe_dispatch_"):
        moe(node, index)
    elif op.startswith(("sync_batchnorm_", "sync_batch_norm_")):
        sync_batchnorm(node, index)
    elif op in {"voxelization", "voxel_pooling_forward", "dynamic_point_to_voxel_forward", "dynamic_point_to_voxel_backward"}:
        voxel_ops(node, index)
    else:
        configure_other(node, index)


def configure_other(node, index):
    op = node.op_name
    size, channels = SIZES[index // 2], CHANNELS[index // 2]
    if op == "active_rotated_filter_forward":
        shape = list(node.input[0].shape.dims)
        shape[1] = channels * (1 + index % 2 * 2)
        random_tensor(node.input[0], shape)
        shape = list(node.output[0].shape.dims)
        shape[1] = node.input[0].shape.dims[1]
        reshape(node.output[0], shape)
    elif op.startswith("border_align_"):
        backward = op.endswith("backward")
        p = node.border_align_param
        p.pool_size = 4 + 4 * (index % 2)
        for t in (*node.input, *node.output):
            if len(t.shape.dims) == 4:
                shape = list(t.shape.dims)
                is_feature = (backward and t is node.output[0]) or (not backward and t is node.input[0])
                shape[-1] = 4 * channels if is_feature else channels
                random_tensor(t, shape) if t.dtype in {1, 2} else reshape(t, shape)
        if backward:
            random_tensor(node.input[2], list(node.input[2].shape.dims), lower=0, upper=p.pool_size)
    elif op == "diff_iou_rotated_sort_vertices_forward":
        for t in (*node.input, *node.output):
            shape = list(t.shape.dims)
            shape[1] = size + index % 2
            reshape(t, shape)
    elif op == "fft":
        n = (8, 16, 32, 64, 128, 256)[index // 2]
        random_tensor(node.input[0], [1 + index % 2, n])
        reshape(node.output[0], [1 + index % 2, n // 2 + 1])
        node.fft_param.n[:] = [n]
    elif op == "generate_proposals_v2":
        p = node.generate_proposals_v2_param
        p.nms_thresh = (.1, .2, .3, .4, .5, .6)[index // 2]
        p.min_size = .1 if index % 2 else 1
    elif op == "get_indice_pairs":
        # Unique, in-range integer coordinates in submanifold mode.
        p = node.get_indice_pairs_param
        shape = [size + index % 2 * 4, 4]
        reshape(node.input[0], shape)
        literal(node.input[0], [v for i in range(shape[0]) for v in (0, 1, 1, i)])
        p.batch = 1
        p.input_space[:] = [4, 4, shape[0] + 2]
        p.output_space[:] = p.input_space
        for t, dims in zip(node.output, (shape, [27, 2, shape[0]], [27])):
            reshape(t, dims)
    elif op == "logspace":
        steps = VECTOR_SIZES[index // 2]
        reshape(node.output[0], [steps])
        node.logspace_param.steps = steps
        node.logspace_param.base = 2 if index % 2 else 10
    elif op == "masked_col2im_forward":
        random_tensor(node.input[0], [channels * (1 + index % 2 * 2), node.input[0].shape.dims[1]])
        shape = list(node.output[0].shape.dims)
        shape[1] = node.input[0].shape.dims[0]
        reshape(node.output[0], shape)
    elif op == "masked_im2col_forward":
        shape = list(node.input[0].shape.dims)
        shape[1] = channels * (1 + index % 2 * 2)
        random_tensor(node.input[0], shape)
        shape = list(node.output[0].shape.dims)
        shape[0] = node.input[0].shape.dims[1] * node.masked_im2col_forward_param.kernel_h * node.masked_im2col_forward_param.kernel_w
        reshape(node.output[0], shape)
    elif op == "ms_deform_attn_backward":
        for t in (*node.input, *node.output):
            shape = list(t.shape.dims)
            if len(shape) == 6 or (len(shape) == 5 and t.id == "attn_weight") or t.id in {"grad_output", "grad_attn_weight"}:
                shape[1] = size + index % 2 * 4
                random_tensor(t, shape, lower=.1, upper=.9) if t.dtype in {1, 2} else reshape(t, shape)
    elif op.startswith("mutual_information_"):
        backward = op.endswith("backward")
        s, t = size, size + index % 2 * 8
        shapes = ([1, s, t + 1], [1, s + 1, t], [1, 4], [1, s + 1, t + 1], [1])
        for tensor, shape in zip(node.input, shapes):
            random_tensor(tensor, shape, lower=-2, upper=-.1) if tensor.dtype == 2 else reshape(tensor, shape)
        literal(node.input[2], [0, 0, s, t])
        if backward:
            for tensor, shape in zip(node.output, ([1], shapes[0], shapes[1])):
                reshape(tensor, shape)
        else:
            reshape(node.output[0], shapes[3])
    elif op == "prior_box":
        p = node.prior_box_param
        p.height, p.width = 2 + index // 2, 2 + index % 2
        p.step_h, p.step_w = p.im_height / p.height, p.im_width / p.width
        for tensor in node.output:
            shape = list(tensor.shape.dims)
            shape[:2] = [p.height, p.width]
            reshape(tensor, shape)
    elif op.startswith("psamask_"):
        p = parameter(node)
        p.h_mask, p.w_mask, p.psa_type = 3, 3, index % 2
        shapes = ([1 + index // 2, 4, 4, 9], [1 + index // 2, 4, 4, 16])
        if op.endswith("backward"):
            shapes = shapes[::-1]
        random_tensor(node.input[0], shapes[0])
        reshape(node.output[0], shapes[1])
    elif op.startswith("psroipool_"):
        p = parameter(node)
        p.output_dim = channels
        p.spatial_scale = 0.5 if index % 2 else 1
        backward = op.endswith("backward")
        roi_coordinates(node.input[2] if backward else node.input[1])
        for tensor in (*node.input, *node.output):
            if len(tensor.shape.dims) == 4:
                shape = list(tensor.shape.dims)
                feature = (backward and tensor is node.output[0]) or (not backward and tensor is node.input[0])
                shape[-1] = channels * p.pooled_height * p.pooled_width if feature else channels
                random_tensor(tensor, shape) if tensor.dtype in {1, 2} else reshape(tensor, shape)
        if backward:
            literal(node.input[1], [i % (p.pooled_height * p.pooled_width * channels)
                                    for i in range(math.prod(node.input[1].shape.dims))])
    elif op.startswith("roi_crop_"):
        for tensor in (node.input[0], node.output[0]):
            shape = list(tensor.shape.dims)
            shape[-1] = channels * (1 + index % 2 * 2)
            random_tensor(tensor, shape)
    elif op.startswith("roiaware_pool3d_"):
        p = parameter(node)
        p.channels = channels * (1 + index % 2 * 2)
        tensors = [node.input[1], node.input[2], node.output[0]] if op.endswith("backward") else [node.input[2], node.output[0], node.output[2]]
        for tensor in tensors:
            shape = list(tensor.shape.dims)
            shape[-1] = p.channels
            reshape(tensor, shape)
    elif op == "roipoint_pool3d":
        random_tensor(node.input[0], [1, size * 4, 3])
        random_tensor(node.input[1], [1, size * 4, 8])
        random_tensor(node.input[2], [1, 4, 7])
        node.roipoint_pool3d_param.num_sampled_points = 16 + 16 * (index % 2)
        reshape(node.output[0], [1, 4, node.roipoint_pool3d_param.num_sampled_points, 11])
        reshape(node.output[1], [1, 4])
    elif op.startswith("rotated_feature_align_"):
        for tensor in (node.input[0], node.output[0]):
            shape = list(tensor.shape.dims)
            shape[-1] = channels
            random_tensor(tensor, shape)
        parameter(node).points = 1 if index % 2 == 0 else 5
    elif op.startswith("tin_shift_"):
        for tensor in (node.input[0], node.output[0]):
            shape = list(tensor.shape.dims)
            shape[-1] = size + index % 2 * 4
            random_tensor(tensor, shape)
    elif op == "yolo_box":
        side = 2 + index // 2
        random_tensor(node.input[0], [3, 35, side, side])
        for tensor in node.output:
            shape = list(tensor.shape.dims)
            shape[-1] = side * side
            reshape(tensor, shape)
        node.yolo_box_param.conf_thresh = .1 if index % 2 else .5
    else:
        raise ValueError(f"No prediction sweep is defined for {op}")
