# MLU-OPS v1.8.1本地迁移清单

基线tag为 `self-implemented-migration` ，上游提交为 `9b0c8565f28ba8313cf0e6895133f3c69c305dd3` 。

MLU580-X4上的77个算子、930个用例均通过正确性检查。37个算子移植了官方BANG C内核，23个混合使用官方内核和本地实现，另17个因上游对应路径依赖CNNL、未找到公开计算内核，仍保留自实现。 首批试点abs、sqrt和div计入官方内核移植。详见 [official01测试归档](results/archive/official01/README.md) 。

官方设备代码保留上游许可和格式，入口适配当前用例。构建需使用固定版本的上游头文件，运行时不链接算子库。混合移植中的清零、转置、排序、坐标处理等步骤使用本地实现。保留自实现表示上游对应路径依赖CNNL，未找到可移植的公开计算内核。

|算子|配置数|状态|说明|
|---|---:|---|---|
| [abs](abs/mlu_/kernel.mlu) |15|官方内核移植|修正FP16双缓冲偏移|
| [active_rotated_filter_forward](active_rotated_filter_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [adam_w](adam_w/mlu_/kernel.mlu) |12|官方内核移植||
| [ball_query](ball_query/mlu_/kernel.mlu) |12|官方内核移植||
| [bbox_overlaps](bbox_overlaps/mlu_/kernel.mlu) |12|官方内核移植||
| [border_align_backward](border_align_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [border_align_forward](border_align_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [box_iou_rotated](box_iou_rotated/mlu_/kernel.mlu) |12|官方内核移植||
| [carafe_backward](carafe_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [carafe_forward](carafe_forward/mlu_/kernel.mlu) |12|官方内核移植|按现有用例使用单个空间分块|
| [dcn_backward_data](dcn_backward_data/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [dcn_backward_weight](dcn_backward_weight/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [dcn_forward](dcn_forward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [deform_roi_pool_backward](deform_roi_pool_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [deform_roi_pool_forward](deform_roi_pool_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [diff_iou_rotated_sort_vertices_forward](diff_iou_rotated_sort_vertices_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [div](div/mlu_/kernel.mlu) |12|官方内核移植||
| [dynamic_point_to_voxel_backward](dynamic_point_to_voxel_backward/mlu_/kernel.mlu) |12|混合移植|官方索引计算，本地散射|
| [dynamic_point_to_voxel_forward](dynamic_point_to_voxel_forward/mlu_/kernel.mlu) |12|混合移植|本地坐标去重，官方归约|
| [fft](fft/mlu_/kernel.mlu) |12|混合移植|仅覆盖8至256的二次幂长度，使用本地R2C计划|
| [focal_loss_sigmoid_backward](focal_loss_sigmoid_backward/mlu_/kernel.mlu) |12|官方内核移植||
| [focal_loss_sigmoid_forward](focal_loss_sigmoid_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [generate_proposals_v2](generate_proposals_v2/mlu_/kernel.mlu) |12|混合移植|本地稳定Top-K，官方候选框计算|
| [get_indice_pairs](get_indice_pairs/mlu_/kernel.mlu) |12|混合移植|本地邻居匹配，官方索引压缩|
| [indice_convolution_backward_data](indice_convolution_backward_data/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [indice_convolution_backward_filter](indice_convolution_backward_filter/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [indice_convolution_forward](indice_convolution_forward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [lgamma](lgamma/mlu_/kernel.mlu) |12|官方内核移植||
| [log](log/mlu_/kernel.mlu) |12|官方内核移植||
| [logspace](logspace/mlu_/kernel.mlu) |12|官方内核移植||
| [masked_col2im_forward](masked_col2im_forward/mlu_/kernel.mlu) |12|混合移植|本地转置|
| [masked_im2col_forward](masked_im2col_forward/mlu_/kernel.mlu) |12|混合移植|本地转置|
| [moe_dispatch_backward_data](moe_dispatch_backward_data/mlu_/kernel.mlu) |12|官方内核移植||
| [moe_dispatch_backward_gate](moe_dispatch_backward_gate/mlu_/kernel.mlu) |12|官方内核移植||
| [moe_dispatch_forward](moe_dispatch_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [ms_deform_attn_backward](ms_deform_attn_backward/mlu_/kernel.mlu) |12|混合移植|Fast路径和本地清零|
| [ms_deform_attn_forward](ms_deform_attn_forward/mlu_/kernel.mlu) |11|官方内核移植|SmallChannel路径|
| [mutual_information_backward](mutual_information_backward/mlu_/kernel.mlu) |12|混合移植|默认分块路径和本地清零|
| [mutual_information_forward](mutual_information_forward/mlu_/kernel.mlu) |12|官方内核移植|默认分块路径|
| [nms](nms/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [nms_rotated](nms_rotated/mlu_/kernel.mlu) |12|官方内核移植||
| [points_in_boxes](points_in_boxes/mlu_/kernel.mlu) |12|官方内核移植||
| [poly_nms](poly_nms/mlu_/kernel.mlu) |12|官方内核移植||
| [prior_box](prior_box/mlu_/kernel.mlu) |12|官方内核移植||
| [psamask_backward](psamask_backward/mlu_/kernel.mlu) |12|官方内核移植||
| [psamask_forward](psamask_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [psroipool_backward](psroipool_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [psroipool_forward](psroipool_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [roi_align_backward](roi_align_backward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [roi_align_rotated_backward](roi_align_rotated_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [roi_align_rotated_forward](roi_align_rotated_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [roi_crop_backward](roi_crop_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [roi_crop_forward](roi_crop_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [roi_pooling_backward](roi_pooling_backward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [roi_pooling_forward](roi_pooling_forward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [roialign_forward](roialign_forward/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [roiaware_pool3d_backward](roiaware_pool3d_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [roiaware_pool3d_forward](roiaware_pool3d_forward/mlu_/kernel.mlu) |12|混合移植|本地转置|
| [roipoint_pool3d](roipoint_pool3d/mlu_/kernel.mlu) |12|混合移植|本地转置|
| [rotated_feature_align_backward](rotated_feature_align_backward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [rotated_feature_align_forward](rotated_feature_align_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [sqrt](sqrt/mlu_/kernel.mlu) |16|官方内核移植||
| [sqrt_backward](sqrt_backward/mlu_/kernel.mlu) |12|官方内核移植||
| [sync_batch_norm_backward_elemt](sync_batch_norm_backward_elemt/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [sync_batchnorm_backward_elemt_v2](sync_batchnorm_backward_elemt_v2/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [sync_batchnorm_backward_reduce](sync_batchnorm_backward_reduce/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [sync_batchnorm_elemt](sync_batchnorm_elemt/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [sync_batchnorm_gather_stats_with_counts](sync_batchnorm_gather_stats_with_counts/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [sync_batchnorm_stats](sync_batchnorm_stats/mlu_/kernel.mlu) |12|保留自实现|CNNL|
| [three_interpolate_backward](three_interpolate_backward/mlu_/kernel.mlu) |12|官方内核移植||
| [three_interpolate_forward](three_interpolate_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [three_nn_forward](three_nn_forward/mlu_/kernel.mlu) |12|混合移植|本地转置|
| [tin_shift_backward](tin_shift_backward/mlu_/kernel.mlu) |12|官方内核移植||
| [tin_shift_forward](tin_shift_forward/mlu_/kernel.mlu) |12|官方内核移植||
| [voxel_pooling_forward](voxel_pooling_forward/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [voxelization](voxelization/mlu_/kernel.mlu) |12|混合移植|本地初始化|
| [yolo_box](yolo_box/mlu_/kernel.mlu) |12|混合移植|本地初始化|
