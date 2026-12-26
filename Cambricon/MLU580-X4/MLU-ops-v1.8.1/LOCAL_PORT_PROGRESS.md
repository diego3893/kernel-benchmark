# 本轮源码迁移进度

仅统计实现文件和原有配置。新增项均未编译、未测试。

| 新增算子 | 原有配置数 | 自实现 | 官方 | 参考 |
|---|---:|---|---|---|
| active_rotated_filter_forward | 12 | [BANG C](active_rotated_filter_forward/mlu_/kernel.mlu) | [MLU-OPS](active_rotated_filter_forward/official_/kernel.cpp) | [PyTorch](active_rotated_filter_forward/torch_/ref.py) |
| adam_w | 12 | [BANG C](adam_w/mlu_/kernel.mlu) | [MLU-OPS](adam_w/official_/kernel.cpp) | [PyTorch](adam_w/torch_/ref.py) |
| ball_query | 12 | [BANG C](ball_query/mlu_/kernel.mlu) | [MLU-OPS](ball_query/official_/kernel.cpp) | [PyTorch](ball_query/torch_/ref.py) |
| bbox_overlaps | 12 | [BANG C](bbox_overlaps/mlu_/kernel.mlu) | [MLU-OPS](bbox_overlaps/official_/kernel.cpp) | [PyTorch](bbox_overlaps/torch_/ref.py) |
| border_align_backward | 12 | [BANG C](border_align_backward/mlu_/kernel.mlu) | [MLU-OPS](border_align_backward/official_/kernel.cpp) | [PyTorch](border_align_backward/torch_/ref.py) |
| border_align_forward | 12 | [BANG C](border_align_forward/mlu_/kernel.mlu) | [MLU-OPS](border_align_forward/official_/kernel.cpp) | [PyTorch](border_align_forward/torch_/ref.py) |
| box_iou_rotated | 12 | [BANG C](box_iou_rotated/mlu_/kernel.mlu) | [MLU-OPS](box_iou_rotated/official_/kernel.cpp) | [PyTorch](box_iou_rotated/torch_/ref.py) |
| carafe_backward | 12 | [BANG C](carafe_backward/mlu_/kernel.mlu) | [MLU-OPS](carafe_backward/official_/kernel.cpp) | [PyTorch](carafe_backward/torch_/ref.py) |
| carafe_forward | 12 | [BANG C](carafe_forward/mlu_/kernel.mlu) | [MLU-OPS](carafe_forward/official_/kernel.cpp) | [PyTorch](carafe_forward/torch_/ref.py) |
| deform_roi_pool_backward | 12 | [BANG C](deform_roi_pool_backward/mlu_/kernel.mlu) | [MLU-OPS](deform_roi_pool_backward/official_/kernel.cpp) | [PyTorch](deform_roi_pool_backward/torch_/ref.py) |
| deform_roi_pool_forward | 12 | [BANG C](deform_roi_pool_forward/mlu_/kernel.mlu) | [MLU-OPS](deform_roi_pool_forward/official_/kernel.cpp) | [PyTorch](deform_roi_pool_forward/torch_/ref.py) |
| diff_iou_rotated_sort_vertices_forward | 12 | [BANG C](diff_iou_rotated_sort_vertices_forward/mlu_/kernel.mlu) | [MLU-OPS](diff_iou_rotated_sort_vertices_forward/official_/kernel.cpp) | [PyTorch](diff_iou_rotated_sort_vertices_forward/torch_/ref.py) |
| div | 12 | [BANG C](div/mlu_/kernel.mlu) | [MLU-OPS](div/official_/kernel.cpp) | [PyTorch](div/torch_/ref.py) |
| dynamic_point_to_voxel_backward | 12 | [BANG C](dynamic_point_to_voxel_backward/mlu_/kernel.mlu) | [MLU-OPS](dynamic_point_to_voxel_backward/official_/kernel.cpp) | [PyTorch](dynamic_point_to_voxel_backward/torch_/ref.py) |
| dynamic_point_to_voxel_forward | 12 | [BANG C](dynamic_point_to_voxel_forward/mlu_/kernel.mlu) | [MLU-OPS](dynamic_point_to_voxel_forward/official_/kernel.cpp) | [PyTorch](dynamic_point_to_voxel_forward/torch_/ref.py) |
| fft | 12 | [BANG C](fft/mlu_/kernel.mlu) | [MLU-OPS](fft/official_/kernel.cpp) | [PyTorch](fft/torch_/ref.py) |
| focal_loss_sigmoid_backward | 12 | [BANG C](focal_loss_sigmoid_backward/mlu_/kernel.mlu) | [MLU-OPS](focal_loss_sigmoid_backward/official_/kernel.cpp) | [PyTorch](focal_loss_sigmoid_backward/torch_/ref.py) |
| focal_loss_sigmoid_forward | 12 | [BANG C](focal_loss_sigmoid_forward/mlu_/kernel.mlu) | [MLU-OPS](focal_loss_sigmoid_forward/official_/kernel.cpp) | [PyTorch](focal_loss_sigmoid_forward/torch_/ref.py) |
| generate_proposals_v2 | 12 | [BANG C](generate_proposals_v2/mlu_/kernel.mlu) | [MLU-OPS](generate_proposals_v2/official_/kernel.cpp) | [PyTorch](generate_proposals_v2/torch_/ref.py) |
| get_indice_pairs | 12 | [BANG C](get_indice_pairs/mlu_/kernel.mlu) | [MLU-OPS](get_indice_pairs/official_/kernel.cpp) | [PyTorch](get_indice_pairs/torch_/ref.py) |
| lgamma | 12 | [BANG C](lgamma/mlu_/kernel.mlu) | [MLU-OPS](lgamma/official_/kernel.cpp) | [PyTorch](lgamma/torch_/ref.py) |
| log | 12 | [BANG C](log/mlu_/kernel.mlu) | [MLU-OPS](log/official_/kernel.cpp) | [PyTorch](log/torch_/ref.py) |
| logspace | 12 | [BANG C](logspace/mlu_/kernel.mlu) | [MLU-OPS](logspace/official_/kernel.cpp) | [PyTorch](logspace/torch_/ref.py) |
| masked_col2im_forward | 12 | [BANG C](masked_col2im_forward/mlu_/kernel.mlu) | [MLU-OPS](masked_col2im_forward/official_/kernel.cpp) | [PyTorch](masked_col2im_forward/torch_/ref.py) |
| masked_im2col_forward | 12 | [BANG C](masked_im2col_forward/mlu_/kernel.mlu) | [MLU-OPS](masked_im2col_forward/official_/kernel.cpp) | [PyTorch](masked_im2col_forward/torch_/ref.py) |
| moe_dispatch_backward_data | 12 | [BANG C](moe_dispatch_backward_data/mlu_/kernel.mlu) | [MLU-OPS](moe_dispatch_backward_data/official_/kernel.cpp) | [PyTorch](moe_dispatch_backward_data/torch_/ref.py) |
| moe_dispatch_backward_gate | 12 | [BANG C](moe_dispatch_backward_gate/mlu_/kernel.mlu) | [MLU-OPS](moe_dispatch_backward_gate/official_/kernel.cpp) | [PyTorch](moe_dispatch_backward_gate/torch_/ref.py) |
| moe_dispatch_forward | 12 | [BANG C](moe_dispatch_forward/mlu_/kernel.mlu) | [MLU-OPS](moe_dispatch_forward/official_/kernel.cpp) | [PyTorch](moe_dispatch_forward/torch_/ref.py) |
| mutual_information_backward | 12 | [BANG C](mutual_information_backward/mlu_/kernel.mlu) | [MLU-OPS](mutual_information_backward/official_/kernel.cpp) | [PyTorch](mutual_information_backward/torch_/ref.py) |
| mutual_information_forward | 12 | [BANG C](mutual_information_forward/mlu_/kernel.mlu) | [MLU-OPS](mutual_information_forward/official_/kernel.cpp) | [PyTorch](mutual_information_forward/torch_/ref.py) |
| nms | 12 | [BANG C](nms/mlu_/kernel.mlu) | [MLU-OPS](nms/official_/kernel.cpp) | [PyTorch](nms/torch_/ref.py) |
| nms_rotated | 12 | [BANG C](nms_rotated/mlu_/kernel.mlu) | [MLU-OPS](nms_rotated/official_/kernel.cpp) | [PyTorch](nms_rotated/torch_/ref.py) |
| points_in_boxes | 12 | [BANG C](points_in_boxes/mlu_/kernel.mlu) | [MLU-OPS](points_in_boxes/official_/kernel.cpp) | [PyTorch](points_in_boxes/torch_/ref.py) |
| poly_nms | 12 | [BANG C](poly_nms/mlu_/kernel.mlu) | [MLU-OPS](poly_nms/official_/kernel.cpp) | [PyTorch](poly_nms/torch_/ref.py) |
| prior_box | 12 | [BANG C](prior_box/mlu_/kernel.mlu) | [MLU-OPS](prior_box/official_/kernel.cpp) | [PyTorch](prior_box/torch_/ref.py) |
| psamask_backward | 12 | [BANG C](psamask_backward/mlu_/kernel.mlu) | [MLU-OPS](psamask_backward/official_/kernel.cpp) | [PyTorch](psamask_backward/torch_/ref.py) |
| psamask_forward | 12 | [BANG C](psamask_forward/mlu_/kernel.mlu) | [MLU-OPS](psamask_forward/official_/kernel.cpp) | [PyTorch](psamask_forward/torch_/ref.py) |
| psroipool_backward | 12 | [BANG C](psroipool_backward/mlu_/kernel.mlu) | [MLU-OPS](psroipool_backward/official_/kernel.cpp) | [PyTorch](psroipool_backward/torch_/ref.py) |
| psroipool_forward | 12 | [BANG C](psroipool_forward/mlu_/kernel.mlu) | [MLU-OPS](psroipool_forward/official_/kernel.cpp) | [PyTorch](psroipool_forward/torch_/ref.py) |
| roi_align_backward | 12 | [BANG C](roi_align_backward/mlu_/kernel.mlu) | [MLU-OPS](roi_align_backward/official_/kernel.cpp) | [PyTorch](roi_align_backward/torch_/ref.py) |
| roi_align_rotated_backward | 12 | [BANG C](roi_align_rotated_backward/mlu_/kernel.mlu) | [MLU-OPS](roi_align_rotated_backward/official_/kernel.cpp) | [PyTorch](roi_align_rotated_backward/torch_/ref.py) |
| roi_align_rotated_forward | 12 | [BANG C](roi_align_rotated_forward/mlu_/kernel.mlu) | [MLU-OPS](roi_align_rotated_forward/official_/kernel.cpp) | [PyTorch](roi_align_rotated_forward/torch_/ref.py) |
| roi_crop_backward | 12 | [BANG C](roi_crop_backward/mlu_/kernel.mlu) | [MLU-OPS](roi_crop_backward/official_/kernel.cpp) | [PyTorch](roi_crop_backward/torch_/ref.py) |
| roi_crop_forward | 12 | [BANG C](roi_crop_forward/mlu_/kernel.mlu) | [MLU-OPS](roi_crop_forward/official_/kernel.cpp) | [PyTorch](roi_crop_forward/torch_/ref.py) |
| roi_pooling_backward | 12 | [BANG C](roi_pooling_backward/mlu_/kernel.mlu) | [MLU-OPS](roi_pooling_backward/official_/kernel.cpp) | [PyTorch](roi_pooling_backward/torch_/ref.py) |
| roi_pooling_forward | 12 | [BANG C](roi_pooling_forward/mlu_/kernel.mlu) | [MLU-OPS](roi_pooling_forward/official_/kernel.cpp) | [PyTorch](roi_pooling_forward/torch_/ref.py) |
| roialign_forward | 12 | [BANG C](roialign_forward/mlu_/kernel.mlu) | [MLU-OPS](roialign_forward/official_/kernel.cpp) | [PyTorch](roialign_forward/torch_/ref.py) |
| roiaware_pool3d_backward | 12 | [BANG C](roiaware_pool3d_backward/mlu_/kernel.mlu) | [MLU-OPS](roiaware_pool3d_backward/official_/kernel.cpp) | [PyTorch](roiaware_pool3d_backward/torch_/ref.py) |
| roiaware_pool3d_forward | 12 | [BANG C](roiaware_pool3d_forward/mlu_/kernel.mlu) | [MLU-OPS](roiaware_pool3d_forward/official_/kernel.cpp) | [PyTorch](roiaware_pool3d_forward/torch_/ref.py) |
| roipoint_pool3d | 12 | [BANG C](roipoint_pool3d/mlu_/kernel.mlu) | [MLU-OPS](roipoint_pool3d/official_/kernel.cpp) | [PyTorch](roipoint_pool3d/torch_/ref.py) |
| rotated_feature_align_backward | 12 | [BANG C](rotated_feature_align_backward/mlu_/kernel.mlu) | [MLU-OPS](rotated_feature_align_backward/official_/kernel.cpp) | [PyTorch](rotated_feature_align_backward/torch_/ref.py) |
| rotated_feature_align_forward | 12 | [BANG C](rotated_feature_align_forward/mlu_/kernel.mlu) | [MLU-OPS](rotated_feature_align_forward/official_/kernel.cpp) | [PyTorch](rotated_feature_align_forward/torch_/ref.py) |
| sqrt_backward | 12 | [BANG C](sqrt_backward/mlu_/kernel.mlu) | [MLU-OPS](sqrt_backward/official_/kernel.cpp) | [PyTorch](sqrt_backward/torch_/ref.py) |
| sync_batch_norm_backward_elemt | 12 | [BANG C](sync_batch_norm_backward_elemt/mlu_/kernel.mlu) | [MLU-OPS](sync_batch_norm_backward_elemt/official_/kernel.cpp) | [PyTorch](sync_batch_norm_backward_elemt/torch_/ref.py) |
| sync_batchnorm_backward_elemt_v2 | 12 | [BANG C](sync_batchnorm_backward_elemt_v2/mlu_/kernel.mlu) | [MLU-OPS](sync_batchnorm_backward_elemt_v2/official_/kernel.cpp) | [PyTorch](sync_batchnorm_backward_elemt_v2/torch_/ref.py) |
| sync_batchnorm_backward_reduce | 12 | [BANG C](sync_batchnorm_backward_reduce/mlu_/kernel.mlu) | [MLU-OPS](sync_batchnorm_backward_reduce/official_/kernel.cpp) | [PyTorch](sync_batchnorm_backward_reduce/torch_/ref.py) |
| sync_batchnorm_elemt | 12 | [BANG C](sync_batchnorm_elemt/mlu_/kernel.mlu) | [MLU-OPS](sync_batchnorm_elemt/official_/kernel.cpp) | [PyTorch](sync_batchnorm_elemt/torch_/ref.py) |
| sync_batchnorm_gather_stats_with_counts | 12 | [BANG C](sync_batchnorm_gather_stats_with_counts/mlu_/kernel.mlu) | [MLU-OPS](sync_batchnorm_gather_stats_with_counts/official_/kernel.cpp) | [PyTorch](sync_batchnorm_gather_stats_with_counts/torch_/ref.py) |
| sync_batchnorm_stats | 12 | [BANG C](sync_batchnorm_stats/mlu_/kernel.mlu) | [MLU-OPS](sync_batchnorm_stats/official_/kernel.cpp) | [PyTorch](sync_batchnorm_stats/torch_/ref.py) |
| three_interpolate_backward | 12 | [BANG C](three_interpolate_backward/mlu_/kernel.mlu) | [MLU-OPS](three_interpolate_backward/official_/kernel.cpp) | [PyTorch](three_interpolate_backward/torch_/ref.py) |
| three_interpolate_forward | 12 | [BANG C](three_interpolate_forward/mlu_/kernel.mlu) | [MLU-OPS](three_interpolate_forward/official_/kernel.cpp) | [PyTorch](three_interpolate_forward/torch_/ref.py) |
| three_nn_forward | 12 | [BANG C](three_nn_forward/mlu_/kernel.mlu) | [MLU-OPS](three_nn_forward/official_/kernel.cpp) | [PyTorch](three_nn_forward/torch_/ref.py) |
| tin_shift_backward | 12 | [BANG C](tin_shift_backward/mlu_/kernel.mlu) | [MLU-OPS](tin_shift_backward/official_/kernel.cpp) | [PyTorch](tin_shift_backward/torch_/ref.py) |
| tin_shift_forward | 12 | [BANG C](tin_shift_forward/mlu_/kernel.mlu) | [MLU-OPS](tin_shift_forward/official_/kernel.cpp) | [PyTorch](tin_shift_forward/torch_/ref.py) |
| voxel_pooling_forward | 12 | [BANG C](voxel_pooling_forward/mlu_/kernel.mlu) | [MLU-OPS](voxel_pooling_forward/official_/kernel.cpp) | [PyTorch](voxel_pooling_forward/torch_/ref.py) |
| voxelization | 12 | [BANG C](voxelization/mlu_/kernel.mlu) | [MLU-OPS](voxelization/official_/kernel.cpp) | [PyTorch](voxelization/torch_/ref.py) |
| yolo_box | 12 | [BANG C](yolo_box/mlu_/kernel.mlu) | [MLU-OPS](yolo_box/official_/kernel.cpp) | [PyTorch](yolo_box/torch_/ref.py) |

## 状态

以上67项均为本地源码，覆盖804组已有配置。另有10项已验收，见 [验收索引](results/migration-current.json) 。当前没有待补源码的算子。
