import torch


def run(col, rows, cols, *, output_shape, **kwargs):
    image = col.new_zeros(output_shape)
    image[0, :, rows.long(), cols.long()] = col
    return image
