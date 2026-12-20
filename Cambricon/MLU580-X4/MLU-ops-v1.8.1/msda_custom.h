// Independent BANG C MS deformable attention matrix and vector stages.
#include <bang.h>
#include <cnrt.h>

__mlu_global__ void zcx_msda_bwd_zero(float *out, int count){
    for(int i=taskId; i<count; i+=taskDim){
        out[i] = 0.0f;
    }
}

__mlu_global__ void zcx_msda_gather(const float *value, const int *spatial_shapes,
                                    const int *level_start, const float *sampling_loc,
                                    const float *attn_weight, float *sbuf, float *wbuf,
                                    int batch, int num_keys, int heads, int channels,
                                    int levels, int queries, int points){
    int rows = batch*queries*heads;
    int k_size = 4*levels*points;
    for(int row=taskId; row<rows; row+=taskDim){
        int b = row/(queries*heads);
        int rem = row-b*queries*heads;
        int q = rem/heads;
        int h = rem-q*heads;
        for(int l=0; l<levels; ++l){
            int h_sp = spatial_shapes[l*2];
            int w_sp = spatial_shapes[l*2+1];
            int start = level_start[l];
            for(int p=0; p<points; ++p){
                int base = (row*levels+l)*points+p;
                float loc_w = sampling_loc[base*2];
                float loc_h = sampling_loc[base*2+1];
                float aw = attn_weight[base];
                float h_im = loc_h*(float)h_sp-0.5f;
                float w_im = loc_w*(float)w_sp-0.5f;
                int outer = (h_im > -1.0f && w_im > -1.0f && h_im < (float)h_sp && w_im < (float)w_sp);
                int h_low = 0;
                int w_low = 0;
                float lh = 0.0f;
                float lw = 0.0f;
                float hh = 0.0f;
                float hw = 0.0f;
                if(outer){
                    h_low = (int)h_im;
                    if((float)h_low > h_im){ h_low -= 1; }
                    w_low = (int)w_im;
                    if((float)w_low > w_im){ w_low -= 1; }
                    lh = h_im-(float)h_low;
                    lw = w_im-(float)w_low;
                    hh = 1.0f-lh;
                    hw = 1.0f-lw;
                }
                int h_high = h_low+1;
                int w_high = w_low+1;
                for(int nb=0; nb<4; ++nb){
                    int k_index = (l*points+p)*4+nb;
                    int key = -1;
                    float bw = 0.0f;
                    if(outer){
                        if(nb == 0 && h_low >= 0 && w_low >= 0){
                            key = start+h_low*w_sp+w_low;
                            bw = hh*hw;
                        }else if(nb == 1 && h_low >= 0 && w_high < w_sp){
                            key = start+h_low*w_sp+w_high;
                            bw = hh*lw;
                        }else if(nb == 2 && h_high < h_sp && w_low >= 0){
                            key = start+h_high*w_sp+w_low;
                            bw = lh*hw;
                        }else if(nb == 3 && h_high < h_sp && w_high < w_sp){
                            key = start+h_high*w_sp+w_high;
                            bw = lh*lw;
                        }
                    }
                    wbuf[row*k_size+k_index] = key >= 0 ? aw*bw : 0.0f;
                    for(int c=0; c<channels; ++c){
                        float val = 0.0f;
                        if(key >= 0){
                            val = value[((b*num_keys+key)*heads+h)*channels+c];
                        }
                        sbuf[(row*k_size+k_index)*channels+c] = val;
                    }
                }
            }
        }
    }
}

__mlu_global__ void zcx_msda_matmul(const float *wbuf, const float *sbuf, float *out,
                                    int rows, int k_size, int channels){
    __nram__ float left[16*64], right[64*64], value[16*64], accum[16*64];
    __wram__ float weight[64*64];
    int channel_tiles = (channels+63)/64;
    for(int tile=taskId; tile<rows*channel_tiles; tile+=taskDim){
        int row = tile/channel_tiles;
        int col0 = tile%channel_tiles*64;
        __bang_write_value(accum, 16*64, 0.0f);
        for(int begin=0; begin<k_size; begin+=64){
            __bang_write_value(left, 16*64, 0.0f);
            __bang_write_value(right, 64*64, 0.0f);
            for(int t=0; t<64; ++t){
                if(begin+t < k_size){
                    left[t] = wbuf[row*k_size+begin+t];
                }
            }
            for(int col=0; col<64; ++col){
                for(int t=0; t<64; ++t){
                    if(col0+col < channels && begin+t < k_size){
                        right[col*64+t] = sbuf[(row*k_size+begin+t)*channels+col0+col];
                    }
                }
            }
            __memcpy(weight, right, sizeof(right), NRAM2WRAM);
            __bang_matmul(value, left, weight, 16, 64, 64);
            __bang_add(accum, accum, value, 16*64);
        }
        for(int col=0; col<64; ++col){
            if(col0+col < channels){
                out[row*channels+col0+col] = accum[col];
            }
        }
    }
}

__mlu_global__ void zcx_msda_bwd_gather(const float *value, const int *spatial_shapes,
                                        const int *level_start, const float *sampling_loc,
                                        float *abuf, int batch, int num_keys, int heads, int channels,
                                        int levels, int queries, int points){
    int rows = batch*queries*heads;
    int k_size = 4*levels*points;
    for(int row=taskId; row<rows; row+=taskDim){
        int b = row/(queries*heads);
        int rem = row-b*queries*heads;
        int q = rem/heads;
        int h = rem-q*heads;
        for(int l=0; l<levels; ++l){
            int h_sp = spatial_shapes[l*2];
            int w_sp = spatial_shapes[l*2+1];
            int start = level_start[l];
            for(int p=0; p<points; ++p){
                int base = (row*levels+l)*points+p;
                float loc_w = sampling_loc[base*2];
                float loc_h = sampling_loc[base*2+1];
                float h_im = loc_h*(float)h_sp-0.5f;
                float w_im = loc_w*(float)w_sp-0.5f;
                int outer = (h_im > -1.0f && w_im > -1.0f && h_im < (float)h_sp && w_im < (float)w_sp);
                int h_low = 0;
                int w_low = 0;
                if(outer){
                    h_low = (int)h_im;
                    if((float)h_low > h_im){ h_low -= 1; }
                    w_low = (int)w_im;
                    if((float)w_low > w_im){ w_low -= 1; }
                }
                int h_high = h_low+1;
                int w_high = w_low+1;
                for(int nb=0; nb<4; ++nb){
                    int k_index = (l*points+p)*4+nb;
                    int key = -1;
                    if(outer){
                        if(nb == 0 && h_low >= 0 && w_low >= 0){ key = start+h_low*w_sp+w_low; }
                        else if(nb == 1 && h_low >= 0 && w_high < w_sp){ key = start+h_low*w_sp+w_high; }
                        else if(nb == 2 && h_high < h_sp && w_low >= 0){ key = start+h_high*w_sp+w_low; }
                        else if(nb == 3 && h_high < h_sp && w_high < w_sp){ key = start+h_high*w_sp+w_high; }
                    }
                    for(int c=0; c<channels; ++c){
                        float val = 0.0f;
                        if(key >= 0){
                            val = value[((b*num_keys+key)*heads+h)*channels+c];
                        }
                        abuf[(row*k_size+k_index)*channels+c] = val;
                    }
                }
            }
        }
    }
}

__mlu_global__ void zcx_msda_bwd_matmul(const float *abuf, const float *grad_output, float *dbuf,
                                        int rows, int k_size, int channels){
    __nram__ float left[16*64], right[64*64], value[16*64], accum[16*64];
    __wram__ float weight[64*64];
    for(int row=taskId; row<rows; row+=taskDim){
        for(int m0=0; m0<k_size; m0+=16){
            __bang_write_value(accum, 16*64, 0.0f);
            for(int begin=0; begin<channels; begin+=64){
                __bang_write_value(left, 16*64, 0.0f);
                __bang_write_value(right, 64*64, 0.0f);
                for(int r=0; r<16; ++r){
                    for(int t=0; t<64; ++t){
                        if(m0+r < k_size && begin+t < channels){
                            left[r*64+t] = abuf[(row*k_size+m0+r)*channels+begin+t];
                        }
                    }
                }
                for(int t=0; t<64; ++t){
                    if(begin+t < channels){
                        right[t] = grad_output[row*channels+begin+t];
                    }
                }
                __memcpy(weight, right, sizeof(right), NRAM2WRAM);
                __bang_matmul(value, left, weight, 16, 64, 64);
                __bang_add(accum, accum, value, 16*64);
            }
            for(int r=0; r<16; ++r){
                if(m0+r < k_size){
                    dbuf[row*k_size+m0+r] = accum[r*64];
                }
            }
        }
    }
}

__mlu_global__ void zcx_msda_bwd_scatter(const float *value, const int *spatial_shapes,
                                         const int *level_start, const float *sampling_loc,
                                         const float *attn_weight, const float *grad_output,
                                         const float *dbuf, float *grad_sampling_loc,
                                         float *grad_attn_weight, float *grad_value,
                                         int batch, int num_keys, int heads, int channels,
                                         int levels, int queries, int points){
    int rows = batch*queries*heads;
    int k_size = 4*levels*points;
    for(int row=taskId; row<rows; row+=taskDim){
        for(int l=0; l<levels; ++l){
            int h_sp = spatial_shapes[l*2];
            int w_sp = spatial_shapes[l*2+1];
            for(int p=0; p<points; ++p){
                int base = (row*levels+l)*points+p;
                float loc_w = sampling_loc[base*2];
                float loc_h = sampling_loc[base*2+1];
                float aw = attn_weight[base];
                float h_im = loc_h*(float)h_sp-0.5f;
                float w_im = loc_w*(float)w_sp-0.5f;
                float gaw = 0.0f;
                float gsw = 0.0f;
                float gsh = 0.0f;
                if(h_im > -1.0f && w_im > -1.0f && h_im < (float)h_sp && w_im < (float)w_sp){
                    int h_low = (int)h_im;
                    if((float)h_low > h_im){ h_low -= 1; }
                    int w_low = (int)w_im;
                    if((float)w_low > w_im){ w_low -= 1; }
                    int h_high = h_low+1;
                    int w_high = w_low+1;
                    float lh = h_im-(float)h_low;
                    float lw = w_im-(float)w_low;
                    float hh = 1.0f-lh;
                    float hw = 1.0f-lw;
                    float w1 = hh*hw;
                    float w2 = hh*lw;
                    float w3 = lh*hw;
                    float w4 = lh*lw;
                    int kbase = (l*points+p)*4;
                    float d1 = (h_low >= 0 && w_low >= 0) ? dbuf[row*k_size+kbase] : 0.0f;
                    float d2 = (h_low >= 0 && w_high < w_sp) ? dbuf[row*k_size+kbase+1] : 0.0f;
                    float d3 = (h_high < h_sp && w_low >= 0) ? dbuf[row*k_size+kbase+2] : 0.0f;
                    float d4 = (h_high < h_sp && w_high < w_sp) ? dbuf[row*k_size+kbase+3] : 0.0f;
                    gaw = w1*d1+w2*d2+w3*d3+w4*d4;
                    float gh = -hw*d1-lw*d2+hw*d3+lw*d4;
                    float gw = -hh*d1+hh*d2-lh*d3+lh*d4;
                    gsw = aw*(float)w_sp*gw;
                    gsh = aw*(float)h_sp*gh;
                }
                grad_attn_weight[base] = gaw;
                grad_sampling_loc[base*2] = gsw;
                grad_sampling_loc[base*2+1] = gsh;
            }
        }
    }
    int channel_entries = batch*heads*channels;
    for(int idx=taskId; idx<channel_entries; idx+=taskDim){
        int c = idx%channels;
        int rem = idx/channels;
        int h = rem%heads;
        int b = rem/heads;
        for(int q=0; q<queries; ++q){
            int row = (b*queries+q)*heads+h;
            float top_grad = grad_output[row*channels+c];
            for(int l=0; l<levels; ++l){
                int h_sp = spatial_shapes[l*2];
                int w_sp = spatial_shapes[l*2+1];
                int start = level_start[l];
                for(int p=0; p<points; ++p){
                    int base = (row*levels+l)*points+p;
                    float loc_w = sampling_loc[base*2];
                    float loc_h = sampling_loc[base*2+1];
                    float aw = attn_weight[base];
                    float h_im = loc_h*(float)h_sp-0.5f;
                    float w_im = loc_w*(float)w_sp-0.5f;
                    if(h_im > -1.0f && w_im > -1.0f && h_im < (float)h_sp && w_im < (float)w_sp){
                        int h_low = (int)h_im;
                        if((float)h_low > h_im){ h_low -= 1; }
                        int w_low = (int)w_im;
                        if((float)w_low > w_im){ w_low -= 1; }
                        int h_high = h_low+1;
                        int w_high = w_low+1;
                        float lh = h_im-(float)h_low;
                        float lw = w_im-(float)w_low;
                        float hh = 1.0f-lh;
                        float hw = 1.0f-lw;
                        float scale = aw*top_grad;
                        if(h_low >= 0 && w_low >= 0){
                            int key = start+h_low*w_sp+w_low;
                            grad_value[((b*num_keys+key)*heads+h)*channels+c] += hh*hw*scale;
                        }
                        if(h_low >= 0 && w_high < w_sp){
                            int key = start+h_low*w_sp+w_high;
                            grad_value[((b*num_keys+key)*heads+h)*channels+c] += hh*lw*scale;
                        }
                        if(h_high < h_sp && w_low >= 0){
                            int key = start+h_high*w_sp+w_low;
                            grad_value[((b*num_keys+key)*heads+h)*channels+c] += lh*hw*scale;
                        }
                        if(h_high < h_sp && w_high < w_sp){
                            int key = start+h_high*w_sp+w_high;
                            grad_value[((b*num_keys+key)*heads+h)*channels+c] += lh*lw*scale;
                        }
                    }
                }
            }
        }
    }
}

struct MsdaContext{
    int role, batch, num_keys, heads, channels, levels, queries, points, im2col_step;
    int rows, k_size;
    float *abuf = nullptr;
    float *sbuf = nullptr;
    float *wbuf = nullptr;
    float *dbuf = nullptr;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int zcx_custom_create(MsdaContext **result,
                                 int batch, int num_keys, int heads, int channels,
                                 int levels, int queries, int points, int im2col_step){
    MsdaContext *ctx = new MsdaContext;
    *result = ctx;
    ctx->role = ZCX_ROLE;
    ctx->batch = batch; ctx->num_keys = num_keys; ctx->heads = heads;
    ctx->channels = channels; ctx->levels = levels; ctx->queries = queries;
    ctx->points = points; ctx->im2col_step = im2col_step;
    ctx->rows = batch*queries*heads;
    ctx->k_size = 4*levels*points;
    size_t matrix_size = (size_t)ctx->rows*ctx->k_size*channels*sizeof(float);
    size_t vector_size = (size_t)ctx->rows*ctx->k_size*sizeof(float);
    if(ZCX_ROLE == 0){
        CHECK(cnrtMalloc((void **)&ctx->sbuf, matrix_size));
        CHECK(cnrtMalloc((void **)&ctx->wbuf, vector_size));
    }else{
        CHECK(cnrtMalloc((void **)&ctx->abuf, matrix_size));
        CHECK(cnrtMalloc((void **)&ctx->dbuf, vector_size));
    }
    return 0;
}
extern "C" int zcx_custom_launch(MsdaContext *ctx, const float *value,
                                 const int *spatial_shapes, const int *level_start,
                                 const float *sampling_loc, const float *attn_weight,
                                 const float *grad_output, float *out0, float *out1, float *out2,
                                 void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    cnrtDim3_t grid = {128, 1, 1};
    if(ZCX_ROLE == 0){
        zcx_msda_gather<<<grid, cnrtFuncTypeBlock, queue>>>(value, spatial_shapes, level_start,
            sampling_loc, attn_weight, ctx->sbuf, ctx->wbuf,
            ctx->batch, ctx->num_keys, ctx->heads, ctx->channels,
            ctx->levels, ctx->queries, ctx->points);
        zcx_msda_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->wbuf, ctx->sbuf, out0,
            ctx->rows, ctx->k_size, ctx->channels);
    }else{
        zcx_msda_bwd_zero<<<grid, cnrtFuncTypeBlock, queue>>>(out0, ctx->batch*ctx->num_keys*ctx->heads*ctx->channels);
        zcx_msda_bwd_gather<<<grid, cnrtFuncTypeBlock, queue>>>(value, spatial_shapes, level_start,
            sampling_loc, ctx->abuf, ctx->batch, ctx->num_keys, ctx->heads, ctx->channels,
            ctx->levels, ctx->queries, ctx->points);
        zcx_msda_bwd_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->abuf, grad_output, ctx->dbuf,
            ctx->rows, ctx->k_size, ctx->channels);
        zcx_msda_bwd_scatter<<<grid, cnrtFuncTypeBlock, queue>>>(value, spatial_shapes, level_start,
            sampling_loc, attn_weight, grad_output, ctx->dbuf, out1, out2, out0,
            ctx->batch, ctx->num_keys, ctx->heads, ctx->channels,
            ctx->levels, ctx->queries, ctx->points);
    }
    return (int)cnrtGetLastError();
}
extern "C" int zcx_custom_destroy(MsdaContext *ctx){
    if(ctx){
        if(ctx->abuf){ cnrtFree(ctx->abuf); }
        if(ctx->sbuf){ cnrtFree(ctx->sbuf); }
        if(ctx->wbuf){ cnrtFree(ctx->wbuf); }
        if(ctx->dbuf){ cnrtFree(ctx->dbuf); }
        delete ctx;
    }
    return 0;
}
