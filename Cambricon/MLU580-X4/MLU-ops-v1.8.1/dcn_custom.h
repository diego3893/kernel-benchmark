// Independent BANG C DCN matrix and vector stages (pad=1, stride=1, dilation=1).
#include <bang.h>
#include <cnrt.h>

__mlu_global__ void zcx_dcn_zero(float *out, int count){
    for(int i=taskId; i<count; i+=taskDim){
        out[i] = 0.0f;
    }
}

__mlu_global__ void zcx_dcn_bias_add(float *output, const float *bias, int count, int co){
    for(int i=taskId; i<count; i+=taskDim){
        output[i] += bias[i % co];
    }
}

__mlu_global__ void zcx_dcn_bwd_bias(const float *grad_output, float *grad_bias, int m, int co){
    for(int c=taskId; c<co; c+=taskDim){
        float sum = 0.0f;
        for(int p=0; p<m; ++p){
            sum += grad_output[p*co+c];
        }
        grad_bias[c] = sum;
    }
}

__mlu_global__ void zcx_dcn_gather(const float *input, const float *offset, const float *mask, float *columns,
                                   int n_size, int hi, int wi, int ci, int ho, int wo,
                                   int kh, int kw, int dg, int g, int use_mask, int group){
    int ci_pg = ci/g;
    int k_size = kh*kw*ci_pg;
    int m = n_size*ho*wo;
    int total = m*k_size;
    int c_per_dg = ci/dg;
    for(int idx=taskId; idx<total; idx+=taskDim){
        int p = idx/k_size;
        int rem = idx-p*k_size;
        int kpos = rem/ci_pg;
        int c_loc = rem-kpos*ci_pg;
        int kh_i = kpos/kw;
        int kw_i = kpos-kh_i*kw;
        int n_i = p/(ho*wo);
        int pix = p-n_i*ho*wo;
        int ho_i = pix/wo;
        int wo_i = pix-ho_i*wo;
        int c_global = group*ci_pg+c_loc;
        int dg_i = c_global/c_per_dg;
        int off_idx = p*dg*kh*kw*2+((dg_i*kh+kh_i)*kw+kw_i)*2;
        float off_h = offset[off_idx];
        float off_w = offset[off_idx+1];
        float mval = 1.0f;
        if(use_mask){
            int mask_idx = p*dg*kh*kw+(dg_i*kh+kh_i)*kw+kw_i;
            mval = mask[mask_idx];
        }
        float h_im = (float)(ho_i+kh_i-1)+off_h;
        float w_im = (float)(wo_i+kw_i-1)+off_w;
        float val = 0.0f;
        if(h_im > -1.0f && h_im < (float)hi && w_im > -1.0f && w_im < (float)wi){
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
            float acc = 0.0f;
            if(h_low >= 0 && w_low >= 0){
                acc += hh*hw*input[((n_i*hi+h_low)*wi+w_low)*ci+c_global];
            }
            if(h_low >= 0 && w_high < wi){
                acc += hh*lw*input[((n_i*hi+h_low)*wi+w_high)*ci+c_global];
            }
            if(h_high < hi && w_low >= 0){
                acc += lh*hw*input[((n_i*hi+h_high)*wi+w_low)*ci+c_global];
            }
            if(h_high < hi && w_high < wi){
                acc += lh*lw*input[((n_i*hi+h_high)*wi+w_high)*ci+c_global];
            }
            val = acc*mval;
        }
        columns[idx] = val;
    }
}

__mlu_global__ void zcx_dcn_matmul(const float *a, const float *b, float *c,
                                   int m, int k, int n, int lda, int ldb, int ldc,
                                   int a_row_off, int a_col_off, int b_row_off, int b_col_off,
                                   int c_row_off, int c_col_off, int trans_a, int trans_b, int accum){
    __nram__ float left[16*64], right[64*64], value[16*64], total[16*64];
    __wram__ float weight[64*64];
    int nt = (n+63)/64;
    for(int tile=taskId; tile<((m+15)/16)*nt; tile+=taskDim){
        int row0 = tile/nt*16;
        int col0 = tile%nt*64;
        __bang_write_value(total, 16*64, 0.0f);
        for(int begin=0; begin<k; begin+=64){
            __bang_write_value(left, 16*64, 0.0f);
            __bang_write_value(right, 64*64, 0.0f);
            for(int r=0; r<16; ++r){
                for(int t=0; t<64; ++t){
                    if(row0+r < m && begin+t < k){
                        if(trans_a){
                            left[r*64+t] = a[(a_row_off+begin+t)*lda+a_col_off+row0+r];
                        }else{
                            left[r*64+t] = a[(a_row_off+row0+r)*lda+a_col_off+begin+t];
                        }
                    }
                }
            }
            for(int col=0; col<64; ++col){
                for(int t=0; t<64; ++t){
                    if(col0+col < n && begin+t < k){
                        if(trans_b){
                            right[col*64+t] = b[(b_row_off+col0+col)*ldb+b_col_off+begin+t];
                        }else{
                            right[col*64+t] = b[(b_row_off+begin+t)*ldb+b_col_off+col0+col];
                        }
                    }
                }
            }
            __memcpy(weight, right, sizeof(right), NRAM2WRAM);
            __bang_matmul(value, left, weight, 16, 64, 64);
            __bang_add(total, total, value, 16*64);
        }
        for(int r=0; r<16; ++r){
            for(int col=0; col<64; ++col){
                if(row0+r < m && col0+col < n){
                    int dst = (c_row_off+row0+r)*ldc+c_col_off+col0+col;
                    if(accum){
                        c[dst] += total[r*64+col];
                    }else{
                        c[dst] = total[r*64+col];
                    }
                }
            }
        }
    }
}

__mlu_global__ void zcx_dcn_scatter(const float *input, const float *offset, const float *grad_col,
                                    float *grad_input, float *grad_offset,
                                    int n_size, int hi, int wi, int ci,
                                    int ho, int wo, int kh, int kw, int dg, int g){
    int ci_pg = ci/g;
    int k_size = kh*kw*ci_pg;
    int m = n_size*ho*wo;
    int c_per_dg = ci/dg;
    int input_pixels = n_size*hi*wi;
    for(int pix=taskId; pix<input_pixels; pix+=taskDim){
        int n_i = pix/(hi*wi);
        int rem = pix-n_i*hi*wi;
        int h_in = rem/wi;
        int w_in = rem-h_in*wi;
        for(int ho_i=0; ho_i<ho; ++ho_i){
            for(int wo_i=0; wo_i<wo; ++wo_i){
                int p = (n_i*ho+ho_i)*wo+wo_i;
                for(int kh_i=0; kh_i<kh; ++kh_i){
                    for(int kw_i=0; kw_i<kw; ++kw_i){
                        int kpos = kh_i*kw+kw_i;
                        for(int dg_i=0; dg_i<dg; ++dg_i){
                            int off_idx = p*dg*kh*kw*2+((dg_i*kh+kh_i)*kw+kw_i)*2;
                            float h_im = (float)(ho_i+kh_i-1)+offset[off_idx];
                            float w_im = (float)(wo_i+kw_i-1)+offset[off_idx+1];
                            if(h_im > -1.0f && h_im < (float)hi && w_im > -1.0f && w_im < (float)wi){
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
                                float wgt = 0.0f;
                                if(h_in == h_low && w_in == w_low){ wgt = hh*hw; }
                                else if(h_in == h_low && w_in == w_high){ wgt = hh*lw; }
                                else if(h_in == h_high && w_in == w_low){ wgt = lh*hw; }
                                else if(h_in == h_high && w_in == w_high){ wgt = lh*lw; }
                                if(wgt != 0.0f){
                                    int c_base = dg_i*c_per_dg;
                                    for(int ci_i=0; ci_i<c_per_dg; ++ci_i){
                                        int c_global = c_base+ci_i;
                                        int group = c_global/ci_pg;
                                        int c_loc = c_global-group*ci_pg;
                                        int col_idx = (group*m+p)*k_size+kpos*ci_pg+c_loc;
                                        grad_input[pix*ci+c_global] += wgt*grad_col[col_idx];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    int offset_entries = m*dg*kh*kw;
    for(int idx=taskId; idx<offset_entries; idx+=taskDim){
        int p = idx/(dg*kh*kw);
        int rem = idx-p*dg*kh*kw;
        int dg_i = rem/(kh*kw);
        int kpos = rem-dg_i*kh*kw;
        int kh_i = kpos/kw;
        int kw_i = kpos-kh_i*kw;
        int n_i = p/(ho*wo);
        int pix = p-n_i*ho*wo;
        int ho_i = pix/wo;
        int wo_i = pix-ho_i*wo;
        int off_idx = p*dg*kh*kw*2+((dg_i*kh+kh_i)*kw+kw_i)*2;
        float h_im = (float)(ho_i+kh_i-1)+offset[off_idx];
        float w_im = (float)(wo_i+kw_i-1)+offset[off_idx+1];
        float grad_h = 0.0f;
        float grad_w = 0.0f;
        if(h_im > -1.0f && h_im < (float)hi && w_im > -1.0f && w_im < (float)wi){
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
            int c_base = dg_i*c_per_dg;
            for(int ci_i=0; ci_i<c_per_dg; ++ci_i){
                int c_global = c_base+ci_i;
                int group = c_global/ci_pg;
                int c_loc = c_global-group*ci_pg;
                int col_idx = (group*m+p)*k_size+kpos*ci_pg+c_loc;
                float gcol = grad_col[col_idx];
                float weight_h = 0.0f;
                float weight_w = 0.0f;
                if(h_low >= 0 && w_low >= 0){
                    float v = input[((n_i*hi+h_low)*wi+w_low)*ci+c_global];
                    weight_h += -hw*v;
                    weight_w += -hh*v;
                }
                if(h_low >= 0 && w_high < wi){
                    float v = input[((n_i*hi+h_low)*wi+w_high)*ci+c_global];
                    weight_h += -lw*v;
                    weight_w += hh*v;
                }
                if(h_high < hi && w_low >= 0){
                    float v = input[((n_i*hi+h_high)*wi+w_low)*ci+c_global];
                    weight_h += hw*v;
                    weight_w += -lh*v;
                }
                if(h_high < hi && w_high < wi){
                    float v = input[((n_i*hi+h_high)*wi+w_high)*ci+c_global];
                    weight_h += lw*v;
                    weight_w += lh*v;
                }
                grad_h += gcol*weight_h;
                grad_w += gcol*weight_w;
            }
        }
        grad_offset[off_idx] = grad_h;
        grad_offset[off_idx+1] = grad_w;
    }
}

struct DcnContext{
    int role, n_size, hi, wi, ci, ho, wo, co, kh, kw;
    int dg, g, im2col_step, use_mask, use_bias;
    int m, k_size, ci_pg, co_pg, offset_channels;
    float *columns = nullptr;
    float *grad_col = nullptr;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int zcx_custom_create(DcnContext **result,
                                 int n_size, int hi, int wi, int ci, int ho, int wo, int co,
                                 int kh, int kw, int pad_h, int pad_w, int stride_h, int stride_w,
                                 int dil_h, int dil_w, int dg, int g, int im2col_step,
                                 int use_mask, int use_bias){
    DcnContext *ctx = new DcnContext;
    *result = ctx;
    ctx->role = ZCX_ROLE;
    ctx->n_size = n_size; ctx->hi = hi; ctx->wi = wi; ctx->ci = ci;
    ctx->ho = ho; ctx->wo = wo; ctx->co = co; ctx->kh = kh; ctx->kw = kw;
    ctx->dg = dg; ctx->g = g; ctx->im2col_step = im2col_step;
    ctx->use_mask = use_mask; ctx->use_bias = use_bias;
    ctx->ci_pg = ci/g; ctx->co_pg = co/g;
    ctx->m = n_size*ho*wo;
    ctx->k_size = kh*kw*ctx->ci_pg;
    ctx->offset_channels = dg*kh*kw*2;
    if(pad_h != 1 || pad_w != 1 || stride_h != 1 || stride_w != 1 || dil_h != 1 || dil_w != 1){
        delete ctx;
        *result = nullptr;
        return -1;
    }
    size_t size = (size_t)ctx->m*ctx->k_size*sizeof(float);
    if(ZCX_ROLE == 1){
        size = size*(size_t)g;
        CHECK(cnrtMalloc((void **)&ctx->grad_col, size));
    }else{
        CHECK(cnrtMalloc((void **)&ctx->columns, size));
    }
    return 0;
}
extern "C" int zcx_custom_launch(DcnContext *ctx, const float *p0, const float *p1,
                                 const float *p2, const float *p3, float *p4, float *p5,
                                 void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    cnrtDim3_t grid = {128, 1, 1};
    if(ZCX_ROLE == 0){
        const float *input = p0;
        const float *offset = p1;
        const float *mask = p2;
        const float *weight = p3;
        const float *bias = p4;
        float *output = p5;
        for(int group=0; group<ctx->g; ++group){
            zcx_dcn_gather<<<grid, cnrtFuncTypeBlock, queue>>>(input, offset, mask, ctx->columns,
                ctx->n_size, ctx->hi, ctx->wi, ctx->ci, ctx->ho, ctx->wo,
                ctx->kh, ctx->kw, ctx->dg, ctx->g, ctx->use_mask, group);
            zcx_dcn_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->columns, weight, output,
                ctx->m, ctx->k_size, ctx->co_pg, ctx->k_size, ctx->k_size, ctx->co,
                0, 0, group*ctx->co_pg, 0, 0, group*ctx->co_pg, 0, 1, 0);
        }
        if(ctx->use_bias){
            zcx_dcn_bias_add<<<grid, cnrtFuncTypeBlock, queue>>>(output, bias, ctx->m*ctx->co, ctx->co);
        }
    }else if(ZCX_ROLE == 1){
        const float *input = p0;
        const float *offset = p1;
        const float *weight = p2;
        const float *grad_output = p3;
        float *grad_input = p4;
        float *grad_offset = p5;
        zcx_dcn_zero<<<grid, cnrtFuncTypeBlock, queue>>>(grad_input, ctx->n_size*ctx->hi*ctx->wi*ctx->ci);
        zcx_dcn_zero<<<grid, cnrtFuncTypeBlock, queue>>>(grad_offset, ctx->m*ctx->offset_channels);
        for(int group=0; group<ctx->g; ++group){
            zcx_dcn_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(grad_output, weight, ctx->grad_col+group*ctx->m*ctx->k_size,
                ctx->m, ctx->co_pg, ctx->k_size, ctx->co, ctx->k_size, ctx->k_size,
                0, group*ctx->co_pg, group*ctx->co_pg, 0, 0, 0, 0, 0, 0);
        }
        zcx_dcn_scatter<<<grid, cnrtFuncTypeBlock, queue>>>(input, offset, ctx->grad_col, grad_input, grad_offset,
            ctx->n_size, ctx->hi, ctx->wi, ctx->ci, ctx->ho, ctx->wo, ctx->kh, ctx->kw, ctx->dg, ctx->g);
    }else{
        const float *input = p0;
        const float *offset = p1;
        const float *mask = p2;
        const float *grad_output = p3;
        float *grad_weight = p4;
        float *grad_bias = p5;
        for(int group=0; group<ctx->g; ++group){
            zcx_dcn_gather<<<grid, cnrtFuncTypeBlock, queue>>>(input, offset, mask, ctx->columns,
                ctx->n_size, ctx->hi, ctx->wi, ctx->ci, ctx->ho, ctx->wo,
                ctx->kh, ctx->kw, ctx->dg, ctx->g, ctx->use_mask, group);
            zcx_dcn_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(grad_output, ctx->columns, grad_weight,
                ctx->co_pg, ctx->m, ctx->k_size, ctx->co, ctx->k_size, ctx->k_size,
                0, group*ctx->co_pg, 0, 0, group*ctx->co_pg, 0, 1, 0, 0);
        }
        if(ctx->use_bias){
            zcx_dcn_bwd_bias<<<grid, cnrtFuncTypeBlock, queue>>>(grad_output, grad_bias, ctx->m, ctx->co);
        }
    }
    return (int)cnrtGetLastError();
}
extern "C" int zcx_custom_destroy(DcnContext *ctx){
    if(ctx){
        if(ctx->columns){ cnrtFree(ctx->columns); }
        if(ctx->grad_col){ cnrtFree(ctx->grad_col); }
        delete ctx;
    }
    return 0;
}
