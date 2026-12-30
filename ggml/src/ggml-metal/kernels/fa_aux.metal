#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type, or F16 for the dequantized scratch
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
        const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// M1 fork: when set, the scan below first tests "step" mask entries at a time against the bit pattern of -inf (0xFC00
// as f16) and only looks at them one by one when at least one differs. The entries it then tests, the test itself
// and the order are the same, so the list is the same.
constant bool FC_flash_attn_ext_vec_idx_fast_ [[function_constant(FC_FLASH_ATTN_EXT_VEC_IDX + 0)]];
constant bool FC_flash_attn_ext_vec_idx_fast = is_function_constant_defined(FC_flash_attn_ext_vec_idx_fast_) ? FC_flash_attn_ext_vec_idx_fast_ : false;
constant short FC_flash_attn_ext_vec_idx_step_ [[function_constant(FC_FLASH_ATTN_EXT_VEC_IDX + 1)]];
constant short FC_flash_attn_ext_vec_idx_step = is_function_constant_defined(FC_flash_attn_ext_vec_idx_step_) ? FC_flash_attn_ext_vec_idx_step_ : 8;

// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    int i = r0;
    if (FC_flash_attn_ext_vec_idx_fast) {
        device const ushort * pu = (device const ushort *) pm;
        const int STEP = FC_flash_attn_ext_vec_idx_step; // a multiple of 4
        for (; i + STEP <= r1; i += STEP) {
            // bits that differ from -inf anywhere in the step
            ushort4 diff = ushort4(0);
            for (int b = 0; b < STEP; b += 4) {
                diff |= *((device const packed_ushort4 *) (pu + i + b)) ^ ushort4(0xFC00);
            }
            if (all(diff == ushort4(0))) {
                continue; // every entry of the step equals -inf: none is finite
            }
            for (int k = i; k < i + STEP; ++k) {
                if (isfinite((float) pm[k])) {
                    if (nloc < NLOCAL) {
                        local[nloc] = k;
                        nloc++;
                    }
                    cnt++;
                }
            }
        }
    }
    for (; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

// Parallel form of kernel_flash_attn_ext_vec_idx for long mask rows (single-token decode at depth).
// The serial kernel scans a whole mask row in one threadgroup. Here the row is cut into chunks, one threadgroup
// per chunk: the scan kernel writes each chunk's finite positions (ascending) and their count into a scratch
// area, and the merge kernel copies them to their place in the final list. The final list is the same as the
// serial kernel's: ascending positions, clamped to n_kv_max, padded with -1. Only integers are produced here.
//
// scratch layout (ints): [n_rows*n_chunks*cap chunk lists][n_rows*n_chunks counts][n_rows*n_kv_max_padded verify list][n_rows*256 verify flags]
kernel void kernel_flash_attn_ext_vec_idx_scan(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * scratch,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32;

    const int c  = tgpig[0];
    const int r  = tgpig[1];
    const int i1 = r % args.ne31;
    const int i2 = (r / args.ne31) % args.ne32;
    const int i3 = r / (args.ne31*args.ne32);

    device const half * pm = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);

    device int * plist = scratch + ((int64_t) r*args.n_chunks + c)*args.cap;
    device int * pcnt  = scratch + (int64_t) args.n_rows*args.n_chunks*args.cap + (int64_t) r*args.n_chunks;

    const int c0  = c*args.chunk_len;
    const int c1  = min(args.ne30, c0 + args.chunk_len);
    const int len = c1 - c0;
    const int q   = len/ntg.x;
    const int rem = len%ntg.x;

    // each thread handles a contiguous slice of the chunk
    const int r0 = c0 + q*tiitg + min((int) tiitg, rem);
    const int r1 = r0 + q + (tiitg < rem ? 1 : 0);

    int cnt = 0;
    int nloc = 0;
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // entries past n_kv_max can never reach the final list
    const int lim = min(args.cap, args.n_kv_max);

    int j = 0;
    for (; j < nloc && base + j < lim; ++j) {
        plist[base + j] = local[j];
    }

    if (cnt > nloc && base + nloc < lim) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    plist[base + j2] = i;
                }
                j2++;
                if (base + j2 >= lim) {
                    break;
                }
            }
        }
    }

    if (tiitg == 0) {
        pcnt[c] = total;
    }
}

kernel void kernel_flash_attn_ext_vec_idx_merge(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const int * scratch,
        device       int * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int c = tgpig[0];
    const int r = tgpig[1];

    device const int * plist = scratch + ((int64_t) r*args.n_chunks + c)*args.cap;
    device const int * pcnt  = scratch + (int64_t) args.n_rows*args.n_chunks*args.cap + (int64_t) r*args.n_chunks;
    device       int * pidx  = idx + (int64_t) r*args.n_kv_max_padded;

    // place of this chunk in the final list: after the entries of all earlier chunks.
    // thread 0 adds up the counts once and shares the result with the threadgroup
    threadgroup int tg_base;
    threadgroup int tg_total;

    if (tiitg == 0) {
        int b = 0;
        for (int i = 0; i < c; ++i) {
            b += pcnt[i];
        }
        int t = b;
        if (c == 0) {
            for (int i = 0; i < args.n_chunks; ++i) {
                t += pcnt[i];
            }
        }
        tg_base  = b;
        tg_total = t;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int base = tg_base;

    const int cnt = pcnt[c];
    const int lim = min(cnt, max(0, args.n_kv_max - base));

    for (int j = tiitg; j < lim; j += ntg.x) {
        pidx[base + j] = plist[j];
    }

    // pad the tail of the list with -1 (chunk 0 only: tg_total is the count of the whole row there)
    if (c == 0) {
        const int count = min(tg_total, args.n_kv_max);
        for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
            pidx[i] = -1;
        }
    }
}

// self-check (GGML_METAL_FA_IDX_VERIFY): compare the merged list with the serial kernel's list; on any difference
// the whole list is set to -1, which makes the attention output plainly wrong
kernel void kernel_flash_attn_ext_vec_idx_cmp(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const int * idx,
        device       int * scratch,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int r = tgpig[0];

    const int64_t off_old  = (int64_t) args.n_rows*args.n_chunks*args.cap + (int64_t) args.n_rows*args.n_chunks;
    const int64_t off_flag = off_old + (int64_t) args.n_rows*args.n_kv_max_padded;

    device const int * pidx = idx + (int64_t) r*args.n_kv_max_padded;
    device const int * pold = scratch + off_old + (int64_t) r*args.n_kv_max_padded;

    int bad = 0;
    for (int i = tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        if (pidx[i] != pold[i]) {
            bad = 1;
        }
    }
    scratch[off_flag + (int64_t) r*256 + tiitg] = bad; // at most 256 threads per threadgroup
}

kernel void kernel_flash_attn_ext_vec_idx_poison(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const int * scratch,
        device       int * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int r = tgpig[0];

    const int64_t off_flag = (int64_t) args.n_rows*args.n_chunks*args.cap + (int64_t) args.n_rows*args.n_chunks + (int64_t) args.n_rows*args.n_kv_max_padded;

    int bad = 0;
    for (int t = 0; t < (int) ntg.x; ++t) {
        bad |= scratch[off_flag + (int64_t) r*256 + t];
    }
    if (bad) {
        device int * pidx = idx + (int64_t) r*args.n_kv_max_padded;
        for (int i = tiitg; i < args.n_kv_max_padded; i += ntg.x) {
            pidx[i] = -1;
        }
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh     [[function_constant(FC_LIGHTNING_INDEXER + 0)]];
// M1 fork: the keys are rows of k picked by the index list kidx (the GET_ROWS that produced K is not run)
constant bool  FC_lightning_indexer_gather [[function_constant(FC_LIGHTNING_INDEXER + 1)]];
// M1 fork: gather form only. A simdgroup whose NKPSG keys are evenly spaced rows of k loads its K tile straight
// from those rows; the halves are the ones the staging would have copied, so the scores are the same bits.
constant bool  FC_lightning_indexer_direct_ [[function_constant(FC_LIGHTNING_INDEXER + 3)]];
constant bool  FC_lightning_indexer_direct = is_function_constant_defined(FC_lightning_indexer_direct_) ? FC_lightning_indexer_direct_ : false;
// M1 fork: gather form only, NH <= NHPTG/2 and NHPTG % NH == 0. A multiply round has NHPTG head rows; upstream fills
// NH of them with one query's heads and the rest with zeros. Here the rows hold the heads of NHPTG/NH queries, so one
// round scores that many queries. Each product element depends only on its own head row and key column, and each
// query's score is accumulated over the NHPTG rows with weights that are zero outside its own rows, as upstream's are
// outside the NH heads.
constant bool  FC_lightning_indexer_pack_ [[function_constant(FC_LIGHTNING_INDEXER + 4)]];
constant bool  FC_lightning_indexer_pack = is_function_constant_defined(FC_lightning_indexer_pack_) ? FC_lightning_indexer_pack_ : false;

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * kidx,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    if (!(FC_lightning_indexer_gather && FC_lightning_indexer_direct)) {
        for (short i = tiitg; i < NK*DK16; i += NTG) {
            const short ik  = i/DK16;
            const short i16 = i%DK16;

            half4x4 tmp;

            if (i_kv_0 + ik < args.n_kv) {
                // gather: key i is row kidx[i] of k; otherwise it is row i
                const int64_t row = FC_lightning_indexer_gather ? (int64_t) ((device const int32_t *) kidx)[i_kv_0 + ik] : (int64_t) (i_kv_0 + ik);

                device const kd4x4_t * kr = (device const kd4x4_t *) (k + row*args.nbk2 + i_stream*args.nbk3);

                deq_k(kr + i16/nl_k, i16%nl_k, tmp);
            } else {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    tmp[j] = half4(0.0h);
                }
            }

            sk4x4[i] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < DK8; ++i) {
            simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
        }
    } else {
        // are the keys of this simdgroup the rows r0, r0 + s, r0 + 2*s, ... with s > 0?
        const short lk    = min(tiisg, (ushort) (NKPSG - 1));
        const bool  valid = i_kv + lk < args.n_kv;
        const int   row   = valid ? ((device const int32_t *) kidx)[i_kv + lk] : 0;
        const int   r0    = simd_sum(tiisg == 0 ? row : 0);
        const int   r1    = simd_sum(tiisg == 1 ? row : 0);
        const int   s     = r1 - r0;
        const uint  nbad  = simd_sum((valid && row == r0 + s*(int) lk) ? 0u : 1u);

        if (nbad == 0 && s > 0) {
            device const half * pk = (device const half *) (k + (int64_t) r0*args.nbk2 + i_stream*args.nbk3);

            const ulong epr = (ulong) s*(args.nbk2/sizeof(half));

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_load(mk[i], pk + 8*i, epr, 0, true);
            }
        } else {
            // stage the keys of this simdgroup as above
            for (short i = tiisg; i < NKPSG*DK16; i += 32) {
                const short ik  = i/DK16;
                const short i16 = i%DK16;

                half4x4 tmp;

                if (i_kv + ik < args.n_kv) {
                    const int64_t krow = (int64_t) ((device const int32_t *) kidx)[i_kv + ik];

                    device const kd4x4_t * kr = (device const kd4x4_t *) (k + krow*args.nbk2 + i_stream*args.nbk3);

                    deq_k(kr + i16/nl_k, i16%nl_k, tmp);
                } else {
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        tmp[j] = half4(0.0h);
                    }
                }

                sk4x4[sgitg*NKPSG*DK16 + i] = tmp;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
            }
        }
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    if (FC_lightning_indexer_gather && FC_lightning_indexer_pack) {
        const short NQR = NHPTG/NH; // queries per round

        // head weights per query: zero outside the query's own NH rows
        threadgroup float swq[NHPTG*NHPTG];

        for (short ib = 0; ib < n_batch; ib += NQR) {
            // stage the Q tile [DK, NHPTG]: row iq*NH + ih is head ih of query ib + iq, rows of missing queries are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ir = i/DK4;
                const short i4 = i%DK4;
                const short iq = ir/NH;
                const short ih = ir%NH;

                if (ib + iq < n_batch) {
                    device const char * pq = q + (i_batch_0 + ib + iq)*args.nbq2 + i_stream*args.nbq3;

                    device const float4 * q4 = (device const float4 *) (pq + ih*args.nbq1);

                    sq4[ir*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ir*DK4 + i4] = half4(0.0h);
                }
            }

            for (short i = tiitg; i < NQR*NHPTG; i += NTG) {
                const short iq = i/NHPTG;
                const short ir = i%NHPTG;

                float v = 0.0f;
                if (ir/NH == iq && ib + iq < n_batch) {
                    device const char * pw = w + (i_batch_0 + ib + iq)*args.nbw1 + i_stream*args.nbw3;

                    v = ((device const float *) pw)[ir%NH];
                }

                swq[i] = v;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: for each query of the round, ReLU, apply the head weight and accumulate over the rows
            // (same statements, in the same places relative to the barrier, as the upstream loop below)
            float score[NHPTG];
            for (short iq = 0; iq < NQR; ++iq) {
                score[iq] = 0.0f;
            }

            if (tiisg < NKPSG) {
                for (short iq = 0; iq < NQR; ++iq) {
                    FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                        score[iq] += max(pqk[ih*NKPSG + tiisg], 0.0f)*swq[iq*NHPTG + ih];
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tiisg < NKPSG) {
                const int ik = i_kv + tiisg;
                if (ik < args.n_kv) {
                    for (short iq = 0; iq < NQR; ++iq) {
                        if (ib + iq < n_batch) {
                            const int i_batch = i_batch_0 + ib + iq;

                            device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                            device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                            pd[ik] = score[iq] + (float) pm[ik];
                        }
                    }
                }
            }
        }

        return;
    }

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

// M1 fork: gather + pack form where each simdgroup scores FC_lightning_indexer_loop_nt key tiles in turn.
// Q and the head weights of all rounds are staged once per threadgroup, and the index list of the next tile is
// read before the keys of the current tile are used. Per key the arithmetic is that of the pack form above:
// same K and Q tiles, same multiply order, same ReLU/weight sum order, so the scores are the same bits.
constant short FC_lightning_indexer_loop_nt [[function_constant(FC_LIGHTNING_INDEXER + 5)]];

kernel void kernel_lightning_indexer_loop(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * kidx,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;
    const     short NT    = FC_lightning_indexer_loop_nt;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NTG   = 32*NSG;
    constexpr short NRMAX = NBPTG/2; // NH <= NHPTG/2, so a round holds at least 2 queries

    const short NQR = NHPTG/NH;

    const int i_stream  = tgpig.z;
    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);
    const int n_round   = (n_batch + NQR - 1)/NQR;

    threadgroup half4 sq4[NRMAX*NHPTG*DK4];
    threadgroup half * sq = (threadgroup half *) sq4;
    threadgroup float swq[NRMAX*NHPTG*NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];
    threadgroup half  sk [NSG*NKPSG*DK];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    // Q tiles of all rounds: row iq*NH + ih of round r is head ih of query r*NQR + iq, missing queries are zero
    for (int i = tiitg; i < n_round*NHPTG*DK4; i += NTG) {
        const short r  = i/(NHPTG*DK4);
        const short j  = i%(NHPTG*DK4);
        const short ir = j/DK4;
        const short i4 = j%DK4;
        const short iq = ir/NH;
        const short ih = ir%NH;
        const int   ib = r*NQR + iq;

        if (ib < n_batch) {
            device const char * pq = q + (i_batch_0 + ib)*args.nbq2 + i_stream*args.nbq3;
            sq4[r*NHPTG*DK4 + j] = half4(((device const float4 *) (pq + ih*args.nbq1))[i4]);
        } else {
            sq4[r*NHPTG*DK4 + j] = half4(0.0h);
        }
    }

    // head weights per round and query: zero outside the query's own NH rows
    for (int i = tiitg; i < n_round*NQR*NHPTG; i += NTG) {
        const short r  = i/(NQR*NHPTG);
        const short j  = i%(NQR*NHPTG);
        const short iq = j/NHPTG;
        const short ir = j%NHPTG;
        const int   ib = r*NQR + iq;

        float v = 0.0f;
        if (ir/NH == iq && ib < n_batch) {
            device const char * pw = w + (i_batch_0 + ib)*args.nbw1 + i_stream*args.nbw3;
            v = ((device const float *) pw)[ir%NH];
        }

        swq[r*NQR*NHPTG + j] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const int32_t * pidx = (device const int32_t *) kidx;

    const short lk = min(tiisg, (ushort) (NKPSG - 1));

    // tile t of this simdgroup; consecutive simdgroups take consecutive tiles
    const int tile_0 = tgpig.x*NSG*NT + sgitg;

    int i_kv = tile_0*NKPSG;

    bool valid = i_kv + lk < args.n_kv;
    int  row   = valid ? pidx[i_kv + lk] : 0;

    for (short t = 0; t < NT; ++t) {
        if (i_kv >= args.n_kv) {
            break;
        }

        const int  i_kv_n  = i_kv + NSG*NKPSG;
        const bool valid_n = t + 1 < NT && i_kv_n + lk < args.n_kv;
        const int  row_n   = valid_n ? pidx[i_kv_n + lk] : 0;

        simdgroup_half8x8 mk[DK8];

        // are the keys of this tile the rows r0, r0 + s, r0 + 2*s, ... with s > 0?
        const int  r0   = simd_sum(tiisg == 0 ? row : 0);
        const int  r1   = simd_sum(tiisg == 1 ? row : 0);
        const int  s    = r1 - r0;
        const uint nbad = simd_sum((valid && row == r0 + s*(int) lk) ? 0u : 1u);

        if (nbad == 0 && s > 0) {
            device const half * pk = (device const half *) (k + (int64_t) r0*args.nbk2 + i_stream*args.nbk3);

            const ulong epr = (ulong) s*(args.nbk2/sizeof(half));

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_load(mk[i], pk + 8*i, epr, 0, true);
            }
        } else {
            for (short i = tiisg; i < NKPSG*DK16; i += 32) {
                const short ik  = i/DK16;
                const short i16 = i%DK16;

                half4x4 tmp;

                if (i_kv + ik < args.n_kv) {
                    const int64_t krow = (int64_t) pidx[i_kv + ik];

                    device const half4x4 * kr = (device const half4x4 *) (k + krow*args.nbk2 + i_stream*args.nbk3);

                    dequantize_f16(kr + i16, 0, tmp);
                } else {
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        tmp[j] = half4(0.0h);
                    }
                }

                sk4x4[sgitg*NKPSG*DK16 + i] = tmp;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

        for (short r = 0; r < n_round; ++r) {
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + r*NHPTG*DK + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float score[NHPTG];
            for (short iq = 0; iq < NQR; ++iq) {
                score[iq] = 0.0f;
            }

            if (tiisg < NKPSG) {
                for (short iq = 0; iq < NQR; ++iq) {
                    FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                        score[iq] += max(pqk[ih*NKPSG + tiisg], 0.0f)*swq[r*NQR*NHPTG + iq*NHPTG + ih];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (tiisg < NKPSG) {
                const int ik = i_kv + tiisg;
                if (ik < args.n_kv) {
                    for (short iq = 0; iq < NQR; ++iq) {
                        const int ib = r*NQR + iq;
                        if (ib < n_batch) {
                            const int i_batch = i_batch_0 + ib;

                            device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                            device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                            pd[ik] = score[iq] + (float) pm[ik];
                        }
                    }
                }
            }
        }

        i_kv  = i_kv_n;
        valid = valid_n;
        row   = row_n;
    }
}

// self-check (GGML_METAL_INDEXER_GATHER_VERIFY): compare the scores of the gather form (ref) with the scores of the
// regular form (dst) bit by bit; on any difference dst is filled with NaN, which makes the output plainly wrong
kernel void kernel_lightning_indexer_cmp(
        constant ggml_metal_kargs_lightning_indexer & args,
        device       float * dst,
        device const float * ref,
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    const int n = args.n_kv*args.n_batch;

    threadgroup int tflag[256];

    int bad = 0;
    for (int i = tiitg; i < n; i += ntg.x) {
        if (as_type<uint>(dst[i]) != as_type<uint>(ref[i])) {
            bad = 1;
        }
    }
    tflag[tiitg] = bad;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int any = 0;
    for (int t = 0; t < (int) ntg.x; ++t) {
        any |= tflag[t];
    }

    if (any) {
        for (int i = tiitg; i < n; i += ntg.x) {
            dst[i] = as_type<float>(0x7fc00000u);
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;
