# no-fp8

Single-header CUDA primitives decoding `FP8` (`E4M3FN` / `UE4M3`) onto `HFMA2` / `FP32` with deferred `256x` scaling and branchless `FP32 -> E4M3FN` rounding on GPUs without native `FP8`.

## Usage

```cuda
#include "no_fp8.cuh"

__device__ float dot_fp8x4(uint32_t w_e4m3x4, half2 a01, half2 a23, float w_scale) {
    // Split (w_scale * 256.0f) into an exact 2^k half2 pre-scale + residual float.
    half2 s_in;
    float s_out;
    no_fp8_split_scale(w_scale, s_in, s_out);

    half2 lo, hi;
    no_fp8_e4m3x4_to_half2x2_raw_finite(w_e4m3x4, lo, hi);

    half2 acc = __hmul2(lo, __hmul2(a01, s_in));
    acc = __hfma2(hi, __hmul2(a23, s_in), acc);
    return (__low2float(acc) + __high2float(acc)) * s_out;
}
```

## API

| Function | Output / Behavior |
| :--- | :--- |
| `no_fp8_e4m3x2_to_half2_raw(u16)` | NaN-safe branchless `E4M3x2 -> half2 * 2^-8` |
| `no_fp8_e4m3x4_to_half2x2_raw(u32, lo, hi)` | NaN-safe branchless `E4M3x4 -> 2x half2 * 2^-8` |
| `no_fp8_e4m3x4_to_half2x2_raw_finite(u32, lo, hi)` | Finite-only `E4M3x4 -> 2x half2 * 2^-8` |
| `no_fp8_e4m3x4_to_half2x2_eo_raw(u32, even, odd)` | Zero-PRMT even/odd `2x half2 * 2^-8` (NaN-safe) |
| `no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u32, even, odd)` | Zero-PRMT even/odd `2x half2 * 2^-8` (finite) |
| `no_fp8_e4m3x2_to_half2(u16)` | Exact `E4M3x2 -> half2` (`sm_61`-safe) |
| `no_fp8_e4m3x4_to_half2x2(u32, lo, hi)` | Exact `E4M3x4 -> 2x half2` (`sm_61`-safe) |
| `no_fp8_e4m3_to_float(x)` | Exact scalar `E4M3 -> float` (no PRMT) |
| `no_fp8_e4m3x2_to_float2(u16)` | Exact `E4M3x2 -> float2` (`HMUL2` on `sm_60`/`75`, `F32` on `sm_61`) |
| `no_fp8_reduce_h2_raw(acc_h2)` | Horizontal `half2 -> float * 256.0f` reduction |
| `no_fp8_split_scale(w_scale, s_in_h2, s_out_f32)` | Branchless split of `w_scale * 256.0f` into `2^k` `half2` + `float` |
| `no_fp8_ue4m3_to_float(x)` | NVFP4 unsigned `E4M3` scale `* 0.5f` (for `2x` `E2M1` tables) |
| `no_fp8_fp32_to_e4m3(x)` | Branchless saturating RNE `FP32 -> E4M3FN` (zero `FP64`) |
| `no_fp8_float2_to_e4m3x2(v)` | Packed 2-lane `float2 -> E4M3FNx2` |

Header: [include/no_fp8.cuh](include/no_fp8.cuh)
