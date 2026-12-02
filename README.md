<div align="center">

# `no-fp8`

Single-header CUDA primitives for `FP8` (`E4M3FN` / `UE4M3`) decode onto `HFMA2` / `F32` and saturating RNE encode on pre-Hopper GPUs (`sm_60`, `sm_61`, `sm_75`).

<img src="assets/banner.png" width="420" alt="no-fp8">

</div>

## How It Works

- `E4M3FN` bits map directly into `half2 * 2^-8` via integer shifts/masks (branchless `NaN`-safe variants plus a zero-`PRMT` even/odd finite path for `HFMA2` overlap).
- Deferring the `2^8` (`256x`) factor avoids per-element `HMUL2`; `no_fp8_split_scale` splits `w_scale * 256` into an exact `2^k` `half2` input factor and `float` output scale.
- `F32` dequant helpers scale in `FP32` to avoid `1:64` `FP16` bottlenecks on `sm_61`, and `FP32 -> E4M3FN` RNE encoding uses zero `FP64`.

## Usage

```cuda
#include "no_fp8.cuh"

// Zero-PRMT even/odd decode for HFMA2 inner loops (values * 2^-8)
half2 even, odd, s_in;
float s_out;
no_fp8_e4m3x4_to_half2x2_eo_raw_finite(u32, even, odd);
no_fp8_split_scale(w_scale, s_in, s_out);
float sum = no_fp8_reduce_h2_raw(acc_h2); // (lo + hi) * 256.0f

// sm_61-safe F32 decode and zero-FP64 RNE encode
float2   f = no_fp8_e4m3x2_to_float2(u16);
uint16_t q = no_fp8_float2_to_e4m3x2(f);
```

## API

| Function | Description |
| --- | --- |
| `no_fp8_e4m3x2_to_half2_raw` | `E4M3FNx2` -> `half2 * 2^-8` (branchless, `NaN`-safe) |
| `no_fp8_e4m3x4_to_half2x2_raw` | `E4M3FNx4` -> `2x half2 * 2^-8` (branchless, `NaN`-safe) |
| `no_fp8_e4m3x4_to_half2x2_raw_finite` | `E4M3FNx4` -> `2x half2 * 2^-8` (finite inputs) |
| `no_fp8_e4m3x4_to_half2x2_eo_raw_finite` | Zero-`PRMT` even/odd unpack `E4M3FNx4` -> `2x half2 * 2^-8` |
| `no_fp8_e4m3x2_to_half2` | Exact `E4M3FNx2` -> `half2` (`* 256.0`) |
| `no_fp8_e4m3x4_to_half2x2` | Exact `E4M3FNx4` -> `2x half2` (`* 256.0`) |
| `no_fp8_e4m3_to_float` | Exact `E4M3FN` -> `float` (`FP32` scale, `sm_61`-safe) |
| `no_fp8_e4m3x2_to_float2` | Exact `E4M3FNx2` -> `float2` (`FP32` scale, `sm_61`-safe) |
| `no_fp8_reduce_h2_raw` | Horizontal `half2` sum scaled by `256.0f` |
| `no_fp8_split_scale` | Split `w_scale * 256.0f` into exact `2^k` `half2` + `float` remainder |
| `no_fp8_ue4m3_to_float` | `NVFP4` unsigned `E4M3` scale `* 0.5f` -> `float` (`0x7F`/`0xFF` -> `0.0f`) |
| `no_fp8_fp32_to_e4m3` | Saturating round-to-nearest-even `float` -> `E4M3FN` (zero `FP64`) |
| `no_fp8_float2_to_e4m3x2` | Packed 2-lane saturating RNE `float2` -> `E4M3FNx2` |

Header: [include/no_fp8.cuh](include/no_fp8.cuh) | License: [MIT](LICENSE)
