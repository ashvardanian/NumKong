/**
 *  @file include/numkong/spatials/metal.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Metal kernels for batched angular and Euclidean distances.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/metal.metal, whose tiles these entries run
 */
nk_define_dots_tile_metal_(angular, i8, metal, nk_dots_tile_i8_metal_)
nk_define_dots_tile_metal_(angular, u8, metal, nk_dots_tile_u8_metal_)
nk_define_dots_tile_metal_(angular, i4, metal, nk_dots_tile_i4_metal_)
nk_define_dots_tile_metal_(angular, u4, metal, nk_dots_tile_u4_metal_)
nk_define_dots_tile_metal_(angular, f16, metal, nk_dots_tile_f16_metal_)
nk_define_dots_tile_metal_(angular, bf16, metal, nk_dots_tile_bf16_metal_)
nk_define_dots_tile_metal_(angular, e4m3, metal, nk_dots_tile_e4m3_metal_)
nk_define_dots_tile_metal_(angular, e5m2, metal, nk_dots_tile_e5m2_metal_)
nk_define_dots_tile_metal_(angular, e3m2, metal, nk_dots_tile_e3m2_metal_)
nk_define_dots_tile_metal_(angular, e2m3, metal, nk_dots_tile_e2m3_metal_)
nk_define_dots_tile_metal_(angular, e2m1, metal, nk_dots_tile_e2m1_metal_)
nk_define_dots_tile_metal_(euclidean, i8, metal, nk_dots_tile_i8_metal_)
nk_define_dots_tile_metal_(euclidean, u8, metal, nk_dots_tile_u8_metal_)
nk_define_dots_tile_metal_(euclidean, i4, metal, nk_dots_tile_i4_metal_)
nk_define_dots_tile_metal_(euclidean, u4, metal, nk_dots_tile_u4_metal_)
nk_define_dots_tile_metal_(euclidean, f16, metal, nk_dots_tile_f16_metal_)
nk_define_dots_tile_metal_(euclidean, bf16, metal, nk_dots_tile_bf16_metal_)
nk_define_dots_tile_metal_(euclidean, e4m3, metal, nk_dots_tile_e4m3_metal_)
nk_define_dots_tile_metal_(euclidean, e5m2, metal, nk_dots_tile_e5m2_metal_)
nk_define_dots_tile_metal_(euclidean, e3m2, metal, nk_dots_tile_e3m2_metal_)
nk_define_dots_tile_metal_(euclidean, e2m3, metal, nk_dots_tile_e2m3_metal_)
nk_define_dots_tile_metal_(euclidean, e2m1, metal, nk_dots_tile_e2m1_metal_)
nk_define_dots_tile_metal_(angular, mxfp8e4m3, metal, nk_dots_tile_mxfp8e4m3_metal_)
nk_define_dots_tile_metal_(angular, mxfp8e5m2, metal, nk_dots_tile_mxfp8e5m2_metal_)
nk_define_dots_tile_metal_(angular, mxfp6e2m3, metal, nk_dots_tile_mxfp6e2m3_metal_)
nk_define_dots_tile_metal_(angular, mxfp6e3m2, metal, nk_dots_tile_mxfp6e3m2_metal_)
nk_define_dots_tile_metal_(angular, mxfp4, metal, nk_dots_tile_mxfp4_metal_)
nk_define_dots_tile_metal_(angular, nvfp4, metal, nk_dots_tile_nvfp4_metal_)
nk_define_dots_tile_metal_(euclidean, mxfp8e4m3, metal, nk_dots_tile_mxfp8e4m3_metal_)
nk_define_dots_tile_metal_(euclidean, mxfp8e5m2, metal, nk_dots_tile_mxfp8e5m2_metal_)
nk_define_dots_tile_metal_(euclidean, mxfp6e2m3, metal, nk_dots_tile_mxfp6e2m3_metal_)
nk_define_dots_tile_metal_(euclidean, mxfp6e3m2, metal, nk_dots_tile_mxfp6e3m2_metal_)
nk_define_dots_tile_metal_(euclidean, mxfp4, metal, nk_dots_tile_mxfp4_metal_)
nk_define_dots_tile_metal_(euclidean, nvfp4, metal, nk_dots_tile_nvfp4_metal_)
