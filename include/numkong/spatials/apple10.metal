/**
 *  @file include/numkong/spatials/apple10.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Batched spatial distances using Apple family 10 matrix operations.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/apple10.metal, whose tiles these entries run
 */

nk_define_dots_tile_metal_(angular, i8, apple10, nk_dots_tile_i8_apple10_)
nk_define_dots_tile_metal_(angular, u8, apple10, nk_dots_tile_u8_apple10_)
nk_define_dots_tile_metal_(angular, f16, apple10, nk_dots_tile_f16_apple10_)
nk_define_dots_tile_metal_(angular, bf16, apple10, nk_dots_tile_bf16_apple10_)
nk_define_dots_tile_metal_(angular, e4m3, apple10, nk_dots_tile_e4m3_apple10_)
nk_define_dots_tile_metal_(angular, e5m2, apple10, nk_dots_tile_e5m2_apple10_)
nk_define_dots_tile_metal_(angular, e3m2, apple10, nk_dots_tile_e3m2_apple10_)
nk_define_dots_tile_metal_(angular, e2m3, apple10, nk_dots_tile_e2m3_apple10_)
nk_define_dots_tile_metal_(angular, e2m1, apple10, nk_dots_tile_e2m1_apple10_)
nk_define_dots_tile_metal_(euclidean, i8, apple10, nk_dots_tile_i8_apple10_)
nk_define_dots_tile_metal_(euclidean, u8, apple10, nk_dots_tile_u8_apple10_)
nk_define_dots_tile_metal_(euclidean, f16, apple10, nk_dots_tile_f16_apple10_)
nk_define_dots_tile_metal_(euclidean, bf16, apple10, nk_dots_tile_bf16_apple10_)
nk_define_dots_tile_metal_(euclidean, e4m3, apple10, nk_dots_tile_e4m3_apple10_)
nk_define_dots_tile_metal_(euclidean, e5m2, apple10, nk_dots_tile_e5m2_apple10_)
nk_define_dots_tile_metal_(euclidean, e3m2, apple10, nk_dots_tile_e3m2_apple10_)
nk_define_dots_tile_metal_(euclidean, e2m3, apple10, nk_dots_tile_e2m3_apple10_)
nk_define_dots_tile_metal_(euclidean, e2m1, apple10, nk_dots_tile_e2m1_apple10_)
nk_define_dots_tile_metal_(angular, mxfp8e4m3, apple10, nk_dots_tile_mxfp8e4m3_apple10_)
nk_define_dots_tile_metal_(angular, mxfp8e5m2, apple10, nk_dots_tile_mxfp8e5m2_apple10_)
nk_define_dots_tile_metal_(angular, mxfp6e2m3, apple10, nk_dots_tile_mxfp6e2m3_apple10_)
nk_define_dots_tile_metal_(angular, mxfp6e3m2, apple10, nk_dots_tile_mxfp6e3m2_apple10_)
nk_define_dots_tile_metal_(angular, mxfp4, apple10, nk_dots_tile_mxfp4_apple10_)
nk_define_dots_tile_metal_(angular, nvfp4, apple10, nk_dots_tile_nvfp4_apple10_)
nk_define_dots_tile_metal_(euclidean, mxfp8e4m3, apple10, nk_dots_tile_mxfp8e4m3_apple10_)
nk_define_dots_tile_metal_(euclidean, mxfp8e5m2, apple10, nk_dots_tile_mxfp8e5m2_apple10_)
nk_define_dots_tile_metal_(euclidean, mxfp6e2m3, apple10, nk_dots_tile_mxfp6e2m3_apple10_)
nk_define_dots_tile_metal_(euclidean, mxfp6e3m2, apple10, nk_dots_tile_mxfp6e3m2_apple10_)
nk_define_dots_tile_metal_(euclidean, mxfp4, apple10, nk_dots_tile_mxfp4_apple10_)
nk_define_dots_tile_metal_(euclidean, nvfp4, apple10, nk_dots_tile_nvfp4_apple10_)
nk_define_dots_tile_metal_(angular, i4, apple10, nk_dots_tile_i4_apple10_)
nk_define_dots_tile_metal_(angular, u4, apple10, nk_dots_tile_u4_apple10_)
nk_define_dots_tile_metal_(angular, small_i4, apple10, nk_dots_tile_small_i4_apple10_)
nk_define_dots_tile_metal_(angular, small_u4, apple10, nk_dots_tile_small_u4_apple10_)
nk_define_dots_tile_metal_(euclidean, i4, apple10, nk_dots_tile_i4_apple10_)
nk_define_dots_tile_metal_(euclidean, u4, apple10, nk_dots_tile_u4_apple10_)
nk_define_dots_tile_metal_(euclidean, small_i4, apple10, nk_dots_tile_small_i4_apple10_)
nk_define_dots_tile_metal_(euclidean, small_u4, apple10, nk_dots_tile_small_u4_apple10_)
