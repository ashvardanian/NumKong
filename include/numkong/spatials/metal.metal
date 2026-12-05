/**
 *  @file include/numkong/spatials/metal.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Metal kernels for batched angular and Euclidean distances.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/metal.metal, whose tiles these entries run
 */
nk_define_cross_tile_metal_(angular, i8, metal)
nk_define_cross_tile_metal_(angular, u8, metal)
nk_define_cross_tile_metal_(angular, i4, metal)
nk_define_cross_tile_metal_(angular, u4, metal)
nk_define_cross_tile_metal_(angular, f16, metal)
nk_define_cross_tile_metal_(angular, bf16, metal)
nk_define_cross_tile_metal_(angular, e4m3, metal)
nk_define_cross_tile_metal_(angular, e5m2, metal)
nk_define_cross_tile_metal_(angular, e3m2, metal)
nk_define_cross_tile_metal_(angular, e2m3, metal)
nk_define_cross_tile_metal_(angular, e2m1, metal)
nk_define_cross_tile_metal_(euclidean, i8, metal)
nk_define_cross_tile_metal_(euclidean, u8, metal)
nk_define_cross_tile_metal_(euclidean, i4, metal)
nk_define_cross_tile_metal_(euclidean, u4, metal)
nk_define_cross_tile_metal_(euclidean, f16, metal)
nk_define_cross_tile_metal_(euclidean, bf16, metal)
nk_define_cross_tile_metal_(euclidean, e4m3, metal)
nk_define_cross_tile_metal_(euclidean, e5m2, metal)
nk_define_cross_tile_metal_(euclidean, e3m2, metal)
nk_define_cross_tile_metal_(euclidean, e2m3, metal)
nk_define_cross_tile_metal_(euclidean, e2m1, metal)
nk_define_cross_tile_metal_(angular, mxfp8e4m3, metal)
nk_define_cross_tile_metal_(angular, mxfp8e5m2, metal)
nk_define_cross_tile_metal_(angular, mxfp6e2m3, metal)
nk_define_cross_tile_metal_(angular, mxfp6e3m2, metal)
nk_define_cross_tile_metal_(angular, mxfp4, metal)
nk_define_cross_tile_metal_(angular, nvfp4, metal)
nk_define_cross_tile_metal_(euclidean, mxfp8e4m3, metal)
nk_define_cross_tile_metal_(euclidean, mxfp8e5m2, metal)
nk_define_cross_tile_metal_(euclidean, mxfp6e2m3, metal)
nk_define_cross_tile_metal_(euclidean, mxfp6e3m2, metal)
nk_define_cross_tile_metal_(euclidean, mxfp4, metal)
nk_define_cross_tile_metal_(euclidean, nvfp4, metal)
