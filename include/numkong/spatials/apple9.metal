/**
 *  @file include/numkong/spatials/apple9.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Batched spatial distances using Apple family 9 SIMD-group matrices.
 *
 *  @sa c/numkong/spatials.h
 *  @sa include/numkong/dots/apple9.metal, whose tiles these entries run
 */
nk_define_cross_tile_metal_(angular, f16, apple9)
nk_define_cross_tile_metal_(angular, bf16, apple9)
nk_define_cross_tile_metal_(angular, e4m3, apple9)
nk_define_cross_tile_metal_(angular, e5m2, apple9)
nk_define_cross_tile_metal_(angular, e3m2, apple9)
nk_define_cross_tile_metal_(angular, e2m3, apple9)
nk_define_cross_tile_metal_(angular, e2m1, apple9)
nk_define_cross_tile_metal_(euclidean, f16, apple9)
nk_define_cross_tile_metal_(euclidean, bf16, apple9)
nk_define_cross_tile_metal_(euclidean, e4m3, apple9)
nk_define_cross_tile_metal_(euclidean, e5m2, apple9)
nk_define_cross_tile_metal_(euclidean, e3m2, apple9)
nk_define_cross_tile_metal_(euclidean, e2m3, apple9)
nk_define_cross_tile_metal_(euclidean, e2m1, apple9)
nk_define_cross_tile_metal_(angular, mxfp8e4m3, apple9)
nk_define_cross_tile_metal_(angular, mxfp8e5m2, apple9)
nk_define_cross_tile_metal_(angular, mxfp6e2m3, apple9)
nk_define_cross_tile_metal_(angular, mxfp6e3m2, apple9)
nk_define_cross_tile_metal_(angular, mxfp4, apple9)
nk_define_cross_tile_metal_(angular, nvfp4, apple9)
nk_define_cross_tile_metal_(euclidean, mxfp8e4m3, apple9)
nk_define_cross_tile_metal_(euclidean, mxfp8e5m2, apple9)
nk_define_cross_tile_metal_(euclidean, mxfp6e2m3, apple9)
nk_define_cross_tile_metal_(euclidean, mxfp6e3m2, apple9)
nk_define_cross_tile_metal_(euclidean, mxfp4, apple9)
nk_define_cross_tile_metal_(euclidean, nvfp4, apple9)
