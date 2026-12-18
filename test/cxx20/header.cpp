/**
 *  @file test/cxx20/header.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief A C++20 unit of @c numkong::header , which must keep its standard.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "numkong/numkong.h" // `NUMKONG_CXX_STANDARD_`

static_assert(NUMKONG_HEADER_ONLY, "numkong::header must compile the kernels inline");
static_assert(NUMKONG_CXX_STANDARD_ == 202002L, "numkong::header raised its consumer's C++ standard");
