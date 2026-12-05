/**
 *  @file src/capabilities/neonhalf.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonhalf kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h"

#include "numkong/scalar/neonhalf.h"
#include "numkong/each/neonhalf.h"
#include "numkong/trigonometry/neonhalf.h"
