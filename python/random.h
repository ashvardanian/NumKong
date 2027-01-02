/**
 *  @file python/random.h
 *  @author Vladimir Iglovikov
 *  @date August 19, 2026
 *  @brief Stateful random generator Python binding.
 */
#ifndef NUMKONG_PYTHON_RANDOM_H
#define NUMKONG_PYTHON_RANDOM_H

#include <Python.h>

extern PyTypeObject *RandomGeneratorType;
extern PyType_Spec RandomGenerator_spec;

#endif // NUMKONG_PYTHON_RANDOM_H
