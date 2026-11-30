/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Backend-owned buffer at accelerator 0, for the acquire callbacks that
 * report failure as NULL.
 */
#ifndef TEST_MEM_H_
#define TEST_MEM_H_

#include "opends.h"

#include <stddef.h>

static inline void *
test_dev_alloc(size_t size)
{
	void *buf = NULL;
	opends_error_t err;

	err = opends_mem_alloc(size, OPENDS_MEM_GPU, 0, &buf);
	return err.err == OPENDS_SUCCESS ? buf : NULL;
}

#endif /* TEST_MEM_H_ */
