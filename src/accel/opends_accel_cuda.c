/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * opends_accel_cuda.c - CUDA implementation of the opends_accel.h interface.
 *
 * Defines the opends_accel_ops instance for CUDA and binds the active-ops
 * pointer opends_accel to it. The bounce launch lives in
 * opends_bounce_kernel_cuda.cu (the device translation unit); every other op
 * maps onto the CUDA driver API (cu*).
 */

#include "opends_accel.h"

#include <cuda.h>

/* The copy_stream kernel launcher, defined in the nvcc TU
 * (opends_bounce_kernel_cuda.cu). */
int cuda_copy_stream(uint64_t desc_dev, void *stream);
int cuda_stage_stream(uint64_t desc_dev, uint64_t turn_dev, uint64_t landed_dev,
                      void *stream);
int cuda_kernels_load(void);

static int
cuda_ctx_get(opends_accel_ctx_t *out)
{
	CUcontext ctx;
	CUresult rc = cuCtxGetCurrent(&ctx);
	if (rc != CUDA_SUCCESS)
		return (int)rc;
	if (!ctx)
		return -1;
	*out = ctx;
	return 0;
}

static void
cuda_ctx_set(opends_accel_ctx_t ctx)
{
	cuCtxSetCurrent((CUcontext)ctx);
}

static int
cuda_ctx_device(opends_accel_ctx_t ctx, int *ordinal)
{
	CUcontext prev;
	CUdevice dev;
	CUresult rc;

	rc = cuCtxPushCurrent((CUcontext)ctx);
	if (rc != CUDA_SUCCESS) {
		return (int)rc;
	}
	rc = cuCtxGetDevice(&dev);
	cuCtxPopCurrent(&prev);
	if (rc != CUDA_SUCCESS) {
		return (int)rc;
	}
	*ordinal = (int)dev;
	return 0;
}

static bool
cuda_ptr_is_dev(const void *ptr)
{
	unsigned int type = 0;
	CUresult rc;

	rc = cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
	                           (CUdeviceptr)ptr);
	return rc == CUDA_SUCCESS && type == CU_MEMORYTYPE_DEVICE;
}

static int
cuda_alloc_granularity(size_t *out)
{
	CUdevice dev;
	CUmemAllocationProp prop = {0};
	CUresult rc = cuCtxGetDevice(&dev);
	if (rc != CUDA_SUCCESS)
		return (int)rc;
	prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	prop.location.id = dev;
	rc = cuMemGetAllocationGranularity(out, &prop,
	                                   CU_MEM_ALLOC_GRANULARITY_MINIMUM);
	return (int)rc;
}

static int
cuda_host_alloc_mapped(size_t bytes, void **host, opends_accel_devptr_t *dptr)
{
	CUresult rc = cuMemHostAlloc(host, bytes,
	                             CU_MEMHOSTALLOC_DEVICEMAP |
	                                     CU_MEMHOSTALLOC_PORTABLE);
	if (rc != CUDA_SUCCESS)
		return (int)rc;
	CUdeviceptr d = 0;
	rc = cuMemHostGetDevicePointer(&d, *host, 0);
	if (rc != CUDA_SUCCESS) {
		cuMemFreeHost(*host);
		*host = NULL;
		return (int)rc;
	}
	*dptr = (opends_accel_devptr_t)d;
	return 0;
}

static void
cuda_host_free(void *host)
{
	cuMemFreeHost(host);
}

static int
cuda_host_pin(void *host, size_t bytes, opends_accel_devptr_t *dptr)
{
	CUdeviceptr d = 0;
	CUresult rc;

	rc = cuMemHostRegister(host, bytes, CU_MEMHOSTREGISTER_DEVICEMAP);
	if (rc != CUDA_SUCCESS) {
		return (int)rc;
	}
	if (dptr) {
		rc = cuMemHostGetDevicePointer(&d, host, 0);
		if (rc != CUDA_SUCCESS) {
			cuMemHostUnregister(host);
			return (int)rc;
		}
		*dptr = (opends_accel_devptr_t)d;
	}
	return 0;
}

static void
cuda_host_unpin(void *host)
{
	cuMemHostUnregister(host);
}

static int
cuda_copy(void *dst, const void *src, size_t bytes)
{
	return (int)cuMemcpy((CUdeviceptr)dst, (CUdeviceptr)src, bytes);
}

static int
cuda_copy_to_dev_async(void *dst, const void *src, size_t bytes)
{
	return (int)cuMemcpyHtoDAsync((CUdeviceptr)dst, src, bytes, NULL);
}

static int
cuda_fill_dev_async(void *dst, size_t bytes)
{
	return (int)cuMemsetD8Async((CUdeviceptr)dst, 0, bytes, NULL);
}

static int
cuda_copy_from_dev_async(void *dst, const void *src, size_t bytes,
                         opends_accel_stream_t s)
{
	return (int)cuMemcpyDtoHAsync(dst, (CUdeviceptr)src, bytes,
	                              (CUstream)s);
}

static int
cuda_stream_write_value32(opends_accel_stream_t s, opends_accel_devptr_t addr,
                          uint32_t value)
{
	return (int)cuStreamWriteValue32((CUstream)s, (CUdeviceptr)addr, value,
	                                 CU_STREAM_WRITE_VALUE_DEFAULT);
}

static int
cuda_stream_wait_value32_geq(opends_accel_stream_t s,
                             opends_accel_devptr_t addr, uint32_t value)
{
	return (int)cuStreamWaitValue32((CUstream)s, (CUdeviceptr)addr, value,
	                                CU_STREAM_WAIT_VALUE_GEQ);
}

static int
cuda_launch_host_func(opends_accel_stream_t s, void (*fn)(void *), void *arg)
{
	return (int)cuLaunchHostFunc((CUstream)s, (CUhostFn)fn, arg);
}

static const struct opends_accel_ops cuda_ops = {
        .xnvme_be = "upcie-cuda",
        .load = cuda_kernels_load,
        .ctx_get = cuda_ctx_get,
        .ctx_set = cuda_ctx_set,
        .ctx_device = cuda_ctx_device,
        .ptr_is_dev = cuda_ptr_is_dev,
        .alloc_granularity = cuda_alloc_granularity,
        .host_alloc_mapped = cuda_host_alloc_mapped,
        .host_free = cuda_host_free,
        .host_pin = cuda_host_pin,
        .host_unpin = cuda_host_unpin,
        .copy = cuda_copy,
        .copy_to_dev_async = cuda_copy_to_dev_async,
        .fill_dev_async = cuda_fill_dev_async,
        .copy_from_dev_async = cuda_copy_from_dev_async,
        .stream_write_value32 = cuda_stream_write_value32,
        .stream_wait_value32_geq = cuda_stream_wait_value32_geq,
        .launch_host_func = cuda_launch_host_func,
        .copy_stream = cuda_copy_stream,
        .stage_stream = cuda_stage_stream,
};

const struct opends_accel_ops *const opends_accel = &cuda_ops;
