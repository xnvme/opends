/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * The CUDA names the aisio tests use, on HIP.
 *
 * The tests are written against CUDA. With accel_backend=rocm this directory
 * is first on their include path, so <cuda.h> and <cuda_runtime.h> are these
 * files. Only the names the tests use are here.
 */
#ifndef TEST_HIP_CUDA_H_
#define TEST_HIP_CUDA_H_

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include <hip/hip_runtime_api.h>

/* Below 13000, so the tests call cuCtxCreate as hipCtxCreate is called */
#define CUDA_VERSION 0
#define CUDA_SUCCESS hipSuccess

#define CUDA_ERROR_NOT_READY hipErrorNotReady
#define CUDA_CB

typedef hipError_t CUresult;
typedef hipCtx_t CUcontext;
typedef hipDevice_t CUdevice;
typedef hipDeviceptr_t CUdeviceptr;
typedef hipStream_t CUstream;

#define cuInit hipInit
#define cuDeviceGet hipDeviceGet
#define cuCtxCreate hipCtxCreate
#define cuCtxDestroy hipCtxDestroy
#define cuCtxGetCurrent hipCtxGetCurrent
#define cuCtxSetCurrent hipCtxSetCurrent

#define CU_STREAM_DEFAULT hipStreamDefault
#define CU_STREAM_NON_BLOCKING hipStreamNonBlocking
#define cuStreamCreate hipStreamCreateWithFlags
#define cuStreamDestroy hipStreamDestroy
#define cuStreamQuery hipStreamQuery
#define cuStreamSynchronize hipStreamSynchronize
#define cuLaunchHostFunc hipLaunchHostFunc

#define CU_MEMHOSTALLOC_PORTABLE hipHostMallocPortable
#define cuMemHostAlloc hipHostMalloc
#define cuMemFreeHost hipHostFree
#define cuMemAlloc hipMalloc
#define cuMemFree hipFree
#define cuMemsetD8 hipMemsetD8
#define cuMemcpyDtoHAsync hipMemcpyDtoHAsync

typedef hipError_t cudaError_t;

#define cudaSuccess hipSuccess
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaPointerAttributes hipPointerAttribute_t

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemset hipMemset
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaGetErrorString hipGetErrorString

#endif /* TEST_HIP_CUDA_H_ */
