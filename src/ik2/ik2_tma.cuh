#pragma once
// src/ik2/ik2_tma.cuh - Blackwell (sm_120+) TMA bulk host->device copies.
//
// blackwellsmatter.com note #011: on SM120 (GB202 / RTX 5090) cp.async.bulk host->VRAM reaches 52.2 GB/s,
// above what cudaMemcpyAsync H2D gets there.  Opt-in and arch-gated: IK2_TMA_H2D=1 and sm_120+ (pr.major >= 12;
// B300's sm_103a is major 10 and is NOT covered by the note).  Every call falls back to the caller's
// cudaMemcpyAsync when unsupported (env off, wrong arch, unaligned, or too small).
//
// The source must be pinned / mapped host memory (cudaHostAlloc, cudaHostRegister, managed): cp.async.bulk
// reads it through the device's global address space, pageable RAM would fault.  The expert pools (Ly.host)
// are pinned, so copy_in() is the first caller; a pageable source (e.g. the parked KV vectors) must keep
// cudaMemcpyAsync.
#include <cstddef>
#include <cuda_runtime.h>

// cached: IK2_TMA_H2D=1 and the current device is sm_120+ with the smem opt-in done
bool ik2_tma_h2d_supported();
// Issues the copy as cp.async.bulk on stream s and returns true; returns false when not applicable, in which
// case the caller must do its own cudaMemcpyAsync.  Requires 16-byte aligned dst / src, bytes % 16 == 0 and
// bytes >= 128 KiB (the staging chunk).
bool ik2_tma_h2d_async(void* dst, const void* src, size_t bytes, cudaStream_t s);
