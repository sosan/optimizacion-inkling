cmake_minimum_required(VERSION 3.24)

# Self-contained Inkling 2 Mini engine. CUDA by default; AMD HIP with
# -DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON -DAMDGPU_TARGETS=gfx1201.
# For HIP we use hipcc as the C++ compiler instead of CMake's HIP language:
# the latter passes -x hip to the host-only .cpp sources of a mixed-language target.
if(STRATA_ENABLE_HIP)
  set(CMAKE_CXX_COMPILER hipcc CACHE FILEPATH "")
endif()
project(inkling_custom_engine LANGUAGES CXX)

# The revision the binary was built from, so a run on a GPU box can be tied to a commit. Read from git
# when the source is a checkout; "unknown" when it is not (a tarball, a vendored copy).
set(IK2_REVISION "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE IK2_GIT_REV
                  ERROR_QUIET
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(IK2_GIT_REV)
    set(IK2_REVISION "${IK2_GIT_REV}")
  endif()
endif()
message(STATUS "inkling-custom-engine revision: ${IK2_REVISION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STRATA_ENABLE_HIP "Build the ik2 kernels with AMD HIP instead of CUDA" OFF)
option(STRATA_HIP_IK2_SPIKE "Also build the RDNA4 expert GEMM benchmark" OFF)

find_package(Threads REQUIRED)

set(IK2_GPU_SOURCES src/ik2/ik2_kernels.cu src/ik2/ik2_main.cu src/ik2/ik2_draft.cu src/ik2/ik2_qwen4.cu)
# The engine's own sources, as one list: under HIP every .cu here has to be declared CXX below or CMake has
# no rule for it and simply never builds it - the link then fails on the symbols those files own, which is
# what happened when the qwen4 half of the engine was added and only IK2_GPU_SOURCES was declared.
set(IK2_ENGINE_SOURCES
  src/ik2/ik2_main.cu
  src/ik2/ik2_df2.cu
  src/ik2/ik2_head_proj.cu
  src/ik2/ik2_cvec.cu
  src/ik2/ik2_draft.cu
  src/ik2/ik2_qwen4.cu
  src/ik2/ik2_qwen4_gdn.cu
  src/ik2/ik2_qwen4_proj.cu
  src/ik2/ik2_qwen4_state.cu
  src/ik2/ik2_qwen4_qsa.cu
  src/ik2/ik2_qwen4_moe.cu
  src/ik2/ik2_qwen4_experts.cu
  src/ik2/ik2_qwen4_layer.cu
  src/ik2/ik2_qwen4_batch.cu
  src/ik2/ik2_qwen4_mtp.cu
  src/kernels/cuda/ple.cu
  src/ik2/ik2_qwen4_prefill.cu
  src/ik2/ik2_qwen4_sample.cu
  src/ik2/ik2_qwen4_model.cu
  src/ik2/ik2_qwen4_serve.cpp
  src/ik2/ik2_qwen4_serve.cu
  src/ik2/ik2_qwen4_geom.cpp
  src/ik2/ik2_qwen4_bind.cpp
  src/ik2/ik2_qwen4_ple_table.cpp
  src/ik2/ik2_qwen4_ngram.cpp
  src/ik2/ik2_df2_pack.cpp
  src/ik2/ik2_bpe.cpp
  src/ik2/ik2_cpu.cpp)
# llama.cpp's IQ / native GGUF dot kernels (issue #19: the fused path for small quants).
set(IQ_GPU_SOURCES src/kernels/cuda/iq_kernels.cu src/kernels/cuda/native_mmvq.cu)
# The Strata kernel set the qwen4exp path needs, brought in from the engine tree (engine/src/kernels/cuda):
# the gated delta-net's recurrence / conv / norms, the QSA layer's cache and selection, and the elementwise
# and bf16 helpers they call.  Before this they were declared (include/strata/kernels/*.hpp) but NOT
# implemented here, so the qwen4exp headers were wired with nothing behind them.
set(STRATA_KERNEL_SOURCES
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/bf16_gemv.cu
  # the QSA layer's partial NEOX rope (the table-based one: the engine's, not ik2's 128-channel inkling2 rope)
  # and the MoE router's top-k over the softmax.
  src/kernels/cuda/rope.cu
  src/kernels/cuda/router_top10.cu
  # la residual conectora (hyper-connections): gr_read/gr_write + su norma ponderada y sus post-ops.
  src/kernels/cuda/gr.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_gr_postops.cu
  # el vector de control sobre la pila residual (seam 5.6)
  src/kernels/cuda/cvec.cu
  # el drafter DFlash2: la conv agrupada dinamica, la atencion de ventana, los cuantizadores y el selector.
  src/ik2/ik2_df2_kernels.cu
  src/ik2/ik2_df2_pdl.cu
)

if(STRATA_ENABLE_HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  # Upstream PR #26 guards the gfx1151/turbo6 paths with STRATA_USE_HIP (set by the full Maya CMake).
  add_compile_definitions(STRATA_USE_HIP=1)
  set(IK2_GPU_BLAS roc::hipblas)
  set(IK2_GPU_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat")
  # No CUDA/HIP CMake language is enabled, so .cu must be declared as CXX explicitly; hipcc
  # compiles them as device code thanks to -x hip. The .cpp files stay plain host C++.
  set_source_files_properties(${IK2_GPU_SOURCES} ${IQ_GPU_SOURCES} ${STRATA_KERNEL_SOURCES} ${IK2_ENGINE_SOURCES}
    PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;hip")
  set(IK2_GPU_TESTS)
  # ik2_fuse_test / ik2_experts_test / ik2_dsc_test exercise AMD-only paths (PR #25/#26).
  foreach(t ik2_expert_bench ik2_kernels_test ik2_cvec_test)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${t}.cu")
      list(APPEND IK2_GPU_TESTS ${t})
      set_source_files_properties(tests/${t}.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;hip")
    endif()
  endforeach()
  message(STATUS "Inkling: HIP (${AMDGPU_TARGETS}) with hip_compat headers")
else()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(IK2_GPU_BLAS CUDA::cublas)
  set(IK2_GPU_INCLUDE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

add_library(inkling_custom_kernels STATIC src/ik2/ik2_kernels.cu ${IQ_GPU_SOURCES} ${STRATA_KERNEL_SOURCES})
set_target_properties(inkling_custom_kernels PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(inkling_custom_kernels PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml"
  ${IK2_GPU_INCLUDE}
)

add_executable(inkling-custom-engine ${IK2_ENGINE_SOURCES})
target_compile_definitions(inkling-custom-engine PRIVATE IK2_BUILD_REVISION="${IK2_REVISION}")
target_include_directories(inkling-custom-engine PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
  ${IK2_GPU_INCLUDE}
)
target_link_libraries(inkling-custom-engine PRIVATE
  inkling_custom_kernels
  ${IK2_GPU_BLAS}
  Threads::Threads
)

# Kernel A/B and parity harnesses (upstream PRs #8, #25, #26)
if(STRATA_ENABLE_HIP)
  foreach(t ${IK2_GPU_TESTS})
    add_executable(${t} tests/${t}.cu)
    set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
    target_include_directories(${t} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})
    target_link_libraries(${t} PRIVATE inkling_custom_kernels ${IK2_GPU_BLAS} Threads::Threads)
  endforeach()
else()
  # The expert A/B benchmark is useful on CUDA too: issue #19's scalar IQ decoders have to be
  # measured against NVFP4 before deciding whether a dedicated matrix kernel is worth it.
  add_executable(ik2_expert_bench tests/ik2_expert_bench.cu)
  target_include_directories(ik2_expert_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})
  target_link_libraries(ik2_expert_bench PRIVATE inkling_custom_kernels ${IK2_GPU_BLAS} Threads::Threads)
  # El vector de control (seam 5.6) contra una referencia de host: necesita GPU.
  add_executable(ik2_cvec_test tests/ik2_cvec_test.cu)
  target_include_directories(ik2_cvec_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})
  target_link_libraries(ik2_cvec_test PRIVATE inkling_custom_kernels ${IK2_GPU_BLAS} Threads::Threads)

  # Upstream PR #31: prompt NVFP4 grouped GEMMs, decode + cuBLAS against the kernel variants.
  add_executable(ik2_pf_bench tests/ik2_pf_bench.cu)
  target_include_directories(ik2_pf_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})
  target_link_libraries(ik2_pf_bench PRIVATE inkling_custom_kernels ${IK2_GPU_BLAS} Threads::Threads)

  # Seam `gpu` device query (DESIGN.md "5.1"): the only file that needs a GPU.  Builds as a probe that prints
  # Facts from read(); link it from the engine when integrating.  CUDA runtime only (no kernels / BLAS).
  add_executable(ik2_gpu_device src/ik2/ik2_gpu_device.cu)
  target_include_directories(ik2_gpu_device PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})
  # SM120A build flag for has_block_scaled_mma (cc == 120); off by default.
  if(IK2_HAS_SM120A)
    target_compile_definitions(ik2_gpu_device PRIVATE IK2_HAS_SM120A=1)
  endif()

  # DFlash2 drafter device pieces (z-lab/dflash): the grouped dynamic causal convolution and the fused
  # CandidateSelector.  Builds as a probe that validates both kernels against the host reference in
  # ik2_dflash2.cuh on real hardware; link it from the engine when integrating.
  add_executable(ik2_dflash2_device src/ik2/ik2_dflash2.cu)
  target_include_directories(ik2_dflash2_device PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" ${IK2_GPU_INCLUDE})

  # The qwen4exp GDN layer's projections: three FP16 GEMMs and two BF16 GEMVs.  Builds as a probe that
  # validates them against the host reference in ik2_qwen4_proj_ref.cuh on real hardware, with synthetic
  # weights (no model needed); link it from the engine when integrating.
  add_executable(ik2_qwen4_proj_device src/ik2/ik2_qwen4_proj.cu)
  target_include_directories(ik2_qwen4_proj_device PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include" ${IK2_GPU_INCLUDE})
  target_compile_definitions(ik2_qwen4_proj_device PRIVATE IK2_QWEN4_PROJ_PROBE=1)
  target_link_libraries(ik2_qwen4_proj_device PRIVATE inkling_custom_kernels ${IK2_GPU_BLAS} Threads::Threads)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
   CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|HIP")
  find_package(OpenMP QUIET COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_sources(inkling-custom-engine PRIVATE src/ik2/ik2_cpu_deep.cpp)
    set_source_files_properties(src/ik2/ik2_cpu_deep.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    target_compile_definitions(inkling-custom-engine PRIVATE IK2_HOST_AVX2=1)
    target_link_libraries(inkling-custom-engine PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

# Seam `tier` (port of seppia's tier::Store, DESIGN.md "Tiered expert residency"): a host-only C++ test,
# no CUDA / no GPU.  Runs under ctest on any platform:  ctest --test-dir build -R ik2_tier
enable_testing()
add_executable(ik2_tier_test tests/ik2_tier_test.cpp)
target_include_directories(ik2_tier_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_tier_test COMMAND ik2_tier_test)

# Seam `kv` (port of seppia's kv format descriptor, DESIGN.md "5.2 KV Format"): host-only C++, no CUDA / no GPU.
add_executable(ik2_kv_test tests/ik2_kv_test.cpp)
target_include_directories(ik2_kv_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_kv_test COMMAND ik2_kv_test)

# Seam `weights` (port of seppia's quant-type / policy / storage_bytes seam, DESIGN.md "5.4 Weights"): host-only.
add_executable(ik2_weights_test tests/ik2_weights_test.cpp)
target_include_directories(ik2_weights_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_weights_test COMMAND ik2_weights_test)

# Seam `edit` (port of seppia's patch parser / host applier, DESIGN.md "5.6 Edit"): host-only.
add_executable(ik2_edit_test tests/ik2_edit_test.cpp)
target_include_directories(ik2_edit_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_edit_test COMMAND ik2_edit_test)

# Seam `gpu` (port of seppia's gpu profile seam, DESIGN.md "5.1 GPU Profile"): host-only core test (pick /
# is_supported / fit_ctx / describe).  The device query read() lives in ik2_gpu_device.cu (CUDA branch below).
add_executable(ik2_gpu_test tests/ik2_gpu_test.cpp)
target_include_directories(ik2_gpu_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_gpu_test COMMAND ik2_gpu_test)

# Seam `drafter` (port of seppia's draft seam host-only core, DESIGN.md "5.4 Drafter"): Kind/Mode/Settings/
# Proposal invariants + settings_from_env.  The device drafter is the engine's own (src/ik2/ik2_draft.{hpp,cu}).
add_executable(ik2_drafter_test tests/ik2_drafter_test.cpp)
target_include_directories(ik2_drafter_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_drafter_test COMMAND ik2_drafter_test)

# SealKV host reference (arXiv:2612.02036): trellis-coded KV compression - frame layout, RHT, BMS, CPTC
# Viterbi (fixed-point + exact), fused-attention math, bit accounting.  Host-only C++, no CUDA / no GPU.
add_executable(ik2_sealkv_test tests/ik2_sealkv_test.cpp)
target_include_directories(ik2_sealkv_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_sealkv_test COMMAND ik2_sealkv_test)

# DFlash2 drafter (z-lab/dflash): the host-side contract + the reference math for the device pieces (the grouped
# dynamic causal convolution and the fused CandidateSelector).  Host-only C++, no CUDA / no GPU.
add_executable(ik2_dflash2_test tests/ik2_dflash2_test.cpp)
target_include_directories(ik2_dflash2_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_dflash2_test COMMAND ik2_dflash2_test)

# The qwen4exp GDN layer's semantics (the gated delta-net's conv, the SiLU-before-split order, the l2 norm,
# the gates and the recurrence): host-only C++, no CUDA / no GPU.  This is the ground truth the device half
# (src/ik2/ik2_qwen4_gdn.cu over the Strata kernels) is checked against.
add_executable(ik2_qwen4_gdn_test tests/ik2_qwen4_gdn_test.cpp)
target_include_directories(ik2_qwen4_gdn_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_gdn_test COMMAND ik2_qwen4_gdn_test)

# The IQ decodes the GSQ-RCO packs use (IQ1_S, IQ3_S, IQ1_M) against ggml's own dequantizers: host-only C++,
# no CUDA / no GPU.  The oracle is third_party/ggml's tables and code.
add_executable(ik2_iq_types_test tests/ik2_iq_types_test.cpp)
target_include_directories(ik2_iq_types_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
                                                    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
add_test(NAME ik2_iq_types_test COMMAND ik2_iq_types_test)

# The Q2_K / Q3_K decodes (the GSQ-RCO Q4_K_S file stores ten of its 911 tensors in them) against ggml's own
# dequantizers AND the engine's: host-only C++, no CUDA / no GPU.
add_executable(ik2_kq_types_test tests/ik2_kq_types_test.cpp engine/src/quant/dequant.cpp)
target_include_directories(ik2_kq_types_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
                                                    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml"
                                                    "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
add_test(NAME ik2_kq_types_test COMMAND ik2_kq_types_test)

# The qwen4exp GDN layer's projections (the five matrix products that read the residual): the layout of the
# weights and the f16 / bf16 conversions the two GEMV paths depend on.  Host-only C++, no CUDA / no GPU.
# the complete layer's host-testable half: the scratch's size against the buffers the layer touches, and the
# geometry's derived shapes
add_executable(ik2_qwen4_layer_test tests/ik2_qwen4_layer_test.cpp)
# experts.cuh (que arrastra el test) incluye strata/core/layout.hpp, y geom.cpp los headers de ggml.
target_include_directories(ik2_qwen4_layer_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
target_sources(ik2_qwen4_layer_test PRIVATE src/ik2/ik2_qwen4_geom.cpp)
add_test(NAME ik2_qwen4_layer_test COMMAND ik2_qwen4_layer_test)

# El lector de la tabla n-gram del PLE y la geometria que su hash necesita (los multiplicadores, los
# offsets por cabeza y los tamanos de vocabulario): host-only C++, no CUDA / no GPU.
add_executable(ik2_qwen4_ple_table_test
  tests/ik2_qwen4_ple_table_test.cpp
  src/ik2/ik2_qwen4_ple_table.cpp
  src/ik2/ik2_qwen4_geom.cpp)
target_include_directories(ik2_qwen4_ple_table_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_ple_table_test COMMAND ik2_qwen4_ple_table_test)

add_executable(ik2_qwen4_ple_test
  tests/ik2_qwen4_ple_test.cpp
  src/ik2/ik2_qwen4_ngram.cpp)
target_include_directories(ik2_qwen4_ple_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_ple_test COMMAND ik2_qwen4_ple_test)

# The GPT-2 byte-level BPE over a GGUF's own vocabulary: the golden vectors of tools/qwen4/bpe_golden.py (the
# `regex` module's Unicode properties and the merge loop), and the fixture the test expands into a GGUF.  Host-only.
add_executable(ik2_bpe_test
  tests/ik2_bpe_test.cpp
  src/ik2/ik2_bpe.cpp)
target_include_directories(ik2_bpe_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The golden vectors are committed (tests/data/) and the test runs against them: no model, no `regex` module and
# no network at build time.  To refresh them: tools/qwen4/bpe_golden.py --gguf <shard1> --out ... --fixture ...
set(IK2_BPE_GOLDEN "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ik2_bpe_golden.txt")
add_test(NAME ik2_bpe_test COMMAND ik2_bpe_test
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ik2_bpe_fixture.txt" "${IK2_BPE_GOLDEN}")

add_executable(ik2_qwen4_prefill_test tests/ik2_qwen4_prefill_test.cpp)
target_include_directories(ik2_qwen4_prefill_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_prefill_test COMMAND ik2_qwen4_prefill_test)

# la equivalencia que asume el forward en lote: el recurrence del chunk es el camino de un token repetido
add_executable(ik2_qwen4_chunk_equiv_test tests/ik2_qwen4_chunk_equiv_test.cpp)
target_include_directories(ik2_qwen4_chunk_equiv_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_chunk_equiv_test COMMAND ik2_qwen4_chunk_equiv_test)

# la agrupación de los expertos ruteados del lote: ningún par se pierde, un grupo es un experto
add_executable(ik2_qwen4_moe_group_test tests/ik2_qwen4_moe_group_test.cpp)
target_include_directories(ik2_qwen4_moe_group_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_moe_group_test COMMAND ik2_qwen4_moe_group_test)

# la geometria de la cabeza troceada: la franja (16 MiB) y las dos formas de la cabeza
add_executable(ik2_qwen4_head_test tests/ik2_qwen4_head_test.cpp)
target_include_directories(ik2_qwen4_head_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_head_test COMMAND ik2_qwen4_head_test)

# la semantica del lote del QSA: cada token de un trozo se puntua como lo puntuaria el camino de un token
add_executable(ik2_qwen4_qsa_batch_test tests/ik2_qwen4_qsa_batch_test.cpp)
# qsa_ref.cuh incluye strata/kernels/rope.hpp (el rope de la atencion).
target_include_directories(ik2_qwen4_qsa_batch_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_qsa_batch_test COMMAND ik2_qwen4_qsa_batch_test)

# el pool de los expertos en VRAM: que un acierto no copia, que la eviction funciona y que la clave es
# (capa, experto)
add_executable(ik2_qwen4_expert_pool_test tests/ik2_qwen4_expert_pool_test.cpp)
target_include_directories(ik2_qwen4_expert_pool_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_expert_pool_test COMMAND ik2_qwen4_expert_pool_test)

# el muestreo: la temperatura dentro del exponencial, el top-k, el top-p y que el greedy no dependa del
# azar (la aritmetica vive en el header, asi que se comprueba sin GPU)
add_executable(ik2_qwen4_sample_test tests/ik2_qwen4_sample_test.cpp)
target_include_directories(ik2_qwen4_sample_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_sample_test COMMAND ik2_qwen4_sample_test)

# The FINITENESS guard: the NaN hunt's arithmetic, without a GPU.  That the scan counts the non-finites, that
# the sampler REFUSES a non-finite logit instead of silently returning the token 0 (the symptom that started
# the hunt), that the router survives a non-finite logit (one bad logit used to poison the whole row's
# weights), that the GDN's gates stay finite at the extremes, and - by inspecting the source - that every
# stage of the layer that writes an activation has a probe on it.
add_executable(ik2_qwen4_finite_test tests/ik2_qwen4_finite_test.cpp)
target_include_directories(ik2_qwen4_finite_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_finite_test COMMAND ik2_qwen4_finite_test)
# este test MIRA EL FUENTE del motor (dónde están las sondas): tiene que correr desde la raiz del repo, o
# se salta la comprobacion y CI no la hace
set_tests_properties(ik2_qwen4_finite_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# El BARRIDO DE PESOS: que un peso no-finito en el fichero se encuentre SIN GPU (la otra mitad de la
# pregunta del probe, que dice QUE ETAPA se rompio pero nunca QUE PESO), y que los offsets de las escalas
# sean los del decodificador del motor - el test los mira en su fuente, porque el decodificador es una
# unidad CUDA que aqui no se puede llamar.  Host-only C++, sin CUDA / sin GPU.
add_executable(ik2_qwen4_wscan_test
  tests/ik2_qwen4_wscan_test.cpp
  src/ik2/ik2_qwen4_geom.cpp
  src/ik2/ik2_qwen4_bind.cpp)
target_include_directories(ik2_qwen4_wscan_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_wscan_test COMMAND ik2_qwen4_wscan_test)
# idem: el test lee el fuente del decodificador
set_tests_properties(ik2_qwen4_wscan_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(ik2_qwen4_mtp_test tests/ik2_qwen4_mtp_test.cpp)
target_include_directories(ik2_qwen4_mtp_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_mtp_test COMMAND ik2_qwen4_mtp_test)

add_executable(ik2_qwen4_proj_test tests/ik2_qwen4_proj_test.cpp)
target_include_directories(ik2_qwen4_proj_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_proj_test COMMAND ik2_qwen4_proj_test)

# The qwen4exp GEOMETRY and the layer BINDING: that the model's metadata says the shapes the kernels need, and
# that the file carries a tensor set each layer can be built from (with the right shape AND the right width).
# Host-only C++, no CUDA / no GPU.
add_executable(ik2_qwen4_bind_test
  tests/ik2_qwen4_bind_test.cpp
  src/ik2/ik2_qwen4_geom.cpp
  src/ik2/ik2_qwen4_bind.cpp)
target_include_directories(ik2_qwen4_bind_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_bind_test COMMAND ik2_qwen4_bind_test)

# The architecture GUARD: that the profile is chosen by measuring the file's geometry and not by its name.
# GSQ-RCO ships `general.name` with spaces where the model card hyphenates, and the old substring test
# refused a file this engine serves.  Host-only C++, no CUDA / no GPU.
add_executable(ik2_qwen4_guard_test tests/ik2_qwen4_guard_test.cpp)
target_include_directories(ik2_qwen4_guard_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_guard_test COMMAND ik2_qwen4_guard_test)

# The LOGIT GUARD: the per-token bias, the think block's veto and the streaming detokenizer.  The host
# half of the guard is pure arithmetic, so it is checked here without a GPU; the source inspection pins
# that the bias lands AFTER the head (before it, the head mixes it with everything else).
# The INT8 decode of the IQ experts: the int8 path multiplies over the quantized bytes, so the int8 value
# and its scale have to give EXACTLY the same float as the FP16 path.  Host-only C++, no GPU.
# The INT8 path of the routed experts: the decode is exact (checked by ik2_iq_int8_test), and this pins
# that the path is COMPLETE (it quantizes the activation and multiplies all three matrices) and that it
# stays OFF by default, so the engine's numbers do not change without being asked.
# The batch size of the prefill, chosen by the free VRAM: the scratch grows linearly with the chunk (the
# QSA's gathered cells are one per token), so the chunk is a memory question, not a number.
# The int8 kernel's ALGORITHM, emulated on the host: the same sub-block mapping, the same scales, the same
# dp4a and the same warp reduction.  It cannot run the CUDA, but it can prove that the kernel multiplies the
# right weights by the right activations (and that the error is the activation's quantization, not a bug).
# The SealKV Viterbi encoder: the device kernel emulated on the host, compared bit for bit with the
# host reference (ik2_sealkv.cuh, viterbi_encode) that is itself tested.  The geometry of the trellis and
# the source inspection pin what the emulation cannot see (the shared memory's indexing).
add_executable(ik2_sealkv_viterbi_test tests/ik2_sealkv_viterbi_test.cpp)
target_include_directories(ik2_sealkv_viterbi_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_sealkv_viterbi_test COMMAND ik2_sealkv_viterbi_test
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(ik2_qwen4_int8_ref_test tests/ik2_qwen4_int8_ref_test.cpp)
target_include_directories(ik2_qwen4_int8_ref_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_int8_ref_test COMMAND ik2_qwen4_int8_ref_test)

add_executable(ik2_qwen4_batch_size_test tests/ik2_qwen4_batch_size_test.cpp)
target_include_directories(ik2_qwen4_batch_size_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_batch_size_test COMMAND ik2_qwen4_batch_size_test)

add_executable(ik2_qwen4_int8_experts_test tests/ik2_qwen4_int8_experts_test.cpp)
target_include_directories(ik2_qwen4_int8_experts_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_int8_experts_test COMMAND ik2_qwen4_int8_experts_test
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(ik2_iq_int8_test tests/ik2_iq_int8_test.cpp)
target_include_directories(ik2_iq_int8_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_iq_int8_test COMMAND ik2_iq_int8_test)

add_executable(ik2_qwen4_logit_guard_test tests/ik2_qwen4_logit_guard_test.cpp)
target_include_directories(ik2_qwen4_logit_guard_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_sources(ik2_qwen4_logit_guard_test PRIVATE src/ik2/ik2_qwen4_guard.cpp)
add_test(NAME ik2_qwen4_logit_guard_test COMMAND ik2_qwen4_logit_guard_test
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# The engine's identity line: it must carry the revision and the port version, so a run on a GPU box
# can be tied to a commit.  Host-only C++, no CUDA / no GPU.
add_executable(ik2_version_test tests/ik2_version_test.cpp)
target_include_directories(ik2_version_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_version_test COMMAND ik2_version_test)

# The qwen4exp GDN STATE pool's layout: which layer gets which region, and the arena's size.  Host-only.
add_executable(ik2_qwen4_state_test tests/ik2_qwen4_state_test.cpp)
target_include_directories(ik2_qwen4_state_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_state_test COMMAND ik2_qwen4_state_test)

# The qwen4exp QSA layer's semantics (the RMS norm that divides by the MEAN, the q/gate split, the NEOX
# partial rope, the indexer's pooling and its per-head Relu): host-only, and the ground truth the device half
# (src/ik2/ik2_qwen4_qsa.cu) is checked against.
add_executable(ik2_qwen4_qsa_test tests/ik2_qwen4_qsa_test.cpp)
target_include_directories(ik2_qwen4_qsa_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_qsa_test COMMAND ik2_qwen4_qsa_test)

# The qwen4exp MoE's router (the softmax over ALL the experts, the tie rule, ggml's 2**-14 clamp) and the
# shared expert: host-only.
add_executable(ik2_qwen4_moe_test tests/ik2_qwen4_moe_test.cpp)
target_include_directories(ik2_qwen4_moe_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2" "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_moe_test COMMAND ik2_qwen4_moe_test)

# La hiper-conexion (residual con puerta) `gr_read` / `gr_write`: el unico subsistema qwen4 que no tenia
# referencia de host, y el que corre DOS veces por capa.  Host-only C++, sin CUDA / sin GPU.
add_executable(ik2_qwen4_hc_test tests/ik2_qwen4_hc_test.cpp)
target_include_directories(ik2_qwen4_hc_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_hc_test COMMAND ik2_qwen4_hc_test)

# el tamano del scratch de una capa: la formula del header contra la aritmetica del kernel, region a region
add_executable(ik2_qwen4_scratch_test tests/ik2_qwen4_scratch_test.cpp)
target_include_directories(ik2_qwen4_scratch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/strata")
target_sources(ik2_qwen4_scratch_test PRIVATE src/ik2/ik2_qwen4_geom.cpp)
add_test(NAME ik2_qwen4_scratch_test COMMAND ik2_qwen4_scratch_test)

# The loader copies tensors from the GGUF's mmap (HOST) to the device: every such copy must be
# HostToDevice.  The test reads the loader's source - it cannot run the copy without a device.
add_executable(ik2_qwen4_host_copy_test tests/ik2_qwen4_host_copy_test.cpp)
add_test(NAME ik2_qwen4_host_copy_test COMMAND ik2_qwen4_host_copy_test)
set_tests_properties(ik2_qwen4_host_copy_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(ik2_qwen4_moe_combine_test tests/ik2_qwen4_moe_combine_test.cpp)
target_include_directories(ik2_qwen4_moe_combine_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_moe_combine_test COMMAND ik2_qwen4_moe_combine_test)

# la lectura host de las tres formas planas (F32 / F16 / BF16): F32 no es un tipo de bloque, y un F32 leido por
# la tabla de bloques o revienta o carga ceros (que generan basura sin que nada falle)
add_executable(ik2_qwen4_load_host_test tests/ik2_qwen4_load_host_test.cpp)
target_include_directories(ik2_qwen4_load_host_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2"
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/include/strata")
add_test(NAME ik2_qwen4_load_host_test COMMAND ik2_qwen4_load_host_test)

# El registro de la ultima etapa: un error de CUDA que aflora en un sync puede venir de CUALQUIER
# lanzamiento anterior, y el runtime solo dice que hubo un fallo.  La etapa dice de donde.
add_executable(ik2_qwen4_stage_test tests/ik2_qwen4_stage_test.cpp)
target_include_directories(ik2_qwen4_stage_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_stage_test COMMAND ik2_qwen4_stage_test)

# The QSA's page table has to cover every page the cells can reach, with the INDEXER's page size and not
# the other engine's: with the wrong constant the kernel reads out of the table.
# The single-token QSA scratch has to be carved: without it every one of its pointers is null and the
# first QSA layer of the decode writes into the void.
add_executable(ik2_qwen4_qsa_scratch_test tests/ik2_qwen4_qsa_scratch_test.cpp)
add_test(NAME ik2_qwen4_qsa_scratch_test COMMAND ik2_qwen4_qsa_scratch_test)
set_tests_properties(ik2_qwen4_qsa_scratch_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# Every pointer field of every half of the single-token scratch has to be carved: a forgotten one is a
# null pointer that only the device can show.
add_executable(ik2_qwen4_scratch_alloc_test tests/ik2_qwen4_scratch_alloc_test.cpp)
add_test(NAME ik2_qwen4_scratch_alloc_test COMMAND ik2_qwen4_scratch_alloc_test)
set_tests_properties(ik2_qwen4_scratch_alloc_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# The formula of the single-token QSA scratch, against the reference's sizes.
add_executable(ik2_qwen4_qsa_scratch_bytes_test tests/ik2_qwen4_qsa_scratch_bytes_test.cpp)
target_include_directories(ik2_qwen4_qsa_scratch_bytes_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
                                                        "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_qsa_scratch_bytes_test COMMAND ik2_qwen4_qsa_scratch_bytes_test)

# The single-token routed-expert path reads the router's ids ON THE HOST: they must come from a host
# buffer, never a cudaMalloc'd device field (that was a segfault at the first decoded token).
add_executable(ik2_qwen4_router_ids_host_test tests/ik2_qwen4_router_ids_host_test.cpp)
add_test(NAME ik2_qwen4_router_ids_host_test COMMAND ik2_qwen4_router_ids_host_test)
set_tests_properties(ik2_qwen4_router_ids_host_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# Los tres floats planos (F32, F16, BF16) que `decode_value` enruta a `plain_value`.  La tabla de
# embeddings del paquete GSQ-RCO es F16 y `decode_value` solo tenia la tabla de bloques, asi que el
# embedding se leia TODO CEROS: la carga triunfaba, no habia NaN y salia el token 0 en cada paso.
add_executable(ik2_qwen4_plain_types_test tests/ik2_qwen4_plain_types_test.cpp)
# El camino --serve de la ruta qwen4: el formato de la linea del protocolo y el reparto del prefijo
# entre conversaciones.  Es de host a proposito (el protocolo es texto y la cache son cuentas).
add_executable(ik2_qwen4_serve_test tests/ik2_qwen4_serve_test.cpp)
target_sources(ik2_qwen4_serve_test PRIVATE src/ik2/ik2_qwen4_serve.cpp)
target_include_directories(ik2_qwen4_serve_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_serve_test COMMAND ik2_qwen4_serve_test)
target_include_directories(ik2_qwen4_plain_types_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_plain_types_test COMMAND ik2_qwen4_plain_types_test)
set_tests_properties(ik2_qwen4_plain_types_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(ik2_qwen4_qsa_pages_test tests/ik2_qwen4_qsa_pages_test.cpp)
target_include_directories(ik2_qwen4_qsa_pages_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
                                                        "${CMAKE_CURRENT_SOURCE_DIR}/src/ik2")
add_test(NAME ik2_qwen4_qsa_pages_test COMMAND ik2_qwen4_qsa_pages_test)

# The PLE hash with the GSQ-RCO model's real metadata: the rows it picks have to fall inside the head
# that asked for them, and inside the table.
add_executable(ik2_qwen4_ngram_golden_test tests/ik2_qwen4_ngram_golden_test.cpp)
target_sources(ik2_qwen4_ngram_golden_test PRIVATE src/ik2/ik2_qwen4_ngram.cpp)
target_include_directories(ik2_qwen4_ngram_golden_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_ngram_golden_test COMMAND ik2_qwen4_ngram_golden_test)

# The launch geometry has to match the kernel's indexing: a 1-D launch of a kernel that walks
# blockIdx.y computes only the first row, and says nothing.
add_executable(ik2_qwen4_launch_geom_test tests/ik2_qwen4_launch_geom_test.cpp)
target_include_directories(ik2_qwen4_launch_geom_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
add_test(NAME ik2_qwen4_launch_geom_test COMMAND ik2_qwen4_launch_geom_test)
set_tests_properties(ik2_qwen4_launch_geom_test PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

# Todos los tests de host como UN solo target de compilacion, para que CI (y un
# `cmake --build build --target ik2_host_tests` local) los compile sin construir el motor ni los kernels
# CUDA: los tests son C++ de host, sin GPU, sin modelo y sin red.  `ctest` los ejecuta despues.
add_custom_target(ik2_host_tests DEPENDS
  ik2_tier_test ik2_kv_test ik2_weights_test ik2_edit_test ik2_gpu_test
  ik2_drafter_test ik2_sealkv_test ik2_dflash2_test ik2_qwen4_gdn_test ik2_iq_types_test
  ik2_kq_types_test ik2_qwen4_layer_test ik2_qwen4_ple_table_test ik2_qwen4_ple_test ik2_bpe_test
  ik2_qwen4_prefill_test ik2_qwen4_chunk_equiv_test ik2_qwen4_moe_group_test ik2_qwen4_head_test
  ik2_qwen4_qsa_batch_test ik2_qwen4_expert_pool_test ik2_qwen4_sample_test ik2_qwen4_mtp_test
  ik2_qwen4_proj_test ik2_qwen4_bind_test ik2_qwen4_guard_test ik2_version_test ik2_qwen4_state_test
  ik2_qwen4_qsa_test ik2_qwen4_moe_test ik2_qwen4_hc_test ik2_qwen4_moe_combine_test
  ik2_qwen4_scratch_test ik2_qwen4_load_host_test ik2_qwen4_host_copy_test
  ik2_qwen4_stage_test ik2_qwen4_launch_geom_test ik2_qwen4_ngram_golden_test
  ik2_qwen4_qsa_pages_test ik2_qwen4_router_ids_host_test
  ik2_qwen4_qsa_scratch_test ik2_qwen4_qsa_scratch_bytes_test
  ik2_qwen4_scratch_alloc_test ik2_qwen4_plain_types_test
  ik2_qwen4_logit_guard_test ik2_iq_int8_test ik2_qwen4_int8_experts_test
  ik2_qwen4_batch_size_test ik2_qwen4_int8_ref_test ik2_sealkv_viterbi_test
  ik2_qwen4_serve_test ik2_qwen4_finite_test ik2_qwen4_wscan_test)
