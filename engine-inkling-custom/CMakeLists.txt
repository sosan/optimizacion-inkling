cmake_minimum_required(VERSION 3.24)

project(inkling_custom_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(INKLING_CUSTOM_ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

# The revision the binary was built from, so a run on a GPU box can be tied to a commit.
set(IK2_REVISION "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
                  WORKING_DIRECTORY ${INKLING_CUSTOM_ENGINE_ROOT}
                  OUTPUT_VARIABLE IK2_GIT_REV
                  ERROR_QUIET
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(IK2_GIT_REV)
    set(IK2_REVISION "${IK2_GIT_REV}")
  endif()
endif()
message(STATUS "inkling-custom-engine revision: ${IK2_REVISION}")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(inkling_custom_kernels STATIC
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_kernels.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/iq_kernels.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/native_mmvq.cu"
  # Strata kernel set the qwen4 path calls (same list as root CMakeLists STRATA_KERNEL_SOURCES):
  # gdn recurrence/conv/norms, qsa cache+selection, elementwise, bf16 gemv, rope, router top-k.
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/gdn.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/qsa.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/elementwise.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/bf16_gemv.cu"
  # fp32-activation bf16-weight GEMV used by the qwen4 router/MTP/PLE paths (naive impl;
  # the optimized one lives in engine/src/kernels/cuda/native_bf16.cu with engine-only deps).
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/bf16_gemv_fp32.cu"
  # la residual conectora (hyper-connections): gr_read/gr_write + su norma ponderada y sus post-ops.
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/gr.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/native_gr_norm.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/native_gr_postops.cu"
  # el vector de control sobre la pila residual (seam 5.6): la proyeccion o la adicion.
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/cvec.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/rope.cu"
  # el drafter DFlash2 (la conv agrupada dinamica, la atencion de ventana, los cuantizadores y el selector).
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_df2_kernels.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_df2_pdl.cu"
  # mrope_table()/mrope_table_set() host storage used by rope.cu and qsa.cu kernels.
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/mrope_table.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/router_top10.cu"
  # qwen4-35b-a3b compute path (Etapa 1 GDN + Etapa 2 proj/binding/state/QSA/MoE + layer/model + MTP + PLE + prefill)
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_gdn.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_proj.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_qsa.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_moe.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_experts.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_state.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_layer.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_batch.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_model.cu"
  # El camino --serve de la ruta qwen4: el protocolo y la cache de conversaciones (de host) y el bucle.
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_serve.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_serve.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_mtp.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda/ple.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_prefill.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_sample.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_guard.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_int8.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_sealkv_dev.cu"
  # el drafter DFlash2: el lector del pack DF2P y el core (la ronda que propone).
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_df2_pack.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_bpe.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_df2.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_head_proj.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_cvec.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_geom.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_bind.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_ple_table.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_ngram.cpp"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4_guard.cpp"
)

target_include_directories(inkling_custom_kernels PUBLIC
  "${INKLING_CUSTOM_ENGINE_ROOT}/include"
  "${INKLING_CUSTOM_ENGINE_ROOT}/include/strata"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/kernels/cuda"
  "${INKLING_CUSTOM_ENGINE_ROOT}/third_party/ggml"
)
target_link_libraries(inkling_custom_kernels PUBLIC CUDA::cudart)

add_executable(inkling-custom-engine
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_main.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_draft.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_qwen4.cu"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_cpu.cpp"
)

set_target_properties(inkling-custom-engine PROPERTIES
  OUTPUT_NAME "inkling-custom-engine"
)
target_compile_definitions(inkling-custom-engine PRIVATE IK2_BUILD_REVISION="${IK2_REVISION}")

target_include_directories(inkling-custom-engine PRIVATE
  "${INKLING_CUSTOM_ENGINE_ROOT}/include"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2"
)

target_link_libraries(inkling-custom-engine PRIVATE
  inkling_custom_kernels
  CUDA::cublas
  CUDA::cudart
  Threads::Threads
)

# Expert-kernel A/B benchmark (issue #19: scalar IQ decoders vs NVFP4). Built by CI so the
# binary can be downloaded and run on a GPU machine; the engine itself does not depend on it.
add_executable(ik2_expert_bench
  "${INKLING_CUSTOM_ENGINE_ROOT}/tests/ik2_expert_bench.cu"
)
target_include_directories(ik2_expert_bench PRIVATE
  "${INKLING_CUSTOM_ENGINE_ROOT}/include"
  "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2"
)
target_link_libraries(ik2_expert_bench PRIVATE
  inkling_custom_kernels
  CUDA::cublas
  CUDA::cudart
  Threads::Threads
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND
   CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  find_package(OpenMP QUIET COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_sources(inkling-custom-engine PRIVATE
      "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_cpu_deep.cpp"
    )
    set_source_files_properties(
      "${INKLING_CUSTOM_ENGINE_ROOT}/src/ik2/ik2_cpu_deep.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off"
    )
    target_compile_definitions(inkling-custom-engine PRIVATE IK2_HOST_AVX2=1)
    target_link_libraries(inkling-custom-engine PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
