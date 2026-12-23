# cmake/cpu_prefill_libs.cmake - the speculation components, the CPU reference rows of the trellis formats, ggml's extracted parts and the prompt-path GEMM libraries.
# Included from the top-level CMakeLists.txt at its place in the order.

# speculation components that need no GPU.
add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
target_link_libraries(spec PUBLIC platform)
if(BUILD_TESTING)
  add_executable(spec_tests
    tests/spec/spec_suite_main.cpp
    tests/spec/suffix_drafter_test.cpp
    tests/spec/draft_policy_test.cpp)
  target_link_libraries(spec_tests PRIVATE spec)
  basalt_cpu_test(NAME spec_tests COMMAND spec_tests)
endif()
if(BUILD_TESTING)
  # header-only serve/program policy tests (CPU)
  add_executable(program_header_tests
    tests/program/program_header_suite_main.cpp
    tests/program/conv_cache_test.cpp
    tests/program/prefix_anchor_test.cpp
    tests/program/park_mount_test.cpp
    tests/program/prompt_parts_test.cpp
    tests/program/batch_plan_test.cpp
    tests/program/park_route_test.cpp
    tests/program/media_cache_test.cpp)
  target_include_directories(program_header_tests PRIVATE src include)
  target_link_libraries(program_header_tests PRIVATE platform warnings)
  basalt_cpu_test(NAME program_header_tests COMMAND program_header_tests)
  # header-only kernel bit/rule tests (CPU)
  add_executable(kernels_header_tests
    tests/kernels/kernels_header_suite_main.cpp
    tests/kernels/bf16_bits_test.cpp
    tests/kernels/sampler_rows_batchable_test.cpp)
  target_include_directories(kernels_header_tests PRIVATE include)
  basalt_cpu_test(NAME kernels_header_tests COMMAND kernels_header_tests)
endif()

# ---- ggml, extracted ----
#
# The reference quantizers and the format table of ggml (MIT, llama.cpp commit
# 3cf03257f219afbe7334045ff7c6a06ac68c627d), in src/kernels/cpu/ggml.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The reference quantizers round with nearest_int(), a float add of 1.5 * 2^23 to the scaled value. GNU C contracts
# that product and add into one FMA (-ffp-contract=fast) wherever the compile flags carry FMA (-march=native, x86-64-v3),
# and the single rounding gives other ties than the build without it. Keep the rounding of the baseline build.
target_compile_options(ggml_quants PRIVATE $<$<C_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
# ---- kernels_cpu: the EXL3 and STQ-Trellis (PAIR1) rows on the CPU, the reference of the GPU kernels ----
#
# The AVX flags are set on the SOURCE rather than on the target, so that they apply only to the file that needs them: a
# file compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar rows and the run-time probe must not be
# in it.
add_library(kernels_cpu STATIC
             src/kernels/cpu/cpu_probe.cpp src/kernels/cpu/native_expert.cpp
             src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp
             src/kernels/cpu/exl3_avx2_vnni.cpp src/kernels/cpu/exl3_avx512.cpp
             src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp
             src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp)
target_include_directories(kernels_cpu PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)
# the AVX2, AVX-VNNI and no-VBMI AVX-512 rows (called behind cpu_avx2_ok / cpu_avxvnni_ok / cpu_avx512_novbmi_ok)
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_novbmi_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_novbmi_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
if(BASALT_ARM64)
  basalt_arm64_kernels_cpu()   # the NEON kernels in place of the x86 ones (cmake/arm64.cmake)
  # deferred to the end of this file, when every target and test exists: the x86 kernels' own tests are not built
  cmake_language(DEFER CALL basalt_arm64_disable exl3_gpu_parity)
endif()
if(BUILD_TESTING)
  # the prompt chunk's BF16 entry points against the FP32 kernels on the widened values
  add_executable(bf16_chunk_test tests/kernels/bf16_chunk_test.cpp)
  target_link_libraries(bf16_chunk_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME bf16_chunk_test COMMAND bf16_chunk_test)
  set_tests_properties(bf16_chunk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the TMA dense W4A4 product against a double reference, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# a decode window's products against FP8 and NVFP4 matrices (the NVFP4 codes convert with sm_120a instructions)
add_library(window_gemm STATIC src/kernels/cuda/window_gemm.cu src/kernels/cuda/window_gemm_f8.cu
                               src/kernels/cuda/window_gemm_nvfp4.cu)
set_target_properties(window_gemm PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(window_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(window_gemm PUBLIC core ${_gpu_runtime_target})
add_library(prefill_fp4 STATIC src/prefill/fp4_dense.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC core ${_gpu_runtime_target})
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(moe_mxfp8_test tests/kernels/moe_mxfp8_test.cpp)
  target_link_libraries(moe_mxfp8_test PRIVATE prefill_mxfp8 ${_gpu_runtime_target})
  basalt_gpu_test(NAME moe_mxfp8_test COMMAND moe_mxfp8_test)
  set_tests_properties(moe_mxfp8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
