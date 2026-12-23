# cmake/tests_prefill_cpu.cmake - tests: the trellis formats' parity programs, the NVFP4 format and the platform layer.
# Included from the top-level CMakeLists.txt at its place in the order.

if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  basalt_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(BUILD_TESTING)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the STQ-Trellis (PAIR1) codec and experts: the shipped fixture tiles, every ISA bit for bit, a double reference
  add_executable(stq_pair1_parity tests/kernels/stq_pair1_parity.cpp)
  target_link_libraries(stq_pair1_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME stq_pair1_parity COMMAND stq_pair1_parity)
  set_tests_properties(stq_pair1_parity PROPERTIES TIMEOUT 300)
  # the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
  add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp)
  target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
  set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
  # multi-rate PAIR1 band-pair kernels (LOW_RATE / FULL, NWARP=4/5/6/8, NARROW/WIDE/multi-chunk, extreme scales)
  add_executable(exl3_band_pair_parity tests/kernels/exl3_band_pair_parity.cpp)
  target_include_directories(exl3_band_pair_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_band_pair_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_band_pair_parity COMMAND exl3_band_pair_parity)
  set_tests_properties(exl3_band_pair_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(exl3_rows_parity tests/kernels/exl3_rows_parity.cpp)
  target_include_directories(exl3_rows_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_rows_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_rows_parity COMMAND exl3_rows_parity)
  set_tests_properties(exl3_rows_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

if(BUILD_TESTING)
  # tests a Linux-only surface: the Linux affinity backend's headers
  if(NOT WIN32)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE platform Threads::Threads)
    basalt_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()

  # DirectFile has a Linux backend and a Windows backend, and this test covers those two; macOS is not a platform
  # the engine builds for.
  if((UNIX AND NOT APPLE) OR WIN32)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    basalt_embed_manifest(direct_file_async_test)
    basalt_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()
