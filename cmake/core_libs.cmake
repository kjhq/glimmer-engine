# cmake/core_libs.cmake - the GPU runtime (core), the shared kernels, the conversation store and the engine tests beside them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- platform (host OS boundary) ------------------------------------
# Defined in cmake/platform.cmake, included above with `warnings`.

# ---- core (GPU runtime) ---------------------------------------------
add_library(core STATIC src/core/device.cu src/core/region_copy.cu src/core/card_link_probe.cu src/core/ram_load.cpp src/core/vmm.cpp src/core/kv_reservoir.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/graph.cpp src/core/loader.cpp
                              src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

add_executable(basalt-device src/program/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)
basalt_ship_to_bin(basalt-device)   # basalt-bench measures host-to-device speed through it; an unpacked release needs it beside the bench

# Peer compilation: the small utility kernels that run on a second card additionally compile for sm_89 (Ada) or
# sm_86/sm_80 (Ampere). Both options may be on at once. Must be set BEFORE the targets that compile these files are
# defined.
set(BASALT_PEER_ARCH_FLAGS "")
if(PEER_ADA)
  add_compile_definitions(BASALT_PEER_ADA=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_89,code=sm_89")
endif()
if(PEER_AMPERE)
  add_compile_definitions(BASALT_PEER_AMPERE=1)
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")
  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")
endif()
if(BASALT_PEER_ARCH_FLAGS)
  set_source_files_properties(
    src/core/device.cu
    src/core/region_copy.cu
    src/core/card_link_probe.cu
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/exl3_kernels.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    PROPERTIES COMPILE_OPTIONS "${BASALT_PEER_ARCH_FLAGS}")
endif()

# ---- kernels ----
# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_mmvq_mx.cu
                        src/kernels/cuda/native_mmvq_wide_q80.cu
                        src/kernels/cuda/native_mmvq_wide_kquant.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/dense_ops.cu
                        src/kernels/cuda/nvfp4_planes.cu
                        src/kernels/cuda/exl3_kernels.cu)
# Tensor-core tiles and GQA's packed E2M1 KV conversion require architecture-specific instructions.
add_library(kernels_tile STATIC
  src/kernels/cuda/gqa_attn.cu)
set_target_properties(kernels_tile PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(kernels_tile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(kernels_tile PUBLIC core ${_gpu_runtime_target})
target_link_libraries(kernels PUBLIC core artifact kernels_tile)
# the session core: what every model's session answers the same way (a head row's requests)
add_library(session_core STATIC src/core/head_draws.cpp)
target_include_directories(session_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(session_core PUBLIC kernels core warnings ${_gpu_runtime_target})
# Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/native_mmvq_wide_q80.cu
    src/kernels/cuda/native_mmvq_wide_kquant.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The same for the matrix kernels.  APPEND, and after the block above: COMPILE_OPTIONS is a single property, and a second
# set_source_files_properties on the same source replaces whatever the first one set.
if(BASALT_PEER_ARCH_FLAGS)
  set_property(SOURCE
      src/kernels/cuda/native_mmvq.cu
      src/kernels/cuda/native_mmvq_mx.cu
      src/kernels/cuda/native_mmvq_wide_q80.cu   # wide (ncols > 8) MMVQ windows
      src/kernels/cuda/native_mmvq_wide_kquant.cu
      APPEND PROPERTY COMPILE_OPTIONS ${BASALT_PEER_ARCH_FLAGS})
endif()

# ---- tiers: the conversation store (RAM and disk) the sessions park their state in ----
add_library(tiers STATIC src/core/conversation_store.cpp src/core/conversation_store_format.cpp src/core/conversation_store_load.cpp src/core/conversation_store_write.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
if(BUILD_TESTING)
  add_executable(host_registration_test tests/core/host_registration_test.cpp)
  target_link_libraries(host_registration_test PRIVATE tiers)
  basalt_embed_manifest(host_registration_test)
  basalt_gpu_test(NAME host_registration_test COMMAND host_registration_test)
  set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
if(BUILD_TESTING)
  # core sizing/retention tests (CPU, no GPU, no file)
  add_executable(core_header_tests
    tests/core/core_header_suite_main.cpp
    tests/core/conversation_cache_test.cpp
    tests/core/conversation_cache_slots_test.cpp
    tests/core/resident_pack_room_test.cpp)
  target_link_libraries(core_header_tests PRIVATE platform)
  basalt_cpu_test(NAME core_header_tests COMMAND core_header_tests)
  # conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
  # allocator and the OS memory query, and nothing from the GPU runtime.
  add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  target_link_libraries(conversation_memory_test PRIVATE platform)
  basalt_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
  target_link_libraries(checkpoint_transfer_test PRIVATE core)
  basalt_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
  set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
  add_executable(conversation_store_test
    tests/core/conversation_store_test.cpp
    tests/core/conversation_store_write_cases.cpp
    tests/core/conversation_store_tier_cases.cpp)
  target_link_libraries(conversation_store_test PRIVATE tiers)
  basalt_cpu_test(NAME conversation_store_test COMMAND conversation_store_test)
  # The tier and write cases do real file I/O. CI: 23 s on ubuntu-24.04, 27 s on windows-11-arm, and over the
  # two minutes this used to allow on the windows-2022 runner, which is the slowest of the three at new small files.
  set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 600)
  # the .basalt reader: table, meta JSON, the GGUF view of the source tensors
  add_executable(model_file_test tests/core/model_file_test.cpp)
  target_link_libraries(model_file_test PRIVATE core)
  basalt_embed_manifest(model_file_test)
  basalt_cpu_test(NAME model_file_test COMMAND model_file_test)
  set_tests_properties(model_file_test PROPERTIES TIMEOUT 60)
  add_executable(region_copy_test tests/core/region_copy_test.cpp)
  target_link_libraries(region_copy_test PRIVATE core)
  basalt_gpu_test(NAME region_copy_test COMMAND region_copy_test)
  set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
