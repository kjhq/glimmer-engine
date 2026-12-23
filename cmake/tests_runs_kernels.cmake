# cmake/tests_runs_kernels.cmake - tests (BUILD_TESTING): real-engine runs on a model pack, and the GPU kernel parity programs.
# Included from the top-level CMakeLists.txt at its place in the order.

find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DBASALT_STDIN_STOP_MODEL=<pack>, with python3)
if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/museglimmer/conv.ids
                          ${BASALT_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# --gpu-plan's memory section reads only a pack's header, metadata and small sections: each pack is copied that far into a
# sparse file and planned under read_guard.c, which ends the process on a read of any other byte (real packs:
# -DBASALT_PLAN_SPARSE_MODELS="<pack>;<pack>", with python3; Linux, where LD_PRELOAD reaches the engine's reads)
if(BASALT_PLAN_SPARSE_MODELS AND Python3_Interpreter_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(read_guard SHARED tests/platform/read_guard.c)
  target_link_libraries(read_guard PRIVATE ${CMAKE_DL_LIBS})
  basalt_gpu_test(NAME gpu_plan_sparse_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gpu_plan_sparse_test.py
                          $<TARGET_FILE:basalt> $<TARGET_FILE:read_guard> ${BASALT_PLAN_SPARSE_MODELS})
  set_tests_properties(gpu_plan_sparse_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# a conversation's next turn after a sleep gives the tokens it gave before it, its state held by the driver's process
# checkpoint meanwhile (runs the real engine on a model pack: -DBASALT_SLEEP_WAKE_MODEL=<pack>, with python3;
# -DBASALT_SLEEP_WAKE_ARGS=<engine args>)
if(BASALT_SLEEP_WAKE_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME sleep_wake_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sleep_wake_test.py
                          $<TARGET_FILE:basalt> ${BASALT_SLEEP_WAKE_MODEL} ${BASALT_SLEEP_WAKE_ARGS})
  set_tests_properties(sleep_wake_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DBASALT_GRAMMAR_MODEL=<pack>, with python3)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DBASALT_GRAMMAR_MODEL, with python3; -DBASALT_GRAMMAR_BATCH_ARGS=<server args>)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DBASALT_BATCH_IDENTITY_MODEL=/path/to/model.basalt and optional -DBASALT_BATCH_IDENTITY_ARGS=...)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# per-slot logit_bias in solo and shared windows (configure with -DBASALT_SLOT_BIAS_MODEL=/path/to/model.basalt
# and optional -DBASALT_SLOT_BIAS_ARGS=...)
if(BASALT_SLOT_BIAS_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME slot_logit_bias_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/slot_logit_bias_test.py
                          $<TARGET_FILE:basalt> ${BASALT_SLOT_BIAS_MODEL} ${BASALT_SLOT_BIAS_ARGS})
  set_tests_properties(slot_logit_bias_test PROPERTIES TIMEOUT 600)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a conversation restored into a slot that served another continues as it did in place (same model variable as above;
# its args may hold a layer split's --gpu and --gpu-mode)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME conversation_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/conversation_restore_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(conversation_restore_test PROPERTIES TIMEOUT 600)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()

add_executable(dense_ops_parity tests/kernels/dense_ops_parity.cpp)
target_link_libraries(dense_ops_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dense_ops_parity COMMAND dense_ops_parity)
set_tests_properties(dense_ops_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(nvfp4_planes_test tests/kernels/nvfp4_planes_test.cpp)
target_link_libraries(nvfp4_planes_test PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME nvfp4_planes_test COMMAND nvfp4_planes_test)
set_tests_properties(nvfp4_planes_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(q8_wide_window_test tests/kernels/q8_wide_window_test.cpp)
target_link_libraries(q8_wide_window_test PRIVATE window_gemm kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME q8_wide_window_test COMMAND q8_wide_window_test)
add_executable(window_gemm_parity tests/kernels/window_gemm_parity.cpp)
target_link_libraries(window_gemm_parity PRIVATE window_gemm kernels core ${_gpu_runtime_target})
basalt_gpu_test(NAME window_gemm_parity COMMAND window_gemm_parity)
set_tests_properties(window_gemm_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# a second card planned as the main card gives its window products bit for bit (two GPUs; skipped without)
add_executable(window_gemm_two_gpu tests/kernels/window_gemm_two_gpu.cpp)
target_link_libraries(window_gemm_two_gpu PRIVATE window_gemm kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME window_gemm_two_gpu COMMAND window_gemm_two_gpu)
set_tests_properties(window_gemm_two_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(gqa_attn_parity
    tests/kernels/gqa_attn_parity.cpp
    tests/kernels/gqa_attn_parity_window.cpp)
target_link_libraries(gqa_attn_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_attn_parity COMMAND gqa_attn_parity)
set_tests_properties(gqa_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a cache split in two places (K/V streaming): every attention kernel and the cache writes bitwise their one-buffer launches
add_executable(gqa_far_parity tests/kernels/gqa_far_parity.cpp)
target_link_libraries(gqa_far_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_far_parity COMMAND gqa_far_parity)
set_tests_properties(gqa_far_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the block drafters' window attention at the DSpark geometry (--bench times the full layer's call at 4K..160K cells)
add_executable(gqa_window_parity tests/kernels/gqa_window_parity.cpp)
target_link_libraries(gqa_window_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gqa_window_parity COMMAND gqa_window_parity)
set_tests_properties(gqa_window_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the dense stack's K8V5 cache: prepare writes, decode/prompt readers and the output un-rotation (GPU, synthetic).
add_executable(dense_kv_k8v5_parity tests/kernels/dense_kv_k8v5_parity.cpp)
target_include_directories(dense_kv_k8v5_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dense_kv_k8v5_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME dense_kv_k8v5_parity COMMAND dense_kv_k8v5_parity)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_embed_manifest(iq_parity)
# the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
# and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
# BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
# explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.

# the model registry: models by shape, quants by tensor format (CPU)
add_executable(model_registry_test tests/program/model_registry_test.cpp)
target_link_libraries(model_registry_test PRIVATE models engine_session platform warnings)
basalt_embed_manifest(model_registry_test)
basalt_cpu_test(NAME model_registry_test COMMAND model_registry_test)
set_tests_properties(model_registry_test PROPERTIES TIMEOUT 60)

# writing a community run file under docs/community/runs: formatting cases, and a byte comparison with
# tools/check_benchmarks.py (python3)
add_executable(community_row_test tests/program/community_row_test.cpp)
target_link_libraries(community_row_test PRIVATE engine_session platform warnings)
target_include_directories(community_row_test PRIVATE ${CMAKE_BINARY_DIR}/generated)
basalt_embed_manifest(community_row_test)
basalt_cpu_test(NAME community_row_test COMMAND community_row_test)
set_tests_properties(community_row_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
  basalt_cpu_test(NAME community_row_fix_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/community_row_fix_test.py
                          $<TARGET_FILE:community_row_test> ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(community_row_fix_test PROPERTIES TIMEOUT 60)
  # a name a program test imports from a sibling module exists: the model-gated tests import only at run time
  basalt_cpu_test(NAME program_import_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/program_import_test.py)
  set_tests_properties(program_import_test PROPERTIES TIMEOUT 60)
  # protocol lines written from several threads each arrive whole on stdout
  add_executable(protocol_test tests/core/protocol_test.cpp)
  target_include_directories(protocol_test PRIVATE include)
  target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
  basalt_embed_manifest(protocol_test)
  basalt_cpu_test(NAME protocol_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                          $<TARGET_FILE:protocol_test>)
  set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
  # the two flag tests start the executable, which cannot start on the hosted Windows runner (no cuBLAS runtime DLL,
  # as for version_flag_test); the Linux run covers the flags for every platform
  if(NOT WIN32)
    # the flags are read through the rows of data/flags.toml: each kind of value, and the models a flag is for
    basalt_cpu_test(NAME flag_table_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/flag_table_test.py
                            $<TARGET_FILE:flag_dump>)
    set_tests_properties(flag_table_test PROPERTIES TIMEOUT 60)
    # --gap-warnings: its value is consumed and checked while parsing, with no model and no GPU
    basalt_cpu_test(NAME gap_warnings_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gap_warnings_flag_test.py
                            $<TARGET_FILE:basalt>)
    set_tests_properties(gap_warnings_flag_test PROPERTIES TIMEOUT 60)
    # --trace-ring: the bare flag means 10 s, a bad value is refused while parsing, with no model and no GPU
    basalt_cpu_test(NAME trace_ring_flag_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/trace_ring_flag_test.py
                            $<TARGET_FILE:basalt>)
    set_tests_properties(trace_ring_flag_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DBASALT_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(BASALT_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
  basalt_cpu_test(NAME tokenizer_parity
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                          $<TARGET_FILE:tokenizer_test> ${BASALT_TOKENIZER_DIR} ${BASALT_TOKENIZER_BIG})
  set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
  list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
  if(Python3_Interpreter_FOUND)
    list(APPEND _iq_candidates ${Python3_EXECUTABLE})
  endif()
  if(WIN32)
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                python)
  else()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                /usr/bin/python3
                                python3)
  endif()
endif()
foreach(_cand IN LISTS _iq_candidates)
  if(_cand STREQUAL "")
    continue()
  endif()
  execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
  if(_iq_probe EQUAL 0)
    set(_iq_python "${_cand}")
    break()
  endif()
endforeach()
if(NOT _iq_python STREQUAL "")
  basalt_cpu_test(NAME iq_parity_fixtures
           COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                   --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  # exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
  set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
  basalt_gpu_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
  set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  # the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
  basalt_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # keep OpenBLAS single-threaded so concurrent CTest jobs do not oversubscribe CPU cores
  set_tests_properties(convert_tests PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1" TIMEOUT 300)
  # the v1 -> v2 file migration on a tiny file
  basalt_cpu_test(NAME migration_tests COMMAND ${_iq_python} -m unittest discover -s tools/migrations -p "test_*.py"
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
else()
  message(STATUS "basalt tests: no python3 with numpy was found (the configured interpreter and .venv "
                 "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
                 "they need python3 with numpy and gguf-py")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
# native_mmvq's MXFP8 and BF16 tensor-core rows against exact host sums, the columns bitwise alone and batched
# (synthetic, GPU, no model; --bench adds decode GB/s)
add_executable(mmvq_mx_parity tests/kernels/mmvq_mx_parity.cu)
target_include_directories(mmvq_mx_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_mx_parity PRIVATE kernels prefill_mxfp8 ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_mx_parity COMMAND mmvq_mx_parity)
set_tests_properties(mmvq_mx_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# native_mmvq wide exact MMA path (ncols > 8) for Q8_0, Q6_K, Q5_K, Q4_K: bitwise vs T single-column calls,
# position/width invariance, CUDA Graph capture, and L2-cold microbench (--bench)
add_executable(mmvq_wide_parity tests/kernels/mmvq_wide_parity.cpp)
target_include_directories(mmvq_wide_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_wide_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_wide_parity COMMAND mmvq_wide_parity)
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)

add_executable(sampler_parity
    tests/kernels/sampler_parity.cpp
    tests/kernels/sampler_parity_ref.cpp
    tests/kernels/sampler_parity_selftest_a.cpp
    tests/kernels/sampler_parity_selftest_b.cpp
    tests/kernels/sampler_parity_split.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
basalt_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
basalt_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# the wide sampler with a seed and draw index of its own for every row against the one-row call of each row, the same
# tokens (GPU, synthetic; --bench times N one-row calls against one batched call)
add_executable(sampler_rows_wide_parity tests/kernels/sampler_rows_wide_parity.cpp)
target_include_directories(sampler_rows_wide_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_rows_wide_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME sampler_rows_wide_parity COMMAND sampler_rows_wide_parity)
set_tests_properties(sampler_rows_wide_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

if(BUILD_TESTING)
  add_executable(doorbell_abort_test tests/kernels/doorbell_abort_test.cu)
  target_link_libraries(doorbell_abort_test PRIVATE kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME doorbell_abort_test COMMAND doorbell_abort_test)
  set_tests_properties(doorbell_abort_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# The red-control of the compute-sanitizer tail check: it plants a one-byte over-read past a 17-byte allocation, so a
# sanitizer run that cannot see the over-read is caught before a green parity run is believed.  The plain run reads
# inside the allocation and must stay clean.  tools/run_sanitizer.sh runs both under `--padding 65536`.
add_executable(red_control tests/kernels/red_control.cu)
target_include_directories(red_control PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels)
# `warnings` carries the project's warning policy, which under -DWERROR=ON turns a CUDA warning into an error.
target_link_libraries(red_control PRIVATE warnings ${_gpu_runtime_target})
basalt_gpu_test(NAME red_control COMMAND red_control)
set_tests_properties(red_control PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
