cmake_minimum_required(VERSION 3.18)
project(bgbot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BGBOT_BUILD_PYTHON "Build the pybind11 Python extension" ON)
option(BGBOT_BUILD_TESTS "Build standalone C++ unit tests" OFF)
option(BGBOT_ENABLE_SANITIZERS "Enable ASan and UBSan on C++ targets" OFF)
option(BGBOT_BUILD_EXPERIMENTS "Build experimental benchmark and profiler programs" OFF)

# Paths are written relative to this listfile's directory so the file can be
# either used as the top-level CMakeLists (cmake -S cpp) or include()'d from
# the pip build's root CMakeLists.txt.
set(BGBOT_CPU_ROOT "${CMAKE_CURRENT_LIST_DIR}")

# Optimization flags. Apple Silicon (arm64) is the supported target; the
# x86-64 branch exists only for the Modal rollout image
# (scripts/modal_rollout.py), which builds this engine on Linux x86-64
# containers and uses the AVX2 kernels in neural_net_kernels.cpp.
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(BGBOT_TARGET_ARCH "${CMAKE_OSX_ARCHITECTURES}")
else()
    set(BGBOT_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
endif()

if(BGBOT_TARGET_ARCH MATCHES "^(arm64|aarch64)$")
    # Apple Silicon M2+ (ARMv8.6-A): fp16 vector arithmetic, dotprod, and i8mm
    # (vusdotq_s32 / vusmmlaq_s32) for Stage 13 DCFN v6.3 INT8+FP16 kernels.
    set(BGBOT_OPT_FLAGS -O3 -funsafe-math-optimizations -fno-math-errno -funroll-loops -march=armv8.6-a+fp16+dotprod+i8mm)
else()
    # Modal only (Linux x86-64). Match arm64 by avoiding -ffast-math /
    # -ffinite-math-only so NaN guards in neural_net_kernels.cpp stay intact.
    set(BGBOT_OPT_FLAGS -O3 -funsafe-math-optimizations -fno-math-errno -funroll-loops -mavx2 -mfma -mf16c)
endif()

# Core library (CPU only)
add_library(bgbot_lib STATIC
    ${BGBOT_CPU_ROOT}/src/analyzer_session.cpp
    ${BGBOT_CPU_ROOT}/src/board.cpp
    ${BGBOT_CPU_ROOT}/src/moves.cpp
    ${BGBOT_CPU_ROOT}/src/strategy.cpp
    ${BGBOT_CPU_ROOT}/src/pubeval.cpp
    ${BGBOT_CPU_ROOT}/src/game.cpp
    ${BGBOT_CPU_ROOT}/src/benchmark.cpp
    ${BGBOT_CPU_ROOT}/src/encoding.cpp
    ${BGBOT_CPU_ROOT}/src/game_plan.cpp
    ${BGBOT_CPU_ROOT}/src/neural_net_kernels.cpp
    ${BGBOT_CPU_ROOT}/src/neural_net_io.cpp
    ${BGBOT_CPU_ROOT}/src/neural_net_routing.cpp
    ${BGBOT_CPU_ROOT}/src/training.cpp
    ${BGBOT_CPU_ROOT}/src/multipy.cpp
    ${BGBOT_CPU_ROOT}/src/rollout_dice.cpp
    ${BGBOT_CPU_ROOT}/src/rollout_cache.cpp
    ${BGBOT_CPU_ROOT}/src/rollout_trial.cpp
    ${BGBOT_CPU_ROOT}/src/rollout_runner.cpp
    ${BGBOT_CPU_ROOT}/src/cube.cpp
    ${BGBOT_CPU_ROOT}/src/cube_eval.cpp
    ${BGBOT_CPU_ROOT}/src/match_equity.cpp
    ${BGBOT_CPU_ROOT}/src/bearoff_db.cpp
    ${BGBOT_CPU_ROOT}/src/bearoff_strategy.cpp
    ${BGBOT_CPU_ROOT}/src/dcfn_v6_load.cpp
    ${BGBOT_CPU_ROOT}/src/dcfn_v6_routing.cpp
    ${BGBOT_CPU_ROOT}/src/dcfn_v6_stem.cpp
    ${BGBOT_CPU_ROOT}/src/dcfn_v6_forward.cpp
    ${BGBOT_CPU_ROOT}/src/dcfn_v6_readout.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_rules.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_1ply.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_2ply.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_nply.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_rolls.cpp
    ${BGBOT_CPU_ROOT}/src/direct_cubeful_rollout.cpp
)
target_include_directories(bgbot_lib PUBLIC ${BGBOT_CPU_ROOT}/include)
target_compile_options(bgbot_lib PRIVATE ${BGBOT_OPT_FLAGS})
# Ignoring a [[nodiscard]] function (unused-result) or type (unused-value) is an error.
# GCC (Modal) only warns: its unused-result also covers C library calls.
target_compile_options(bgbot_lib PUBLIC
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-Werror=unused-result$<SEMICOLON>-Werror=unused-value>)
if(NOT BGBOT_BUILD_PYTHON)
    # Standalone C++ builds disable RTTI across bgbot_lib and its C++ consumers.
    target_compile_options(bgbot_lib PUBLIC -fno-rtti)
else()
    # pybind11 requires RTTI typeinfo for the 6 TUs that own key virtual functions
    # of bound Strategy subclasses; disable RTTI on all remaining core TUs.
    set_source_files_properties(
        ${BGBOT_CPU_ROOT}/src/analyzer_session.cpp
        ${BGBOT_CPU_ROOT}/src/board.cpp
        ${BGBOT_CPU_ROOT}/src/moves.cpp
        ${BGBOT_CPU_ROOT}/src/game.cpp
        ${BGBOT_CPU_ROOT}/src/benchmark.cpp
        ${BGBOT_CPU_ROOT}/src/encoding.cpp
        ${BGBOT_CPU_ROOT}/src/game_plan.cpp
        ${BGBOT_CPU_ROOT}/src/neural_net_kernels.cpp
        ${BGBOT_CPU_ROOT}/src/neural_net_io.cpp
        ${BGBOT_CPU_ROOT}/src/training.cpp
        ${BGBOT_CPU_ROOT}/src/rollout_dice.cpp
        ${BGBOT_CPU_ROOT}/src/rollout_cache.cpp
        ${BGBOT_CPU_ROOT}/src/rollout_trial.cpp
        ${BGBOT_CPU_ROOT}/src/cube.cpp
        ${BGBOT_CPU_ROOT}/src/cube_eval.cpp
        ${BGBOT_CPU_ROOT}/src/match_equity.cpp
        ${BGBOT_CPU_ROOT}/src/bearoff_db.cpp
        ${BGBOT_CPU_ROOT}/src/dcfn_v6_load.cpp
        ${BGBOT_CPU_ROOT}/src/dcfn_v6_routing.cpp
        ${BGBOT_CPU_ROOT}/src/dcfn_v6_stem.cpp
        ${BGBOT_CPU_ROOT}/src/dcfn_v6_forward.cpp
        ${BGBOT_CPU_ROOT}/src/dcfn_v6_readout.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_rules.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_1ply.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_2ply.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_nply.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_rolls.cpp
        ${BGBOT_CPU_ROOT}/src/direct_cubeful_rollout.cpp
        PROPERTIES COMPILE_OPTIONS "-fno-rtti"
    )
endif()
if(BGBOT_ENABLE_SANITIZERS)
    target_compile_options(bgbot_lib PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(bgbot_lib PUBLIC -fsanitize=address,undefined)
endif()

# Threading support
find_package(Threads REQUIRED)
target_link_libraries(bgbot_lib PUBLIC Threads::Threads)

# Apple Silicon: batched NN evaluation through Accelerate's BLAS, which runs on
# the CPU's matrix unit (SME on M4, AMX on M1-M3) — see
# NeuralNetwork::forward_group. -DBGBOT_USE_ACCELERATE=OFF restores the
# NEON delta kernels.
if(APPLE AND BGBOT_TARGET_ARCH MATCHES "^(arm64|aarch64)$")
    option(BGBOT_USE_ACCELERATE "Batched NN evaluation via Apple Accelerate" ON)
    if(BGBOT_USE_ACCELERATE)
        find_library(BGBOT_ACCELERATE_FRAMEWORK Accelerate REQUIRED)
        target_link_libraries(bgbot_lib PUBLIC ${BGBOT_ACCELERATE_FRAMEWORK})
        target_compile_definitions(bgbot_lib PRIVATE BGBOT_USE_ACCELERATE=1 ACCELERATE_NEW_LAPACK)
        message(STATUS "bgbot: Accelerate batched NN evaluation ON")
    endif()
endif()

if(BGBOT_BUILD_EXPERIMENTS)
    foreach(app IN ITEMS
            profile_0ply profile_training test_benchmark_crash)
        add_executable(${app} ${BGBOT_CPU_ROOT}/apps/${app}.cpp)
        target_link_libraries(${app} PRIVATE bgbot_lib)
    endforeach()
    add_executable(bgbot_pubeval_demo ${BGBOT_CPU_ROOT}/apps/main.cpp)
    target_link_libraries(bgbot_pubeval_demo PRIVATE bgbot_lib)
endif()

if(BGBOT_BUILD_TESTS)
    add_executable(test_native_core ${BGBOT_CPU_ROOT}/tests/test_native_core.cpp)
    target_compile_options(test_native_core PRIVATE ${BGBOT_OPT_FLAGS})
    target_link_libraries(test_native_core PRIVATE bgbot_lib)
endif()

if(BGBOT_BUILD_PYTHON)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(bgbot_cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings.cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings_core.cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings_eval.cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings_rollout.cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings_training.cpp
        ${BGBOT_CPU_ROOT}/pybind/bindings_direct_cubeful.cpp
    )
    target_compile_options(bgbot_cpp PRIVATE ${BGBOT_OPT_FLAGS})
    target_link_libraries(bgbot_cpp PRIVATE bgbot_lib)
endif()
