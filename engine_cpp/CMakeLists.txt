cmake_minimum_required(VERSION 3.20)
project(ortrace_engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

# Fetch nlohmann/json (header-only) via release archive so git is not required.
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
set(JSON_BuildTests OFF CACHE INTERNAL "")

# Fetch GoogleTest via release archive.
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(nlohmann_json googletest)

# Locate ONNX Runtime C/C++ SDK.
set(ORT_ROOT "" CACHE PATH "Path to extracted ONNX Runtime SDK root (containing include/ and lib/)")
if(NOT ORT_ROOT)
    file(GLOB _ort_candidates "${CMAKE_CURRENT_SOURCE_DIR}/../deps/onnxruntime-*")
    foreach(_cand ${_ort_candidates})
        if(IS_DIRECTORY "${_cand}" AND EXISTS "${_cand}/include/onnxruntime_cxx_api.h")
            set(ORT_ROOT "${_cand}")
            break()
        endif()
    endforeach()
endif()

if(NOT ORT_ROOT OR NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime SDK not found. Pass -DORT_ROOT=<path/to/onnxruntime> "
        "or extract it under ../deps/onnxruntime-*")
endif()
message(STATUS "Using ONNX Runtime from: ${ORT_ROOT}")

if(WIN32)
    if(MINGW)
        set(ORT_LINK_TARGET "${ORT_ROOT}/lib/onnxruntime.dll")
    else()
        set(ORT_LINK_TARGET "${ORT_ROOT}/lib/onnxruntime.lib")
    endif()
    set(ORT_RUNTIME_DLL "${ORT_ROOT}/lib/onnxruntime.dll")
else()
    find_library(ORT_LINK_TARGET NAMES onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
endif()

# Core library (independent of ONNX Runtime for clean, fast unit testing).
add_library(ortrace_core STATIC
    src/stats.cpp
    src/report.cpp
    src/cli.cpp
)
target_include_directories(ortrace_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ortrace_core PUBLIC nlohmann_json::nlohmann_json)

if(MSVC)
    target_compile_options(ortrace_core PRIVATE /W4)
else()
    target_compile_options(ortrace_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Benchmark CLI executable linked against ONNX Runtime C++ API.
add_executable(ortrace_bench
    src/input_gen.cpp
    src/bench_runner.cpp
    src/trace_parser.cpp
    src/main.cpp
)
target_include_directories(ortrace_bench PRIVATE "${ORT_ROOT}/include")
target_link_libraries(ortrace_bench PRIVATE ortrace_core "${ORT_LINK_TARGET}")
if(MSVC)
    target_compile_options(ortrace_bench PRIVATE /W4)
else()
    target_compile_options(ortrace_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(MINGW)
    target_link_options(ortrace_bench PRIVATE -static-libgcc -static-libstdc++)
    get_filename_component(_mingw_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    if(EXISTS "${_mingw_bin_dir}/libwinpthread-1.dll")
        add_custom_command(TARGET ortrace_bench POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_mingw_bin_dir}/libwinpthread-1.dll"
                "$<TARGET_FILE_DIR:ortrace_bench>"
        )
    endif()
endif()

if(WIN32 AND EXISTS "${ORT_RUNTIME_DLL}")
    add_custom_command(TARGET ortrace_bench POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_RUNTIME_DLL}"
            "$<TARGET_FILE_DIR:ortrace_bench>"
        COMMENT "Copying onnxruntime.dll next to ortrace_bench"
    )
    file(GLOB _ort_extra_dlls "${ORT_ROOT}/lib/onnxruntime_providers_*.dll")
    foreach(_dll ${_ort_extra_dlls})
        add_custom_command(TARGET ortrace_bench POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_dll}"
                "$<TARGET_FILE_DIR:ortrace_bench>"
        )
    endforeach()
endif()

# Report diff CLI (independent of ONNX Runtime for clean unit testing).
add_executable(ortrace_diff
    src/diff.cpp
)
target_include_directories(ortrace_diff PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ortrace_diff PRIVATE ortrace_core nlohmann_json::nlohmann_json)
if(MSVC)
    target_compile_options(ortrace_diff PRIVATE /W4)
else()
    target_compile_options(ortrace_diff PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(MINGW)
    target_link_options(ortrace_diff PRIVATE -static-libgcc -static-libstdc++)
endif()

# Unit tests.
enable_testing()
add_executable(ortrace_tests
    tests/test_stats.cpp
    tests/test_report.cpp
    tests/test_schema.cpp
    tests/test_trace_parser.cpp
    src/trace_parser.cpp
)
target_compile_definitions(ortrace_tests PRIVATE
    ORTRACE_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    ORTRACE_SCHEMA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../schema/report.schema.json"
    ORTRACE_SAMPLE_REPORT_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../docs/results/mobilenetv2_cpu_run1.json"
)
target_link_libraries(ortrace_tests PRIVATE ortrace_core GTest::gtest_main)

if(MSVC)
    target_compile_options(ortrace_tests PRIVATE /W4)
else()
    target_compile_options(ortrace_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(MINGW)
    target_link_options(ortrace_tests PRIVATE -static-libgcc -static-libstdc++)
endif()

include(GoogleTest)
gtest_discover_tests(ortrace_tests DISCOVERY_MODE PRE_TEST)

# Integration tests: exercise the benchmark runner against small checked-in models.
add_executable(ortrace_integration_tests
    tests/test_integration.cpp
    src/bench_runner.cpp
    src/input_gen.cpp
    src/trace_parser.cpp
)
target_include_directories(ortrace_integration_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ORT_ROOT}/include"
)
target_compile_definitions(ortrace_integration_tests PRIVATE
    ORTRACE_TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
)
target_link_libraries(ortrace_integration_tests PRIVATE
    ortrace_core "${ORT_LINK_TARGET}" GTest::gtest_main
)
if(MSVC)
    target_compile_options(ortrace_integration_tests PRIVATE /W4)
else()
    target_compile_options(ortrace_integration_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()
gtest_discover_tests(ortrace_integration_tests DISCOVERY_MODE PRE_TEST)

# Validate a generated report against schema/report.schema.json (Python + jsonschema).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ReportSchemaValidation
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/python/test_report_schema.py"
            --bench "$<TARGET_FILE:ortrace_bench>"
            --schema "${CMAKE_CURRENT_SOURCE_DIR}/../schema/report.schema.json"
            --model "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny_static.onnx"
    )
    add_test(NAME DiffCvWarning
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/python/test_diff_warning.py"
            --diff "$<TARGET_FILE:ortrace_diff>"
            --before "${CMAKE_CURRENT_SOURCE_DIR}/../docs/results/mobilenetv2_cpu_run1.json"
            --after "${CMAKE_CURRENT_SOURCE_DIR}/../docs/results/mobilenetv2_cpu_run2.json"
    )
endif()
