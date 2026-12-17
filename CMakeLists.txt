cmake_minimum_required(VERSION 3.20)
project(ShinoEngineWorker LANGUAGES C CXX)

set(SHINO_LLAMA_SOURCE "" CACHE PATH "Path to a compatible llama.cpp checkout")
set(SHINO_WORKER_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Directory for the worker executable")
set(SHINO_WORKER_NAME "photon-core" CACHE STRING "Worker executable name")
option(SHINO_NATIVE "Enable native CPU tuning (-march=native)" OFF)
option(SHINO_LTO "Enable interprocedural optimization (LTO) when supported" ON)

if(NOT EXISTS "${SHINO_LLAMA_SOURCE}/include/llama.h")
    message(FATAL_ERROR "Set SHINO_LLAMA_SOURCE to a compatible llama.cpp checkout")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Link the llama.cpp libraries into the worker")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "")
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "")
if(SHINO_NATIVE)
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE OFF CACHE BOOL "")
endif()
set(GGML_OPENMP OFF CACHE BOOL "")

add_subdirectory("${SHINO_LLAMA_SOURCE}" llama EXCLUDE_FROM_ALL)

add_executable(photon-core src/convert_unlock.cpp)
set_target_properties(photon-core PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    OUTPUT_NAME "${SHINO_WORKER_NAME}"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SHINO_WORKER_DIR}>"
)
target_include_directories(photon-core PRIVATE "${SHINO_LLAMA_SOURCE}/vendor")
target_link_libraries(photon-core PRIVATE llama ggml ggml-base)

if(SHINO_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _shino_ipo_supported OUTPUT _shino_ipo_error)
    if(_shino_ipo_supported)
        set_property(TARGET photon-core PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
endif()

if(MSVC)
    target_compile_options(photon-core PRIVATE /utf-8 /bigobj)
elseif(MINGW)
    target_link_options(photon-core PRIVATE -municode)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(photon-core PRIVATE
        $<$<CONFIG:Release>:-ffp-contract=fast>
        $<$<CONFIG:Release>:-fno-math-errno>
        $<$<CONFIG:Release>:-fno-trapping-math>
        $<$<CONFIG:Release>:-fno-signed-zeros>
        $<$<CONFIG:Release>:-fassociative-math>
    )
    if(SHINO_NATIVE)
        target_compile_options(photon-core PRIVATE $<$<CONFIG:Release>:-march=native>)
    endif()
endif()
