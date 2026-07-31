# CMake build for the modular Epstein-zeta CUDA computation.
cmake_minimum_required(VERSION 3.24)

# This project has no vcpkg dependencies.  Disable any user-wide Visual Studio
# vcpkg integration so it does not add unrelated post-build deployment steps.
set(CMAKE_VS_GLOBALS "VcpkgEnabled=false")

project(epstein_cuda_figures VERSION 4.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# CUDA uses its static runtime by default.  Match it with the static MSVC
# runtime to avoid mixing LIBCMT with the DLL runtime at link time.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# A conservative default.  Override for your GPU, for example:
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures" FORCE)
endif()

add_executable(epstein_figures
    src/main.cu
    src/options.cpp
    src/zero_io.cpp
    src/zero_side.cu
    src/arithmetic_engine.cu
    src/validation.cpp
    src/output.cpp
)

target_include_directories(epstein_figures PRIVATE include)

target_compile_definitions(epstein_figures PRIVATE
    EPSTEIN_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_compile_options(epstein_figures PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

if(MSVC)
    target_compile_options(epstein_figures PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
    )
else()
    target_compile_options(epstein_figures PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wpedantic>
    )
endif()

# All device helper functions are inline in .cuh headers, and kernels are
# launched from the translation unit in which they are defined.
set_target_properties(epstein_figures PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

install(TARGETS epstein_figures RUNTIME DESTINATION bin)
install(PROGRAMS scripts/plot_figures.py DESTINATION share/epstein_cuda_figures)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_coefficients tests/test_coefficients.cpp)
    target_include_directories(test_coefficients PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME coefficient_formulas COMMAND test_coefficients)

    add_executable(test_sampling tests/test_sampling.cpp src/zero_io.cpp)
    target_include_directories(test_sampling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME midpoint_sampling COMMAND test_sampling)
endif()
