cmake_minimum_required(VERSION 3.16)
project(AlchemistRaytracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

set(RELEASE_OPT_FLAGS "-O3" "-DNDEBUG")
set(RELEASE_LINK_FLAGS "")

check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
if(HAS_MCPU_NATIVE)
    list(APPEND RELEASE_OPT_FLAGS "-mcpu=native")
else()
    check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
    if(HAS_MARCH_NATIVE)
        list(APPEND RELEASE_OPT_FLAGS "-march=native")
    endif()
endif()

check_cxx_compiler_flag("-fno-math-errno" HAS_NO_MATH_ERRNO)
if(HAS_NO_MATH_ERRNO)
    list(APPEND RELEASE_OPT_FLAGS "-fno-math-errno")
endif()

check_cxx_compiler_flag("-ffp-contract=fast" HAS_FP_CONTRACT_FAST)
if(HAS_FP_CONTRACT_FAST)
    list(APPEND RELEASE_OPT_FLAGS "-ffp-contract=fast")
endif()

check_cxx_compiler_flag("-flto" HAS_FLTO)
if(HAS_FLTO)
    list(APPEND RELEASE_OPT_FLAGS "-flto")
    list(APPEND RELEASE_LINK_FLAGS "-flto")
endif()

add_executable(raytracer
    code/main.cpp
    code/third_party/stb_impl.cpp
)
target_include_directories(raytracer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/code)
target_link_libraries(raytracer PRIVATE Threads::Threads)
target_compile_options(raytracer PRIVATE
    $<$<CONFIG:Release>:${RELEASE_OPT_FLAGS}>
    -Wall -Wextra -Wno-unused-parameter
)
target_link_options(raytracer PRIVATE
    $<$<CONFIG:Release>:${RELEASE_LINK_FLAGS}>
)

add_executable(verify_tests
    code/verify_tests.cpp
    code/third_party/stb_impl.cpp
)
target_include_directories(verify_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/code)
target_link_libraries(verify_tests PRIVATE Threads::Threads)
target_compile_options(verify_tests PRIVATE
    $<$<CONFIG:Release>:${RELEASE_OPT_FLAGS}>
    -Wall -Wextra -Wno-unused-parameter
)
target_link_options(verify_tests PRIVATE
    $<$<CONFIG:Release>:${RELEASE_LINK_FLAGS}>
)

if(APPLE)
    add_executable(raytracer_gpu
        code/gpu/InteractiveApp.mm
        code/gpu/MetalRenderer.mm
        code/third_party/stb_impl.cpp
    )
    target_include_directories(raytracer_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/code)
    set_source_files_properties(
        code/gpu/InteractiveApp.mm
        code/gpu/MetalRenderer.mm
        PROPERTIES COMPILE_OPTIONS "-fobjc-arc"
    )
    target_compile_options(raytracer_gpu PRIVATE
        $<$<CONFIG:Release>:${RELEASE_OPT_FLAGS}>
        -Wall -Wextra -Wno-unused-parameter
    )
    target_link_options(raytracer_gpu PRIVATE
        $<$<CONFIG:Release>:${RELEASE_LINK_FLAGS}>
    )
    target_link_libraries(raytracer_gpu PRIVATE
        Threads::Threads
        "-framework Metal"
        "-framework MetalKit"
        "-framework MetalFX"
        "-framework Cocoa"
        "-framework QuartzCore"
    )
endif()
