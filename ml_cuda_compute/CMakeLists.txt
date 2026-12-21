# ml_cuda_compute: CUDA compute kernels with no onnx-light dependency.
#
# Every CUDA runtime call of the project lives in this library so the onnx-light
# integration layer compiles with the host C++ compiler only.

file(GLOB_RECURSE ML_CUDA_COMPUTE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")

add_library(ml_cuda_compute STATIC ${ML_CUDA_COMPUTE_SOURCES})
target_include_directories(ml_cuda_compute
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(ml_cuda_compute PUBLIC cxx_std_20)
target_compile_features(ml_cuda_compute PRIVATE cuda_std_17)
set_target_properties(ml_cuda_compute PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static)
target_link_libraries(ml_cuda_compute PUBLIC CUDA::cudart_static)

# CompiledArchitectures() returns the resolved architecture list, written as
# nvcc code names: sm_XX for machine code, compute_XX for embedded PTX.
get_target_property(_ml_cuda_archs ml_cuda_compute CUDA_ARCHITECTURES)
if(_ml_cuda_archs STREQUAL "all")
  set(_ml_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_ALL}")
elseif(_ml_cuda_archs STREQUAL "all-major")
  set(_ml_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR}")
elseif(_ml_cuda_archs STREQUAL "native")
  set(_ml_cuda_archs "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
endif()
set(_ml_cuda_arch_names "")
foreach(_arch IN LISTS _ml_cuda_archs)
  if(NOT _arch MATCHES "^([0-9]+[a-z]?)(-real|-virtual)?$")
    message(FATAL_ERROR "ml_cuda_compute: cannot resolve CUDA architecture '${_arch}'.")
  endif()
  if(NOT CMAKE_MATCH_2 STREQUAL "-virtual")
    list(APPEND _ml_cuda_arch_names "\"sm_${CMAKE_MATCH_1}\"")
  endif()
  if(NOT CMAKE_MATCH_2 STREQUAL "-real")
    list(APPEND _ml_cuda_arch_names "\"compute_${CMAKE_MATCH_1}\"")
  endif()
endforeach()
if(NOT _ml_cuda_arch_names)
  message(FATAL_ERROR "ml_cuda_compute: no CUDA architecture to compile for.")
endif()
list(JOIN _ml_cuda_arch_names ", " _ml_cuda_arch_names)
file(CONFIGURE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/compiled_architectures.inc"
    CONTENT "${_ml_cuda_arch_names}\n" @ONLY)
target_include_directories(ml_cuda_compute PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(WIN32)
  # NVIDIA does not ship static cuBLAS libraries for Windows.
  target_link_libraries(ml_cuda_compute PUBLIC CUDA::cublas)
else()
  target_link_libraries(ml_cuda_compute PUBLIC CUDA::cublas_static)
endif()

# Compressing the fatbinary keeps multi-architecture binaries small; the driver
# decompresses only the image selected for the device when the module loads.
set(ONNX_LIGHT_CUDA_FATBIN_COMPRESSION "size" CACHE STRING
    "Fatbinary compression mode: size, speed, balance, default, or none.")
set_property(CACHE ONNX_LIGHT_CUDA_FATBIN_COMPRESSION PROPERTY STRINGS
    size speed balance default none)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND NOT ONNX_LIGHT_CUDA_FATBIN_COMPRESSION STREQUAL "default")
  include(CheckCompilerFlag)
  set(_fatbin_compress_flag "--compress-mode=${ONNX_LIGHT_CUDA_FATBIN_COMPRESSION}")
  check_compiler_flag(CUDA "${_fatbin_compress_flag}"
      ONNX_LIGHT_CUDA_HAS_COMPRESS_MODE_${ONNX_LIGHT_CUDA_FATBIN_COMPRESSION})
  if(ONNX_LIGHT_CUDA_HAS_COMPRESS_MODE_${ONNX_LIGHT_CUDA_FATBIN_COMPRESSION})
    target_compile_options(ml_cuda_compute PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${_fatbin_compress_flag}>)
  elseif(NOT ONNX_LIGHT_CUDA_FATBIN_COMPRESSION STREQUAL "none")
    # nvcc older than 12.8 has no --compress-mode.
    target_compile_options(ml_cuda_compute PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>)
  endif()
endif()
