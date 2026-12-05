# ml_cuda_compute: CUDA compute kernels with no onnx-light dependency.
#
# Every CUDA runtime call of the project lives in this library so the onnx-light
# integration layer compiles with the host C++ compiler only. The CUDA runtime
# is linked statically: the resulting binaries only require the NVIDIA driver.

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
target_link_libraries(ml_cuda_compute PUBLIC CUDA::cudart_static CUDA::cublas_static)
