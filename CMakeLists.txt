cmake_minimum_required(VERSION 3.24)

# Default to a Release build when no build type is specified.
get_property(_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _is_multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING
      "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
      "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

option(ONNX_LIGHT_CUDA_NATIVE_ARCHITECTURES
       "Build only for CUDA architectures detected on this machine." OFF)
set(_onnx_light_cuda_default_architectures OFF)
if(ONNX_LIGHT_CUDA_NATIVE_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # Replaced after project() once the toolkit's architectures are known.
  set(CMAKE_CUDA_ARCHITECTURES all-major)
  set(_onnx_light_cuda_default_architectures ON)
endif()

project(onnx_light_cuda VERSION 0.3.1 LANGUAGES CXX CUDA)

# The default targets Ada (8.9) and every later major architecture supported by
# the toolkit, with PTX for the newest one so future GPUs still run.
if(_onnx_light_cuda_default_architectures AND CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
  set(CMAKE_CUDA_ARCHITECTURES 89-real)
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR)
    string(REGEX MATCH "^[0-9]+" _arch_number "${_arch}")
    if(_arch_number GREATER 89)
      list(APPEND CMAKE_CUDA_ARCHITECTURES "${_arch}")
    endif()
  endforeach()
endif()
message(STATUS "onnx-light-cuda: CUDA architectures ${CMAKE_CUDA_ARCHITECTURES}")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _onnx_light_requirement
    REGEX "^[ \t]*\"onnx-light==[0-9.]+\"")
string(REGEX MATCH "[0-9]+(\\.[0-9]+)*"
    ONNX_LIGHT_CUDA_ONNX_LIGHT_VERSION "${_onnx_light_requirement}")
if(NOT ONNX_LIGHT_CUDA_ONNX_LIGHT_VERSION)
  message(FATAL_ERROR "Missing onnx-light version pin in pyproject.toml")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(ONNX_LIGHT_CUDA_BUILD_TESTS "Build C++ unit tests." OFF)
option(ONNX_LIGHT_CUDA_BUILD_PYTHON "Build Python extension." ON)
option(ONNX_LIGHT_CUDA_PYTHON_STABLE_ABI
       "Build Python extensions with CPython's stable ABI." ON)
option(ONNX_LIGHT_CUDA_INSTALL "Install the C++ library and headers." ON)
option(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT
       "Build the onnx-light kernel registration library (requires onnx-light)." OFF)
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR "" CACHE PATH
    "Path to a local onnx-light source tree whose headers match the already-built \
Python runtime.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY "" CACHE FILEPATH
    "Exact onnx-light core shared library loaded by the Python runtime.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY "" CACHE FILEPATH
    "Exact onnx-light proto shared library loaded by the Python runtime.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY "" CACHE FILEPATH
    "Exact onnx-light threading shared library loaded by the Python runtime.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_IMPLIB "" CACHE FILEPATH
    "Windows import library for ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_IMPLIB "" CACHE FILEPATH
    "Windows import library for ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY.")
set(ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_IMPLIB "" CACHE FILEPATH
    "Windows import library for ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY.")

option(ONNX_LIGHT_CUDA_RELEASE_WHEEL
       "Link release wheels to the sibling installed onnx-light runtime." OFF)
if(ONNX_LIGHT_CUDA_RELEASE_WHEEL)
  # Headers come from ../onnx-light (cloned at the released tag), libraries
  # from the installed onnx-light wheel the extension loads at runtime.
  set(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT ON)
  get_filename_component(ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/../onnx-light" ABSOLUTE)
  find_package(Python COMPONENTS Interpreter REQUIRED)
  execute_process(
      COMMAND "${Python_EXECUTABLE}" -c
          "from onnx_light import get_cpp_build_info; info = get_cpp_build_info(); print(info['core_library']); print(info['proto_library'])"
      OUTPUT_VARIABLE _onnx_light_runtime_libraries
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _onnx_light_runtime_status)
  if(NOT _onnx_light_runtime_status EQUAL 0)
    message(FATAL_ERROR "Could not locate the installed onnx-light runtime.")
  endif()
  string(REPLACE "\n" ";" _onnx_light_runtime_libraries "${_onnx_light_runtime_libraries}")
  list(GET _onnx_light_runtime_libraries 0 ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY)
  list(GET _onnx_light_runtime_libraries 1 ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY)
endif()

# A local onnx-light runtime target is not part of an export set, so the
# registration library cannot be installed as part of onnx_light_cudaTargets.
if(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT AND ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR
   AND ONNX_LIGHT_CUDA_INSTALL)
  message(STATUS
      "onnx-light-cuda: disabling ONNX_LIGHT_CUDA_INSTALL because "
      "ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR is set.")
  set(ONNX_LIGHT_CUDA_INSTALL OFF CACHE BOOL
      "Install the C++ library and headers." FORCE)
endif()

include(GNUInstallDirs)
set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

if(ONNX_LIGHT_CUDA_BUILD_PYTHON AND UNIX AND NOT APPLE)
  set(_cuda_lib_type SHARED)
else()
  set(_cuda_lib_type STATIC)
endif()

# ---------------------------------------------------------------------------
# C++ library: ml_cuda_compute (CUDA kernels, no onnx-light dependency)
# ---------------------------------------------------------------------------
add_subdirectory(ml_cuda_compute)

# ---------------------------------------------------------------------------
# onnx-light kernel registration library: lib_onnx_light_cuda_kernels
# ---------------------------------------------------------------------------
# Wraps the CUDA kernels in onnx-light ``KernelBase`` subclasses and registers
# them into onnx-light's shared ``KernelDispatchTable`` for GPU devices.
if(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT)
  set(_onnx_light_imported_library_type UNKNOWN)
  if(WIN32)
    set(_onnx_light_imported_library_type SHARED)
  endif()
  if(ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR)
    if(NOT ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY OR
       NOT ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY)
      message(FATAL_ERROR
          "ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY and "
          "ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY are required with "
          "ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR. They must name the exact "
          "shared libraries loaded by onnx-light's Python runtime.")
    endif()
    add_library(onnx_light::lib_onnx_proto
        ${_onnx_light_imported_library_type} IMPORTED GLOBAL)
    set_target_properties(onnx_light::lib_onnx_proto PROPERTIES
        IMPORTED_LOCATION "${ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_LIBRARY}")
    set(_onnx_light_include_dirs
        "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_light")
    if(EXISTS "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_proto/include/onnx_proto/onnx.h")
      list(APPEND _onnx_light_include_dirs
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_proto/include"
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_proto/include/onnx_proto"
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_proto/helpers/include")
    else()
      list(APPEND _onnx_light_include_dirs
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_light/onnx_helpers/include"
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_light/onnx_proto")
    endif()
    if(ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY OR
       EXISTS "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_threads/include/onnx_threads/config.h")
      get_filename_component(_onnx_light_libdir
          "${ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY}" DIRECTORY)
      if(ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY)
        set(_onnx_light_threads_lib "${ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY}")
      else()
        file(GLOB _onnx_light_threads_lib
            "${_onnx_light_libdir}/liblib_onnx_threads${CMAKE_SHARED_LIBRARY_SUFFIX}"
            "${_onnx_light_libdir}/lib_onnx_threads${CMAKE_SHARED_LIBRARY_SUFFIX}")
      endif()
      if(NOT _onnx_light_threads_lib)
        message(FATAL_ERROR
            "The onnx-light threading shared library is required by this source tree. "
            "Set ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_LIBRARY to the library loaded by Python.")
      endif()
      list(GET _onnx_light_threads_lib 0 _onnx_light_threads_lib)
      add_library(onnx_threads::lib_onnx_threads
          ${_onnx_light_imported_library_type} IMPORTED GLOBAL)
      set_target_properties(onnx_threads::lib_onnx_threads PROPERTIES
          IMPORTED_LOCATION "${_onnx_light_threads_lib}"
          INTERFACE_COMPILE_DEFINITIONS ONNX_THREADS_SHARED
          INTERFACE_LINK_LIBRARIES Threads::Threads)
      if(EXISTS "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_threads/include/onnx_threads/config.h")
        set_property(TARGET onnx_threads::lib_onnx_threads PROPERTY
            INTERFACE_INCLUDE_DIRECTORIES
                "${ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR}/onnx_threads/include")
      endif()
      if(WIN32)
        if(NOT ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_IMPLIB)
          message(FATAL_ERROR
              "ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_IMPLIB is required for "
              "source-runtime integration on Windows.")
        endif()
        set_property(TARGET onnx_threads::lib_onnx_threads PROPERTY
            IMPORTED_IMPLIB "${ONNX_LIGHT_CUDA_ONNX_LIGHT_THREADS_IMPLIB}")
      endif()
      target_link_libraries(onnx_light::lib_onnx_proto INTERFACE
          onnx_threads::lib_onnx_threads)
    endif()
    add_library(onnx_light::lib_onnx_core
        ${_onnx_light_imported_library_type} IMPORTED GLOBAL)
    set_target_properties(onnx_light::lib_onnx_core PROPERTIES
        IMPORTED_LOCATION "${ONNX_LIGHT_CUDA_ONNX_LIGHT_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES
            "${_onnx_light_include_dirs}"
        INTERFACE_LINK_LIBRARIES onnx_light::lib_onnx_proto)
    if(TARGET onnx_threads::lib_onnx_threads)
      target_link_libraries(onnx_light::lib_onnx_core INTERFACE
          onnx_threads::lib_onnx_threads)
    endif()
    if(ONNX_LIGHT_CUDA_ONNX_LIGHT_IMPLIB)
      if(NOT ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_IMPLIB)
        message(FATAL_ERROR
            "ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_IMPLIB is required with "
            "ONNX_LIGHT_CUDA_ONNX_LIGHT_IMPLIB.")
      endif()
      set_property(TARGET onnx_light::lib_onnx_core PROPERTY
          IMPORTED_IMPLIB "${ONNX_LIGHT_CUDA_ONNX_LIGHT_IMPLIB}")
      set_property(TARGET onnx_light::lib_onnx_proto PROPERTY
          IMPORTED_IMPLIB "${ONNX_LIGHT_CUDA_ONNX_LIGHT_PROTO_IMPLIB}")
    endif()
  else()
    find_package(onnx_light ${ONNX_LIGHT_CUDA_ONNX_LIGHT_VERSION} EXACT CONFIG REQUIRED)
  endif()

  file(GLOB_RECURSE CUDA_KERNEL_REGISTRATION_SOURCES CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/onnx_light_cuda/kernels/*.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/onnx_light_cuda/memory/*.cc")

  add_library(lib_onnx_light_cuda_kernels ${_cuda_lib_type}
      ${CUDA_KERNEL_REGISTRATION_SOURCES})
  target_include_directories(lib_onnx_light_cuda_kernels PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  set_property(TARGET lib_onnx_light_cuda_kernels
      PROPERTY POSITION_INDEPENDENT_CODE ON)
  target_compile_features(lib_onnx_light_cuda_kernels PUBLIC cxx_std_20)
  # ml_cuda_compute and its static CUDA runtime are linked into this library
  # only; consumers reach CUDA through the functions it exports.
  target_link_libraries(lib_onnx_light_cuda_kernels
      PUBLIC onnx_light::lib_onnx_core
      PRIVATE ml_cuda_compute)
  target_include_directories(lib_onnx_light_cuda_kernels PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/ml_cuda_compute/include>)
  if(UNIX AND NOT APPLE AND ONNX_LIGHT_CUDA_ONNX_LIGHT_SOURCE_DIR)
    # Keep lib_onnx_proto as a direct dependency: the local Python runtime
    # libraries have no transitive RUNPATH.
    target_link_options(lib_onnx_light_cuda_kernels PRIVATE "LINKER:--no-as-needed")
  endif()
  if(_cuda_lib_type STREQUAL "SHARED" AND TARGET onnx_light::lib_onnx_core)
    # onnx-light's libraries live in its own Python package directory, which
    # $ORIGIN cannot reach; add it explicitly.
    set(ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR "$<TARGET_FILE_DIR:onnx_light::lib_onnx_core>")
    if(ONNX_LIGHT_CUDA_RELEASE_WHEEL)
      # Both packages are installed side by side in site-packages.
      set(_onnx_light_cuda_install_libdir "$ORIGIN/../../onnx_light/onnx_py")
    else()
      set(_onnx_light_cuda_install_libdir "${ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR}")
    endif()
    set_target_properties(lib_onnx_light_cuda_kernels PROPERTIES
        INSTALL_RPATH "$ORIGIN;${_onnx_light_cuda_install_libdir}"
        BUILD_RPATH "$ORIGIN;${ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR}")
  endif()
endif()

# ---------------------------------------------------------------------------
# Python extension: _cudaregister
# ---------------------------------------------------------------------------
if(ONNX_LIGHT_CUDA_BUILD_PYTHON AND ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT)
  set(_onnx_light_cuda_nanobind_abi)
  if(ONNX_LIGHT_CUDA_PYTHON_STABLE_ABI)
    list(APPEND _onnx_light_cuda_nanobind_abi STABLE_ABI)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module
        OPTIONAL_COMPONENTS Development.SABIModule)
  else()
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  endif()

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR)
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  file(GLOB PY_REGISTER_SOURCES CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/onnx_light_cuda/onnx_py/_cudaregister*.cc")
  nanobind_add_module(_cudaregister ${_onnx_light_cuda_nanobind_abi} ${PY_REGISTER_SOURCES})
  target_include_directories(_cudaregister PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(_cudaregister PRIVATE lib_onnx_light_cuda_kernels)
  if(ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR)
    set_target_properties(_cudaregister PROPERTIES
        INSTALL_RPATH "$ORIGIN;${_onnx_light_cuda_install_libdir}"
        BUILD_RPATH "$ORIGIN;${ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR}")
  else()
    set_target_properties(_cudaregister PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        BUILD_RPATH "$ORIGIN")
  endif()
  install(TARGETS _cudaregister
      LIBRARY DESTINATION onnx_light_cuda/onnx_py
      RUNTIME DESTINATION onnx_light_cuda/onnx_py)
  if(_cuda_lib_type STREQUAL "SHARED")
    install(TARGETS lib_onnx_light_cuda_kernels
        LIBRARY DESTINATION onnx_light_cuda/onnx_py
        RUNTIME DESTINATION onnx_light_cuda/onnx_py)
  endif()
  if(SKBUILD)
    set(_wheel_sbom "${CMAKE_CURRENT_BINARY_DIR}/sbom.cdx.json")
    set(_wheel_sbom_tool "${CMAKE_CURRENT_SOURCE_DIR}/tools_ol_cuda/wheel_sbom.py")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/sbom.cdx.json" "${_wheel_sbom_tool}")
    execute_process(
        COMMAND "${Python_EXECUTABLE}" "${_wheel_sbom_tool}" generate
                "${_wheel_sbom}" "${SKBUILD_PROJECT_VERSION_FULL}"
                "${ONNX_LIGHT_CUDA_ONNX_LIGHT_VERSION}" "${nanobind_VERSION}"
                "${CUDAToolkit_VERSION}" "${CMAKE_SYSTEM_NAME}"
        COMMAND_ERROR_IS_FATAL ANY)
    install(FILES "${_wheel_sbom}" DESTINATION "${SKBUILD_METADATA_DIR}/sboms")
  endif()
endif()

# ---------------------------------------------------------------------------
# C++ install
# ---------------------------------------------------------------------------
if(ONNX_LIGHT_CUDA_INSTALL)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" "${CMAKE_CURRENT_SOURCE_DIR}/NOTICE"
      DESTINATION ".")

  install(DIRECTORY ml_cuda_compute/include/
      DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(TARGETS ml_cuda_compute
      EXPORT onnx_light_cudaTargets
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT)
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/onnx_light_cuda/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/onnx_light_cuda"
        FILES_MATCHING
        PATTERN "*.h"
        PATTERN "onnx_py" EXCLUDE)
    install(TARGETS lib_onnx_light_cuda_kernels
        EXPORT onnx_light_cudaTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  include(CMakePackageConfigHelpers)
  write_basic_package_version_file(
      "${CMAKE_CURRENT_BINARY_DIR}/onnx_light_cudaConfigVersion.cmake"
      COMPATIBILITY SameMajorVersion)
  configure_package_config_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/onnx_light_cudaConfig.cmake.in"
      "${CMAKE_CURRENT_BINARY_DIR}/onnx_light_cudaConfig.cmake"
      INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/onnx_light_cuda")
  install(EXPORT onnx_light_cudaTargets
      NAMESPACE onnx_light_cuda::
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/onnx_light_cuda")
  install(FILES
      "${CMAKE_CURRENT_BINARY_DIR}/onnx_light_cudaConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/onnx_light_cudaConfigVersion.cmake"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/onnx_light_cuda")
endif()

# ---------------------------------------------------------------------------
# C++ unit tests (GTest). Tests needing a GPU skip when none is visible.
# ---------------------------------------------------------------------------
if(ONNX_LIGHT_CUDA_BUILD_TESTS)
  enable_testing()

  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP ON
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  # Precompiled headers speed up cold builds but are not cacheable by sccache/ccache,
  # so they are off by default when a compiler launcher is configured.
  if(DEFINED ONNX_LIGHT_CUDA_USE_PCH)
    set(_onnx_light_cuda_use_pch ${ONNX_LIGHT_CUDA_USE_PCH})
  elseif(CMAKE_CXX_COMPILER_LAUNCHER MATCHES "sccache|ccache")
    set(_onnx_light_cuda_use_pch OFF)
  else()
    set(_onnx_light_cuda_use_pch ON)
  endif()
  message(STATUS "onnx-light-cuda: test precompiled headers: ${_onnx_light_cuda_use_pch}")

  # One executable per library: all test files of a library are linked together.
  function(onnx_light_cuda_add_test _name _sources _link_lib)
    add_executable(${_name} ${_sources})
    target_link_libraries(${_name} PRIVATE ${_link_lib} GTest::gtest_main)
    target_include_directories(${_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    if("lib_onnx_light_cuda_kernels" IN_LIST _link_lib AND ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR)
      set_target_properties(${_name} PROPERTIES
          BUILD_RPATH "${ONNX_LIGHT_CUDA_ONNX_LIGHT_PY_LIBDIR}")
    endif()
    if(_onnx_light_cuda_use_pch)
      # Standard and GoogleTest headers only: project headers would force full rebuilds.
      target_precompile_headers(${_name} PRIVATE
          <gtest/gtest.h> <cstddef> <cstdint> <stdexcept> <string> <vector>)
    endif()
    # Share CUDA initialization across the cases in each executable.
    add_test(NAME ${_name} COMMAND ${_name})
  endfunction()

  file(GLOB _ml_cuda_compute_test_sources CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/ml_cuda_compute/tests/*/test_*.cc")
  onnx_light_cuda_add_test(test_ml_cuda_compute "${_ml_cuda_compute_test_sources}" ml_cuda_compute)

  if(ONNX_LIGHT_CUDA_WITH_ONNX_LIGHT)
    set(_onnx_light_cuda_test_libraries lib_onnx_light_cuda_kernels)
    # The shared registration library already exports the compute functions.
    if(NOT _cuda_lib_type STREQUAL "SHARED")
      list(APPEND _onnx_light_cuda_test_libraries ml_cuda_compute)
    endif()
    file(GLOB _onnx_light_cuda_test_sources CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/unittests/cc/onnx_light_cuda/*/test_*.cc")
    onnx_light_cuda_add_test(test_onnx_light_cuda "${_onnx_light_cuda_test_sources}"
        "${_onnx_light_cuda_test_libraries}")
  endif()
endif()
