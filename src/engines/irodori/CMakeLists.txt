cmake_minimum_required(VERSION 3.20)
project(irodori C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# Default ISA: AVX2 + FMA + F16C (no -march=native). Override with -DIRN_ARCH_FLAGS="-march=native".
# Windows: clang-cl is the tested-to-compile choice next to MinGW; MSVC itself is untested.
# AArch64: NEON through include/irn/simd.hpp.  NEON, FMA and the fp16 <-> fp32 conversions are all base
# ARMv8.0, so -march=armv8-a is enough (Apple silicon: -mcpu=apple-m1, which runs on every such Mac).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(IRN_AARCH64 ON)
else()
  set(IRN_AARCH64 OFF)
endif()
if(MSVC)  # MSVC or clang-cl
  set(IRN_ARCH_FLAGS "/arch:AVX2" CACHE STRING "ISA flags")
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")
elseif(IRN_AARCH64 AND APPLE)
  set(IRN_ARCH_FLAGS "-mcpu=apple-m1" CACHE STRING "ISA flags")
elseif(IRN_AARCH64)
  set(IRN_ARCH_FLAGS "-march=armv8-a" CACHE STRING "ISA flags")
else()
  set(IRN_ARCH_FLAGS "-mavx2;-mfma;-mf16c" CACHE STRING "ISA flags")
endif()

add_library(irn INTERFACE)
target_include_directories(irn INTERFACE include)
if(MSVC)
  target_compile_options(irn INTERFACE ${IRN_ARCH_FLAGS} /fp:precise /W3 /EHsc)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(irn INTERFACE /clang:-ffp-contract=off /clang:-mfma /clang:-mf16c)
  endif()
else()
  target_compile_options(irn INTERFACE ${IRN_ARCH_FLAGS} -ffp-contract=off -Wall -Wextra)
endif()
find_package(Threads REQUIRED)
target_link_libraries(irn INTERFACE Threads::Threads ${CMAKE_DL_LIBS})

# C API: libirn.so (only the irn_* symbols are exported; depends on libc / libm only)
# src/irn_tts_c.cpp is the core API (include/irn/irn_tts.h): text -> speech, built from the parts of irn.h.
add_library(irn_shared SHARED src/irn_c.cpp src/irn_tts_c.cpp)
target_link_libraries(irn_shared PRIVATE irn)
target_include_directories(irn_shared PUBLIC include)
set_target_properties(irn_shared PROPERTIES OUTPUT_NAME irn CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)
target_compile_definitions(irn_shared PRIVATE IRN_BUILD_DLL)
if(WIN32)
  # exports come from IRN_API (__declspec(dllexport)); the DLL is irn.dll
  set_target_properties(irn_shared PROPERTIES PREFIX "")
  if(MINGW)
    target_link_options(irn_shared PRIVATE -static)
  endif()
elseif(APPLE)
  # exports come from IRN_API (default visibility) with everything else hidden; libc++ is a system library
  set_target_properties(irn_shared PROPERTIES INSTALL_NAME_DIR "@rpath" BUILD_WITH_INSTALL_RPATH ON)
else()
  target_link_options(irn_shared PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL
                      -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/irn.map)
endif()

# irn_tts_cli: text -> WAV through the core API (include/irn/irn_tts.h) of the shared library.
add_executable(irn_tts_cli tools/irn_tts_cli.cpp)
target_link_libraries(irn_tts_cli PRIVATE irn_shared)
if(NOT MSVC)
  target_compile_options(irn_tts_cli PRIVATE -Wall -Wextra)
endif()
if(APPLE)
  set_target_properties(irn_tts_cli PROPERTIES BUILD_RPATH "@loader_path")
elseif(MINGW)
  target_link_options(irn_tts_cli PRIVATE -static)
elseif(NOT WIN32)
  target_link_options(irn_tts_cli PRIVATE -static-libstdc++ -static-libgcc)
  set_target_properties(irn_tts_cli PROPERTIES BUILD_RPATH "\$ORIGIN")
endif()
