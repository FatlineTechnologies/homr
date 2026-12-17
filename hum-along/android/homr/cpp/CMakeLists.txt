# libhumhomr.so: the iPhone's page reader (Reader/homr, shared, not copied) behind a JNI bridge,
# for Android and, for the desktop check, Linux. Built by ../build-native.sh.
cmake_minimum_required(VERSION 3.22)
project(humhomr CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

find_package(OpenCV REQUIRED core imgproc)
file(GLOB HOMR CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../../../Reader/homr/*.cpp)
add_library(humhomr SHARED bridge.cpp ${HOMR})
target_include_directories(humhomr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../Reader ${OpenCV_INCLUDE_DIRS})
target_link_libraries(humhomr PRIVATE ${OpenCV_LIBS})
target_link_options(humhomr PRIVATE -Wl,--gc-sections -Wl,--exclude-libs,ALL)
if(ANDROID)
  # Android 15 phones with 16 KB memory pages.
  target_link_options(humhomr PRIVATE -Wl,-z,max-page-size=16384)
else()
  find_package(JNI REQUIRED)
  target_include_directories(humhomr PRIVATE ${JNI_INCLUDE_DIRS})
endif()
