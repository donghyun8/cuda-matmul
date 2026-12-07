NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= 86
CPPFLAGS += -Iinclude
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
CUDA_FLAGS = $(NVCCFLAGS) -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) -gencode arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)
CPU_OBJECT = build/cpu.o
CUDA_OBJECTS = build/benchmark.o build/kernels.o

.PHONY: all test test-cpu test-gpu clean
all: build/matmul

build/matmul: $(CPU_OBJECT) $(CUDA_OBJECTS)
	$(NVCC) $(CUDA_FLAGS) $^ -o $@

build/%.o: src/%.cu include/matmul.hpp include/kernels.cuh include/cuda_support.cuh | build
	$(NVCC) $(CPPFLAGS) $(CUDA_FLAGS) -Xcompiler=-Wall,-Wextra -MMD -MP -c $< -o $@

$(CPU_OBJECT): src/cpu.cpp include/matmul.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/cpu_test: tests/cpu_test.cpp $(CPU_OBJECT) include/matmul.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/cpu_test.cpp $(CPU_OBJECT) -o $@

test: test-cpu test-gpu

test-cpu: build/cpu_test
	./build/cpu_test

test-gpu: build/matmul
	./build/matmul --verify-only

build:
	mkdir -p $@

clean:
	rm -rf build

-include $(CPU_OBJECT:.o=.d) $(CUDA_OBJECTS:.o=.d)
