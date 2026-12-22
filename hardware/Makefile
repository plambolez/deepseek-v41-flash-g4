CXX ?= c++
NVCC ?= nvcc
OUT ?= build
CPUFLAGS ?= -O3 -std=c++17 -Wall -Wextra
GPUFLAGS ?= -O3 -std=c++17 -lineinfo -Xptxas=-v,--warn-on-spills
NVLIBS ?=

.PHONY: all cpu cuda x86 inspect check
all: cpu cuda
cpu: $(OUT)/host $(OUT)/packer
x86: $(OUT)/fma
cuda: $(OUT)/gpu-fma $(OUT)/gpu $(OUT)/mma $(OUT)/isa.cubin

$(OUT):
	mkdir -p "$@"
$(OUT)/host: probes/host.cpp Makefile | $(OUT)
	$(CXX) $(CPUFLAGS) -pthread $< -o "$@"
$(OUT)/fma: host/fma.cpp Makefile | $(OUT)
	$(CXX) $(CPUFLAGS) -march=x86-64 $< -o "$@"
$(OUT)/packer: arithmetic/mma_sm120.cu Makefile | $(OUT)
	$(CXX) $(CPUFLAGS) -x c++ $< -o "$@"
$(OUT)/gpu: probes/gpu.cu Makefile | $(OUT)
	$(NVCC) $(GPUFLAGS) -gencode=arch=compute_120,code=sm_120 $< $(NVLIBS) -o "$@"
$(OUT)/mma: arithmetic/mma_sm120.cu Makefile | $(OUT)
	$(NVCC) $(GPUFLAGS) -gencode=arch=compute_120a,code=sm_120a $< $(NVLIBS) -o "$@"
$(OUT)/isa.cubin: probes/isa.cu Makefile | $(OUT)
	$(NVCC) $(GPUFLAGS) -arch=sm_120 -cubin $< -o "$@"

inspect: cuda
	cuobjdump --dump-sass "$(OUT)/gpu-fma" > "$(OUT)/gpu-fma.sass"
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=compute_120 -ptx probes/isa.cu -o "$(OUT)/isa.ptx"
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=compute_120a -ptx arithmetic/mma_sm120.cu -o "$(OUT)/mma.ptx"
	cuobjdump --dump-sass "$(OUT)/isa.cubin" > "$(OUT)/isa.sass"
	cuobjdump --dump-sass "$(OUT)/mma" > "$(OUT)/mma.sass"
	cuobjdump --dump-sass "$(OUT)/gpu" > "$(OUT)/gpu.sass"

check: cpu
	"$(OUT)/packer"
	"$(OUT)/host" read 1024 2 3
	"$(OUT)/host" chase 256 2 3
	! "$(OUT)/host" chase 0 1 1
	! "$(OUT)/host" bad 32 1 1
	bash -n host/read-sweep.sh
	! bash host/read-sweep.sh
$(OUT)/gpu-fma: probes/fma.cu Makefile | $(OUT)
	$(NVCC) $(GPUFLAGS) -gencode=arch=compute_120,code=sm_120 $< $(NVLIBS) -o "$@"
