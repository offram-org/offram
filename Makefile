UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -pthread
EXTRA_CXXFLAGS ?=
OFFRAM_PORTABLE ?= 0
OFFRAM_NO_METAL ?= 0
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin
WIN64_DIR := $(BUILD_DIR)/win64
.DEFAULT_GOAL := offram

SRCS_IO := src/io_common.cpp src/io_macos.cpp src/io_linux_uring.cpp src/io_windows.cpp
SRCS_OFFRAM := src/offram_cli.cpp src/offram_http.cpp src/gguf_model.cpp $(SRCS_IO) src/compute_xplat.cpp
SRCS_PROBE := src/main.cpp $(SRCS_IO) src/compute_xplat.cpp
SRCS_PREDICT := src/bench_predictor.cpp src/gguf_model.cpp src/io_common.cpp
SRCS_BENCH := src/bench_pipeline.cpp src/gguf_model.cpp $(SRCS_IO)
SRCS_TEST := src/unit_tests.cpp src/offram_http.cpp src/gguf_model.cpp $(SRCS_IO)
HDRS_MODEL := src/gguf_model.hpp src/kv_page.hpp src/io_backend.hpp src/offram_edition.hpp src/offram_json.hpp src/offram_models.hpp src/offram_config.hpp src/offram_engine.hpp src/offram_http.hpp src/metal_llm.hpp src/offram_parallel.hpp src/gguf_quants_extra.hpp

BINS := $(BIN_DIR)/offram $(BIN_DIR)/offram-probe $(BIN_DIR)/offram-predict $(BIN_DIR)/offram-bench $(BIN_DIR)/offram-test

offram: $(BIN_DIR)/offram

bench: $(BIN_DIR)/offram-probe $(BIN_DIR)/offram-predict $(BIN_DIR)/offram-bench

all: $(BINS)

ARCH_CXXFLAGS :=
ifeq ($(UNAME_S),Darwin)
    ifeq ($(OFFRAM_PORTABLE),0)
        ifeq ($(UNAME_M),arm64)
            ARCH_CXXFLAGS := -mcpu=native
        else ifeq ($(UNAME_M),x86_64)
            ARCH_CXXFLAGS := -march=native
        endif
    endif
    ifeq ($(OFFRAM_NO_METAL),1)
        # CPU-only macOS build: no Metal frameworks (Apple clang has no -fopenmp).
        ARCH_CXXFLAGS += -DOFFRAM_NO_METAL
        LINK_CXX := $(CXX)
    else
        LINK_CXX := clang++
        OBJC_FLAGS := -fobjc-arc
        GPU_SRC := src/gpu_metal.mm
        METAL_LLM_OBJ := $(BUILD_DIR)/obj/metal_llm.o
        LDFLAGS := -framework Metal -framework Foundation
    endif
else
    LINK_CXX := $(CXX)
    ARCH_CXXFLAGS := -fopenmp
    ifeq ($(OFFRAM_PORTABLE),0)
        ARCH_CXXFLAGS += -march=native
    endif
endif
EFFECTIVE_CXXFLAGS := $(CXXFLAGS) $(ARCH_CXXFLAGS) $(EXTRA_CXXFLAGS)

ifneq ($(METAL_LLM_OBJ),)
$(METAL_LLM_OBJ): src/metal_llm.mm src/metal_llm.hpp src/gguf_model.hpp src/kv_page.hpp src/offram_parallel.hpp src/gguf_quants_extra.hpp
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(OBJC_FLAGS) -c src/metal_llm.mm -o $@
endif

$(BIN_DIR)/offram: $(SRCS_OFFRAM) $(GPU_SRC) $(METAL_LLM_OBJ) $(HDRS_MODEL) src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(OBJC_FLAGS) $(SRCS_OFFRAM) $(GPU_SRC) $(METAL_LLM_OBJ) $(LDFLAGS) -o $@

$(BIN_DIR)/offram-probe: $(SRCS_PROBE) $(GPU_SRC) src/io_backend.hpp src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(OBJC_FLAGS) $(SRCS_PROBE) $(GPU_SRC) $(LDFLAGS) -o $@

$(BIN_DIR)/offram-predict: $(SRCS_PREDICT) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_PREDICT) -o $@

$(BIN_DIR)/offram-bench: $(SRCS_BENCH) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_BENCH) -o $@

$(BIN_DIR)/offram-test: $(SRCS_TEST) $(METAL_LLM_OBJ) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(LINK_CXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_TEST) $(METAL_LLM_OBJ) $(LDFLAGS) -o $@

check: $(BINS)
	./$(BIN_DIR)/offram-test
	@set -e; \
	doc_out=$$(./$(BIN_DIR)/offram doctor); \
	printf '%s\n' "$$doc_out" | grep -q "Community"; \
	printf '%s\n' "$$doc_out" | grep -q "concurrency=1"

MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
MINGW_OMP ?= -fopenmp
MINGW_ARCH_FLAGS :=
ifeq ($(OFFRAM_PORTABLE),0)
    MINGW_ARCH_FLAGS := -mavx2 -mfma -mf16c
endif
MINGW_FLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror $(MINGW_ARCH_FLAGS) -static -pthread -DNOMINMAX $(MINGW_OMP) $(EXTRA_CXXFLAGS)
MINGW_NET_LIBS := -lws2_32
WIN64_BINS := $(WIN64_DIR)/offram.exe $(WIN64_DIR)/offram-probe.exe $(WIN64_DIR)/offram-predict.exe $(WIN64_DIR)/offram-bench.exe $(WIN64_DIR)/offram-test.exe

win64: $(WIN64_BINS)

$(WIN64_DIR)/offram.exe: $(SRCS_OFFRAM) $(HDRS_MODEL) src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_OFFRAM) $(MINGW_NET_LIBS) -o $@

$(WIN64_DIR)/offram-probe.exe: $(SRCS_PROBE) src/io_backend.hpp src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_PROBE) -o $@

$(WIN64_DIR)/offram-predict.exe: $(SRCS_PREDICT) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_PREDICT) -o $@

$(WIN64_DIR)/offram-bench.exe: $(SRCS_BENCH) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_BENCH) -o $@

$(WIN64_DIR)/offram-test.exe: $(SRCS_TEST) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_TEST) $(MINGW_NET_LIBS) -o $@

install: $(BIN_DIR)/offram
	mkdir -p "$(DESTDIR)$(BINDIR)"
	rm -f "$(DESTDIR)$(BINDIR)/offram"
	install -m 0755 $(BIN_DIR)/offram "$(DESTDIR)$(BINDIR)/offram"
	@echo "Installed offram -> $(DESTDIR)$(BINDIR)/offram"
	@case ":$$PATH:" in \
	  *":$(DESTDIR)$(BINDIR):"*) ;; \
	  *) echo "NOTE: add $(DESTDIR)$(BINDIR) to PATH: export PATH=\"$(DESTDIR)$(BINDIR):\$$PATH\"" ;; \
	esac

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/offram"

.PHONY: offram bench all check clean win64 install uninstall
clean:
	rm -rf $(BUILD_DIR)
	rm -f offram offram-probe offram-predict offram-bench offram-test *.exe
