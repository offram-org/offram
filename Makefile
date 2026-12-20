UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -pthread
EXTRA_CXXFLAGS ?=
OFFRAM_PORTABLE ?= 0
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

BUILD_DIR := build
BIN_DIR := $(BUILD_DIR)/bin
WIN64_DIR := $(BUILD_DIR)/win64
.DEFAULT_GOAL := offram

SRCS_IO := src/io_common.cpp src/io_macos.cpp src/io_linux_uring.cpp src/io_windows.cpp
SRCS_OFFRAM := src/offram_cli.cpp src/offram_http.cpp src/gguf_model.cpp $(SRCS_IO) src/compute_xplat.cpp
SRCS_TEST := src/unit_tests.cpp src/offram_http.cpp src/gguf_model.cpp $(SRCS_IO)
HDRS_MODEL := src/gguf_model.hpp src/kv_page.hpp src/io_backend.hpp src/offram_edition.hpp src/offram_json.hpp src/offram_models.hpp src/offram_config.hpp src/offram_engine.hpp src/offram_http.hpp src/metal_llm.hpp src/offram_parallel.hpp src/gguf_quants_extra.hpp

offram: $(BIN_DIR)/offram

all: $(BIN_DIR)/offram $(BIN_DIR)/offram-test

ifeq ($(UNAME_S),Darwin)
    OBJCXX := clang++
    ARCH_CXXFLAGS :=
    ifeq ($(OFFRAM_PORTABLE),0)
        ifeq ($(UNAME_M),arm64)
            ARCH_CXXFLAGS := -mcpu=native
        else ifeq ($(UNAME_M),x86_64)
            ARCH_CXXFLAGS := -march=native
        endif
    endif
    EFFECTIVE_CXXFLAGS := $(CXXFLAGS) $(ARCH_CXXFLAGS) $(EXTRA_CXXFLAGS)
    OBJCXXFLAGS := $(EFFECTIVE_CXXFLAGS) -fobjc-arc
    LDFLAGS := -framework Metal -framework Foundation
    METAL_LLM_OBJ := $(BUILD_DIR)/obj/metal_llm.o

$(METAL_LLM_OBJ): src/metal_llm.mm src/metal_llm.hpp src/gguf_model.hpp src/kv_page.hpp src/offram_parallel.hpp
	@mkdir -p $(@D)
	$(OBJCXX) $(OBJCXXFLAGS) -c src/metal_llm.mm -o $@

$(BIN_DIR)/offram: $(SRCS_OFFRAM) src/gpu_metal.mm $(METAL_LLM_OBJ) $(HDRS_MODEL) src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(OBJCXX) $(OBJCXXFLAGS) $(SRCS_OFFRAM) src/gpu_metal.mm $(METAL_LLM_OBJ) $(LDFLAGS) -o $@

$(BIN_DIR)/offram-test: $(SRCS_TEST) $(METAL_LLM_OBJ) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(OBJCXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_TEST) $(METAL_LLM_OBJ) $(LDFLAGS) -o $@
else
    ARCH_CXXFLAGS := -fopenmp
    ifeq ($(OFFRAM_PORTABLE),0)
        ARCH_CXXFLAGS += -march=native
    endif
    EFFECTIVE_CXXFLAGS := $(CXXFLAGS) $(ARCH_CXXFLAGS) $(EXTRA_CXXFLAGS)

$(BIN_DIR)/offram: $(SRCS_OFFRAM) $(HDRS_MODEL) src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(CXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_OFFRAM) -o $@

$(BIN_DIR)/offram-test: $(SRCS_TEST) $(HDRS_MODEL)
	@mkdir -p $(@D)
	$(CXX) $(EFFECTIVE_CXXFLAGS) $(SRCS_TEST) -o $@
endif

check: $(BIN_DIR)/offram-test $(BIN_DIR)/offram
	./$(BIN_DIR)/offram-test
	@set -e; \
	doc_out=$$(./$(BIN_DIR)/offram doctor); \
	printf '%s\n' "$$doc_out" | grep -q "Community"; \
	printf '%s\n' "$$doc_out" | grep -q "concurrency=1"

MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
MINGW_OMP ?= -fopenmp
MINGW_FLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -mavx2 -mfma -mf16c -static -pthread -DNOMINMAX $(MINGW_OMP)
MINGW_NET_LIBS := -lws2_32
WIN64_BINS := $(WIN64_DIR)/offram.exe $(WIN64_DIR)/offram-test.exe

win64: $(WIN64_BINS)

$(WIN64_DIR)/offram.exe: $(SRCS_OFFRAM) $(HDRS_MODEL) src/gpu_backend.hpp
	@mkdir -p $(@D)
	$(MINGW_CXX) $(MINGW_FLAGS) $(SRCS_OFFRAM) $(MINGW_NET_LIBS) -o $@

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

.PHONY: offram all check clean win64 install uninstall
clean:
	rm -rf $(BUILD_DIR)
	rm -f offram offram-test *.exe
