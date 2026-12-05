UNAME_S := $(shell uname -s)

CXX      ?= clang++
STD_FLAG := -std=c++17
OPT_FLAGS := -O3 -DNDEBUG -fno-math-errno -ffp-contract=fast -flto
ifeq ($(UNAME_S),Darwin)
    ARCH_FLAG := -mcpu=native
else
    ARCH_FLAG := -march=native
endif
WARN_FLAGS := -Wall -Wextra -Wno-unused-parameter
INC_FLAGS  := -Icode
DEP_FLAGS  := -MMD -MP

BASE_CXXFLAGS := $(STD_FLAG) $(OPT_FLAGS) $(ARCH_FLAG) $(WARN_FLAGS) $(INC_FLAGS) $(DEP_FLAGS)
OBJC_FLAGS    := -fobjc-arc
LDFLAGS       := -flto -lpthread
APPLE_FRAMEWORKS := -framework Metal -framework MetalKit -framework MetalFX -framework Cocoa -framework QuartzCore

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/make_obj

TARGETS := $(BUILD_DIR)/raytracer $(BUILD_DIR)/verify_tests
ifeq ($(UNAME_S),Darwin)
    TARGETS += $(BUILD_DIR)/raytracer_gpu
endif

OBJS := \
    $(OBJ_DIR)/main.o \
    $(OBJ_DIR)/verify_tests.o \
    $(OBJ_DIR)/stb_impl.o

ifeq ($(UNAME_S),Darwin)
    OBJS += $(OBJ_DIR)/InteractiveApp.o $(OBJ_DIR)/MetalRenderer.o
endif

DEPS := $(OBJS:.o=.d)

.PHONY: all test clean

all: $(TARGETS)

$(BUILD_DIR) $(OBJ_DIR):
	@mkdir -p $@

$(OBJ_DIR)/main.o: code/main.cpp | $(OBJ_DIR)
	$(CXX) $(BASE_CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/verify_tests.o: code/verify_tests.cpp | $(OBJ_DIR)
	$(CXX) $(BASE_CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/stb_impl.o: code/third_party/stb_impl.cpp | $(OBJ_DIR)
	$(CXX) $(BASE_CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/InteractiveApp.o: code/gpu/InteractiveApp.mm | $(OBJ_DIR)
	$(CXX) $(BASE_CXXFLAGS) $(OBJC_FLAGS) -c $< -o $@

$(OBJ_DIR)/MetalRenderer.o: code/gpu/MetalRenderer.mm | $(OBJ_DIR)
	$(CXX) $(BASE_CXXFLAGS) $(OBJC_FLAGS) -c $< -o $@

$(BUILD_DIR)/raytracer: $(OBJ_DIR)/main.o $(OBJ_DIR)/stb_impl.o | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/verify_tests: $(OBJ_DIR)/verify_tests.o $(OBJ_DIR)/stb_impl.o | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) $^ -o $@ $(LDFLAGS)

ifeq ($(UNAME_S),Darwin)
$(BUILD_DIR)/raytracer_gpu: $(OBJ_DIR)/InteractiveApp.o $(OBJ_DIR)/MetalRenderer.o $(OBJ_DIR)/stb_impl.o | $(BUILD_DIR)
	$(CXX) $(BASE_CXXFLAGS) $^ -o $@ $(LDFLAGS) $(APPLE_FRAMEWORKS)
endif

test: all
	./$(BUILD_DIR)/verify_tests
ifeq ($(UNAME_S),Darwin)
	./$(BUILD_DIR)/raytracer_gpu --test-physics
endif

clean:
	rm -rf $(OBJ_DIR) $(BUILD_DIR)/raytracer $(BUILD_DIR)/verify_tests $(BUILD_DIR)/raytracer_gpu

-include $(DEPS)
