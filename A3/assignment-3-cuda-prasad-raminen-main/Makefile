NVCC      = nvcc
NVCCFLAGS = -arch=sm_70 -O3
TARGET    = conv2d
SRC       = conv2d.cu

all: $(TARGET)

$(TARGET): $(SRC) common.h
	$(NVCC) $(NVCCFLAGS) -o $(TARGET) $(SRC)

run: $(TARGET)
	./$(TARGET)

profile: $(TARGET)
	ncu --set full ./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run profile clean
