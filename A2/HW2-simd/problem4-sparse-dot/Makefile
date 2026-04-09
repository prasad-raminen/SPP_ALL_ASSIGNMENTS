CC = gcc
CFLAGS =  -mavx2 -mfma -Wall -Wextra
LDFLAGS = -lm

TARGET = sparse_dot
SRC = sparse_dot.c

.PHONY: all clean run debug

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

debug: CFLAGS = -g -mavx2 -mfma -Wall -Wextra
debug: $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
