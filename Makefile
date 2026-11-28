CC      ?= cc
CFLAGS  ?= -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -std=c11
LDFLAGS ?= -lm

SRC = src/tensor.c src/tokenizer.c src/model.c src/train.c src/sample.c src/main.c
HDR = src/tensor.h src/tokenizer.h src/model.h src/cli.h

llm: $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o llm $(SRC) $(LDFLAGS)

clean:
	rm -rf llm build

.PHONY: clean
