# go-mnist-tflite

> **This repository is archived.** TensorFlow Lite has been succeeded by
> LiteRT, and this project now lives on as
> [go-mnist-litert](https://github.com/mattn/go-mnist-litert), which runs the
> same model with [go-litert](https://github.com/mattn/go-litert) and
> builds without cgo.

Read handwritten digits with a convolutional neural network, in Go only.

A sibling project of
[go-fizzbuzz-tflite](https://github.com/mattn/go-fizzbuzz-tflite),
[go-kani-tflite](https://github.com/mattn/go-kani-tflite),
[go-iris-tflite](https://github.com/mattn/go-iris-tflite),
[go-sazae-tflite](https://github.com/mattn/go-sazae-tflite),
[go-bungo-tflite](https://github.com/mattn/go-bungo-tflite) and
[go-kuzushiji-tflite](https://github.com/mattn/go-kuzushiji-tflite): the
network is trained in pure Go with a hand-written backprop/Adam
implementation — no Python and no TensorFlow — and the `.tflite` flatbuffer,
CONV_2D, MAX_POOL_2D and RESHAPE operators included, is generated directly
from Go, then run with [go-tflite](https://github.com/mattn/go-tflite).

## How it works

1. `cmd/fetch` downloads MNIST (LeCun, Cortes and Burges' 70,000 28x28
   handwritten digits) in idx format from the mirror the PyTorch project
   uses.
2. `cmd/train` trains conv3x3x16 ReLU → maxpool → conv3x3x32 ReLU → maxpool
   → dense softmax, 12,810 parameters, in NHWC layout with VALID padding so
   the weights drop straight into the TFLite graph. The convolution forward
   and backward passes are ~60 lines of plain loops; one batch is spread
   over worker goroutines whose gradients are summed in a fixed order, so
   training is exactly reproducible for a given seed on any number of cores
   (12 epochs ≈ 3.5 minutes). Identical to go-kuzushiji-tflite's trainer —
   only the dataset differs.
3. The command draws random test images in the terminal with ▀ half-blocks
   and reads them with go-tflite + XNNPACK.

```
$ go run ./cmd/train
epoch 12/12 - loss: 0.0188 - test accuracy: 98.99%
test accuracy: 9899/10000 (98.99%)
  0  99.4%  1  99.7%  2  98.3%  3  99.6%  4  99.4%
  5  99.1%  6  99.2%  7  99.3%  8  97.7%  9  98.1%
wrote mnist_model.tflite

$ go run . -eval
test accuracy: 9899/10000 (98.99%, 208ms)
```

The two numbers agreeing to the last image is the point: the flatbuffer
assembled by hand computes exactly what the Go training loop computed, and
XNNPACK pushes the whole test set through it in 0.2 seconds.

The same 12,810 parameters that read modern digits at 99% manage only 91.6%
on kuzushiji — a tidy measure of how much harder cursive hiragana are.

## Usage

Requires `libtensorflowlite_c.so` (see go-tflite for how to build it).

```
$ go run ./cmd/fetch     # ~11MB into data/ (not distributed here)
$ go run ./cmd/train     # optional: mnist_model.tflite is checked in
$ go run .               # draw random test images in the terminal and read them
$ go run . -eval         # score all 10,000 test images through TFLite
```

## Data

MNIST was created by Yann LeCun, Corinna Cortes and Christopher J.C. Burges
(CC BY-SA 3.0). `cmd/fetch` downloads it from
`ossci-datasets.s3.amazonaws.com`, the mirror maintained for PyTorch.

## License

MIT (the code; the dataset is CC BY-SA 3.0, see above)

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
