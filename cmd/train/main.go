// Command train trains the digit classifier on MNIST with a hand-written
// convolutional network — backprop, Adam, no TensorFlow, no C — and writes
// the result as a TensorFlow Lite flatbuffer.
//
// The network is the same CNN as go-kuzushiji-tflite's: conv 3x3x16 ReLU, maxpool 2x2,
// conv 3x3x32 ReLU, maxpool 2x2, then a dense softmax layer over the 800
// remaining activations — 12,810 parameters. Everything runs in NHWC layout
// with VALID padding so the weights drop straight into the flatbuffer's
// CONV_2D / MAX_POOL_2D / RESHAPE / FULLY_CONNECTED graph.
//
// One batch is spread over worker goroutines; each accumulates its own
// gradients and they are summed in worker order, so training is exactly
// reproducible for a given seed no matter how many cores run it.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	flatbuffers "github.com/google/flatbuffers/go"

	"github.com/mattn/go-mnist-tflite/mnist"
)

// network shape: 28x28x1 -> conv3x3 -> 26x26x8 -> pool -> 13x13x8
// -> conv3x3 -> 11x11x16 -> pool -> 5x5x16 = 400 -> dense -> 10
const (
	size    = mnist.Size
	classes = len(mnist.Names)

	k     = 3 // conv kernel size
	c1    = 16
	h1    = size - k + 1 // 26
	p1    = h1 / 2       // 13
	c2    = 32
	h2    = p1 - k + 1 // 11
	p2    = h2 / 2     // 5
	flat  = p2 * p2 * c2
	batch = 64

	// Adam (Keras defaults)
	lr      = 0.001
	beta1   = 0.9
	beta2   = 0.999
	epsilon = 1e-7
)

// params is one set of network weights, or one set of gradients for them.
type params struct {
	w1, b1 []float64 // conv1 [c1][k][k][1], [c1]
	w2, b2 []float64 // conv2 [c2][k][k][c1], [c2]
	w3, b3 []float64 // dense [flat][classes], [classes]
}

func newParams() *params {
	return &params{
		w1: make([]float64, c1*k*k*1), b1: make([]float64, c1),
		w2: make([]float64, c2*k*k*c1), b2: make([]float64, c2),
		w3: make([]float64, flat*classes), b3: make([]float64, classes),
	}
}

func (p *params) each(f func(name string, v []float64)) {
	f("w1", p.w1)
	f("b1", p.b1)
	f("w2", p.w2)
	f("b2", p.b2)
	f("w3", p.w3)
	f("b3", p.b3)
}

func (p *params) reset() {
	p.each(func(_ string, v []float64) { clear(v) })
}

func (p *params) add(q *params) {
	dst := map[string][]float64{}
	p.each(func(name string, v []float64) { dst[name] = v })
	q.each(func(name string, v []float64) {
		d := dst[name]
		for i, x := range v {
			d[i] += x
		}
	})
}

// glorot initializes weights with glorot_uniform (Keras default), fan
// counted per Keras: receptive field times channels for conv layers.
func (p *params) glorot(r *rand.Rand) {
	init := func(w []float64, fanIn, fanOut int) {
		limit := math.Sqrt(6.0 / float64(fanIn+fanOut))
		for i := range w {
			w[i] = (r.Float64()*2 - 1) * limit
		}
	}
	init(p.w1, k*k*1, k*k*c1)
	init(p.w2, k*k*c1, k*k*c2)
	init(p.w3, flat, classes)
}

// adam holds first and second moment estimates, same shapes as params.
type adam struct{ m, v *params }

// apply performs one Adam update from accumulated gradients, using the
// Keras 3 formulation (bias corrections folded into the learning rate,
// epsilon added to the uncorrected sqrt(v)).
func (a *adam) apply(w, g *params, t int) {
	alpha := lr * math.Sqrt(1-math.Pow(beta2, float64(t))) / (1 - math.Pow(beta1, float64(t)))
	ms, vs := map[string][]float64{}, map[string][]float64{}
	a.m.each(func(name string, v []float64) { ms[name] = v })
	a.v.each(func(name string, v []float64) { vs[name] = v })
	gs := map[string][]float64{}
	g.each(func(name string, v []float64) { gs[name] = v })
	w.each(func(name string, wv []float64) {
		m, v, g := ms[name], vs[name], gs[name]
		for i, gi := range g {
			m[i] = beta1*m[i] + (1-beta1)*gi
			v[i] = beta2*v[i] + (1-beta2)*gi*gi
			wv[i] -= alpha * m[i] / (math.Sqrt(v[i]) + epsilon)
		}
	})
}

// scratch is one worker's activations, deltas and gradient accumulators.
type scratch struct {
	x        []float64 // input [size][size][1]
	a1       []float64 // conv1 output after ReLU [h1][h1][c1]
	q1       []float64 // pool1 output [p1][p1][c1]
	i1       []int     // pool1 argmax index into a1
	a2       []float64 // conv2 output after ReLU [h2][h2][c2]
	q2       []float64 // pool2 output [p2][p2][c2] — this is the flat layer
	i2       []int
	p        []float64 // class probabilities
	da1, dq1 []float64
	da2, dq2 []float64
	dp       []float64
	grad     *params
	loss     float64
}

func newScratch() *scratch {
	return &scratch{
		x:  make([]float64, size*size),
		a1: make([]float64, h1*h1*c1), q1: make([]float64, p1*p1*c1), i1: make([]int, p1*p1*c1),
		a2: make([]float64, h2*h2*c2), q2: make([]float64, p2*p2*c2), i2: make([]int, p2*p2*c2),
		p:   make([]float64, classes),
		da1: make([]float64, h1*h1*c1), dq1: make([]float64, p1*p1*c1),
		da2: make([]float64, h2*h2*c2), dq2: make([]float64, p2*p2*c2),
		dp:   make([]float64, classes),
		grad: newParams(),
	}
}

// convForward computes out = relu(conv2d(in, w) + b) with VALID padding and
// stride 1. in is [inH][inH][inC], w is [outC][k][k][inC], out is
// [outH][outH][outC] with outH = inH-k+1.
func convForward(in []float64, inH, inC int, w, b []float64, outC int, out []float64) {
	outH := inH - k + 1
	for y := 0; y < outH; y++ {
		for x := 0; x < outH; x++ {
			for o := 0; o < outC; o++ {
				sum := b[o]
				for ky := 0; ky < k; ky++ {
					row := in[((y+ky)*inH+x)*inC:]
					wrow := w[((o*k+ky)*k)*inC:]
					for i := 0; i < k*inC; i++ {
						sum += row[i] * wrow[i]
					}
				}
				out[(y*outH+x)*outC+o] = max(sum, 0)
			}
		}
	}
}

// convBackward accumulates dW/db from dOut (already masked by ReLU) and, if
// dIn is not nil, the gradient with respect to the layer input.
func convBackward(in []float64, inH, inC int, w []float64, outC int, dOut []float64, gw, gb, dIn []float64) {
	outH := inH - k + 1
	if dIn != nil {
		clear(dIn)
	}
	for y := 0; y < outH; y++ {
		for x := 0; x < outH; x++ {
			for o := 0; o < outC; o++ {
				d := dOut[(y*outH+x)*outC+o]
				if d == 0 {
					continue
				}
				gb[o] += d
				for ky := 0; ky < k; ky++ {
					row := in[((y+ky)*inH+x)*inC:]
					wrow := w[((o*k+ky)*k)*inC:]
					grow := gw[((o*k+ky)*k)*inC:]
					if dIn != nil {
						drow := dIn[((y+ky)*inH+x)*inC:]
						for i := 0; i < k*inC; i++ {
							grow[i] += row[i] * d
							drow[i] += wrow[i] * d
						}
					} else {
						for i := 0; i < k*inC; i++ {
							grow[i] += row[i] * d
						}
					}
				}
			}
		}
	}
}

// poolForward is 2x2 max pooling with stride 2 and VALID padding, recording
// the winning input index for the backward pass.
func poolForward(in []float64, inH, c int, out []float64, idx []int) {
	outH := inH / 2
	for y := 0; y < outH; y++ {
		for x := 0; x < outH; x++ {
			for o := 0; o < c; o++ {
				best := ((2*y)*inH+2*x)*c + o
				for _, j := range [3]int{((2*y)*inH+2*x+1)*c + o, ((2*y+1)*inH+2*x)*c + o, ((2*y+1)*inH+2*x+1)*c + o} {
					if in[j] > in[best] {
						best = j
					}
				}
				out[(y*outH+x)*c+o] = in[best]
				idx[(y*outH+x)*c+o] = best
			}
		}
	}
}

// forward runs the network on the image in s.x and fills s.p.
func forward(w *params, s *scratch) {
	convForward(s.x, size, 1, w.w1, w.b1, c1, s.a1)
	poolForward(s.a1, h1, c1, s.q1, s.i1)
	convForward(s.q1, p1, c1, w.w2, w.b2, c2, s.a2)
	poolForward(s.a2, h2, c2, s.q2, s.i2)

	copy(s.p, w.b3)
	for i, v := range s.q2 {
		if v == 0 {
			continue
		}
		row := w.w3[i*classes:]
		for j := range s.p {
			s.p[j] += v * row[j]
		}
	}
	maxv := s.p[0]
	for _, v := range s.p[1:] {
		maxv = max(maxv, v)
	}
	var sum float64
	for j := range s.p {
		s.p[j] = math.Exp(s.p[j] - maxv)
		sum += s.p[j]
	}
	for j := range s.p {
		s.p[j] /= sum
	}
}

// step runs forward + backward for one sample, accumulating gradients and
// the crossentropy loss into the worker's scratch.
func step(w *params, s *scratch, img []byte, label int, invN float64) {
	for i, v := range img {
		s.x[i] = float64(v) / 255
	}
	forward(w, s)
	s.loss -= math.Log(max(s.p[label], 1e-12))

	// categorical crossentropy + softmax: dlogits = (p - y) / n
	for j := range s.dp {
		y := 0.0
		if j == label {
			y = 1
		}
		s.dp[j] = (s.p[j] - y) * invN
		s.grad.b3[j] += s.dp[j]
	}
	for i, v := range s.q2 {
		row := w.w3[i*classes:]
		grow := s.grad.w3[i*classes:]
		var d float64
		for j, dj := range s.dp {
			grow[j] += v * dj
			d += row[j] * dj
		}
		s.dq2[i] = d
	}

	// pool2 routes gradients to the winners; ReLU mask via a2 > 0
	clear(s.da2)
	for i, d := range s.dq2 {
		if j := s.i2[i]; s.a2[j] > 0 {
			s.da2[j] += d
		}
	}
	convBackward(s.q1, p1, c1, w.w2, c2, s.da2, s.grad.w2, s.grad.b2, s.dq1)

	clear(s.da1)
	for i, d := range s.dq1 {
		if d == 0 {
			continue
		}
		if j := s.i1[i]; s.a1[j] > 0 {
			s.da1[j] += d
		}
	}
	convBackward(s.x, size, 1, w.w1, c1, s.da1, s.grad.w1, s.grad.b1, nil)
}

func argmax(v []float64) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// evaluate classifies every image, in parallel, and returns the predictions.
func evaluate(w *params, images [][]byte, workers []*scratch) []int {
	pred := make([]int, len(images))
	var wg sync.WaitGroup
	for wi, s := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := wi; i < len(images); i += len(workers) {
				for j, v := range images[i] {
					s.x[j] = float64(v) / 255
				}
				forward(w, s)
				pred[i] = argmax(s.p)
			}
		}()
	}
	wg.Wait()
	return pred
}

func main() {
	dir := flag.String("dir", "data", "directory with the MNIST idx files (see cmd/fetch)")
	output := flag.String("o", "mnist_model.tflite", "output model file")
	epochs := flag.Int("epochs", 12, "training epochs")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	trImg, err := mnist.LoadImages(filepath.Join(*dir, "train-images-idx3-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	trLbl, err := mnist.LoadLabels(filepath.Join(*dir, "train-labels-idx1-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	teImg, err := mnist.LoadImages(filepath.Join(*dir, "t10k-images-idx3-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	teLbl, err := mnist.LoadLabels(filepath.Join(*dir, "t10k-labels-idx1-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	if len(trImg) != len(trLbl) || len(teImg) != len(teLbl) {
		log.Fatal("image and label counts differ")
	}
	nparams := c1*k*k + c1 + c2*k*k*c1 + c2 + flat*classes + classes
	fmt.Printf("data: %d training and %d test images, %d classes\n", len(trImg), len(teImg), classes)
	fmt.Printf("model: conv(%dx%dx%d) relu, pool, conv(%dx%dx%d) relu, pool, dense(%d->%d) softmax, %d params\n",
		k, k, c1, k, k, c2, flat, classes, nparams)

	w := newParams()
	w.glorot(rand.New(rand.NewSource(*seed)))
	opt := &adam{m: newParams(), v: newParams()}
	grad := newParams()

	nw := min(runtime.NumCPU(), 16)
	workers := make([]*scratch, nw)
	for i := range workers {
		workers[i] = newScratch()
	}
	fmt.Printf("training: batch %d on %d goroutines\n", batch, nw)

	r := rand.New(rand.NewSource(*seed))
	idx := make([]int, len(trImg))
	for i := range idx {
		idx[i] = i
	}
	started := time.Now()
	t := 0
	for epoch := 1; epoch <= *epochs; epoch++ {
		r.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		var loss float64
		for lo := 0; lo < len(idx); lo += batch {
			hi := min(lo+batch, len(idx))
			invN := 1 / float64(hi-lo)
			var wg sync.WaitGroup
			for wi, s := range workers {
				wg.Add(1)
				go func() {
					defer wg.Done()
					s.grad.reset()
					s.loss = 0
					for i := lo + wi; i < hi; i += nw {
						step(w, s, trImg[idx[i]], int(trLbl[idx[i]]), invN)
					}
				}()
			}
			wg.Wait()
			grad.reset()
			for _, s := range workers { // fixed order keeps runs reproducible
				grad.add(s.grad)
				loss += s.loss
			}
			t++
			opt.apply(w, grad, t)
		}
		pred := evaluate(w, teImg, workers)
		ok := 0
		for i, p := range pred {
			if p == int(teLbl[i]) {
				ok++
			}
		}
		fmt.Printf("epoch %d/%d - loss: %.4f - test accuracy: %.2f%%\n",
			epoch, *epochs, loss/float64(len(idx)), float64(ok)*100/float64(len(teImg)))
	}
	fmt.Printf("training took %v\n", time.Since(started).Round(time.Millisecond))

	// per-class accuracy on the official test set
	pred := evaluate(w, teImg, workers)
	var okc, nc [classes]int
	ok := 0
	for i, p := range pred {
		nc[teLbl[i]]++
		if p == int(teLbl[i]) {
			okc[teLbl[i]]++
			ok++
		}
	}
	fmt.Printf("test accuracy: %d/%d (%.2f%%)\n", ok, len(teImg), float64(ok)*100/float64(len(teImg)))
	for i, name := range mnist.Names {
		fmt.Printf("  %s %5.1f%%", name, float64(okc[i])*100/float64(nc[i]))
		if i%5 == 4 {
			fmt.Println()
		}
	}

	if err := os.WriteFile(*output, buildTFLite(w), 0644); err != nil {
		log.Fatal(err)
	}
	fmt.Println("wrote " + *output)
}

// TFLite flatbuffer schema constants (tensorflow/lite/schema/schema.fbs).
const (
	opConv2D         = 3
	opFullyConnected = 9
	opMaxPool2D      = 17
	opReshape        = 22
	opSoftmax        = 25

	optionsConv2D         = 1 // BuiltinOptions union member index
	optionsPool2D         = 5
	optionsFullyConnected = 8
	optionsSoftmax        = 9
	optionsReshape        = 17

	paddingValid   = 1
	activationRelu = 1

	typeInt32 = 2 // TensorType
)

func floatBytes(v []float64) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(x)))
	}
	return b
}

func intBytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(x))
	}
	return b
}

// transposed returns the dense weights as a TFLite fully-connected filter:
// [classes][flat] row-major.
func transposed(w []float64) []float64 {
	t := make([]float64, len(w))
	for i := 0; i < flat; i++ {
		for j := 0; j < classes; j++ {
			t[j*flat+i] = w[i*classes+j]
		}
	}
	return t
}

func fbIntVector(b *flatbuffers.Builder, vals []int32) flatbuffers.UOffsetT {
	b.StartVector(4, len(vals), 4)
	for i := len(vals) - 1; i >= 0; i-- {
		b.PrependInt32(vals[i])
	}
	return b.EndVector(len(vals))
}

func fbOffsetVector(b *flatbuffers.Builder, offs []flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	b.StartVector(4, len(offs), 4)
	for i := len(offs) - 1; i >= 0; i-- {
		b.PrependUOffsetT(offs[i])
	}
	return b.EndVector(len(offs))
}

// fbBuffer builds a Buffer table. TFLite wants tensor data 16-byte aligned.
func fbBuffer(b *flatbuffers.Builder, data []byte) flatbuffers.UOffsetT {
	var off flatbuffers.UOffsetT
	if len(data) > 0 {
		b.Prep(16, len(data))
		off = b.CreateByteVector(data)
	}
	b.StartObject(1)
	if len(data) > 0 {
		b.PrependUOffsetTSlot(0, off, 0)
	}
	return b.EndObject()
}

// fbTensor builds a Tensor table. ttype 0 is FLOAT32, the schema default.
func fbTensor(b *flatbuffers.Builder, name string, shape []int32, ttype byte, buffer int32) flatbuffers.UOffsetT {
	nameOff := b.CreateString(name)
	shapeOff := fbIntVector(b, shape)
	b.StartObject(4)
	b.PrependUOffsetTSlot(0, shapeOff, 0)
	b.PrependByteSlot(1, ttype, 0)
	b.PrependUint32Slot(2, uint32(buffer), 0)
	b.PrependUOffsetTSlot(3, nameOff, 0)
	return b.EndObject()
}

func fbOperatorCode(b *flatbuffers.Builder, code int32) flatbuffers.UOffsetT {
	b.StartObject(4)
	deprecated := code
	if deprecated > 127 {
		deprecated = 127
	}
	b.PrependInt8Slot(0, int8(deprecated), 0) // deprecated_builtin_code
	b.PrependInt32Slot(3, code, 0)            // builtin_code
	return b.EndObject()
}

func fbOperator(b *flatbuffers.Builder, opcodeIndex uint32, inputs, outputs []int32, optionsType byte, options flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	inOff := fbIntVector(b, inputs)
	outOff := fbIntVector(b, outputs)
	b.StartObject(5)
	b.PrependUint32Slot(0, opcodeIndex, 0)
	b.PrependUOffsetTSlot(1, inOff, 0)
	b.PrependUOffsetTSlot(2, outOff, 0)
	if optionsType != 0 {
		b.PrependByteSlot(3, optionsType, 0)
		b.PrependUOffsetTSlot(4, options, 0)
	}
	return b.EndObject()
}

func buildTFLite(w *params) []byte {
	b := flatbuffers.NewBuilder(64 * 1024)

	buffers := []flatbuffers.UOffsetT{
		fbBuffer(b, nil),              // buffer 0 is the empty sentinel
		fbBuffer(b, floatBytes(w.w1)), // conv weights are already [out][k][k][in]
		fbBuffer(b, floatBytes(w.b1)),
		fbBuffer(b, floatBytes(w.w2)),
		fbBuffer(b, floatBytes(w.b2)),
		fbBuffer(b, intBytes([]int32{1, flat})),
		fbBuffer(b, floatBytes(transposed(w.w3))),
		fbBuffer(b, floatBytes(w.b3)),
	}

	tensors := []flatbuffers.UOffsetT{
		fbTensor(b, "input", []int32{1, size, size, 1}, 0, 0),
		fbTensor(b, "conv1/kernel", []int32{c1, k, k, 1}, 0, 1),
		fbTensor(b, "conv1/bias", []int32{c1}, 0, 2),
		fbTensor(b, "conv1/Relu", []int32{1, h1, h1, c1}, 0, 0),
		fbTensor(b, "pool1", []int32{1, p1, p1, c1}, 0, 0),
		fbTensor(b, "conv2/kernel", []int32{c2, k, k, c1}, 0, 3),
		fbTensor(b, "conv2/bias", []int32{c2}, 0, 4),
		fbTensor(b, "conv2/Relu", []int32{1, h2, h2, c2}, 0, 0),
		fbTensor(b, "pool2", []int32{1, p2, p2, c2}, 0, 0),
		fbTensor(b, "flatten/shape", []int32{2}, typeInt32, 5),
		fbTensor(b, "flatten", []int32{1, flat}, 0, 0),
		fbTensor(b, "dense/kernel", []int32{int32(classes), flat}, 0, 6),
		fbTensor(b, "dense/bias", []int32{int32(classes)}, 0, 7),
		fbTensor(b, "dense/BiasAdd", []int32{1, int32(classes)}, 0, 0),
		fbTensor(b, "output", []int32{1, int32(classes)}, 0, 0),
	}

	opcodes := []flatbuffers.UOffsetT{
		fbOperatorCode(b, opConv2D),
		fbOperatorCode(b, opMaxPool2D),
		fbOperatorCode(b, opReshape),
		fbOperatorCode(b, opFullyConnected),
		fbOperatorCode(b, opSoftmax),
	}

	// Conv2DOptions: VALID padding, stride 1, fused ReLU
	convOpts := func() flatbuffers.UOffsetT {
		b.StartObject(6)
		b.PrependByteSlot(0, paddingValid, 0)
		b.PrependInt32Slot(1, 1, 0) // stride_w
		b.PrependInt32Slot(2, 1, 0) // stride_h
		b.PrependByteSlot(3, activationRelu, 0)
		return b.EndObject()
	}
	conv1Opts := convOpts()
	conv2Opts := convOpts()
	// Pool2DOptions: VALID padding, 2x2 window, stride 2
	poolOpts := func() flatbuffers.UOffsetT {
		b.StartObject(6)
		b.PrependByteSlot(0, paddingValid, 0)
		b.PrependInt32Slot(1, 2, 0) // stride_w
		b.PrependInt32Slot(2, 2, 0) // stride_h
		b.PrependInt32Slot(3, 2, 0) // filter_width
		b.PrependInt32Slot(4, 2, 0) // filter_height
		return b.EndObject()
	}
	pool1Opts := poolOpts()
	pool2Opts := poolOpts()
	// ReshapeOptions: new_shape [1, flat]
	newShape := fbIntVector(b, []int32{1, flat})
	b.StartObject(1)
	b.PrependUOffsetTSlot(0, newShape, 0)
	reshapeOpts := b.EndObject()
	// FullyConnectedOptions: all fields default
	b.StartObject(4)
	fcOpts := b.EndObject()
	// SoftmaxOptions: beta = 1.0
	b.StartObject(1)
	b.PrependFloat32Slot(0, 1.0, 0.0)
	smOpts := b.EndObject()

	operators := []flatbuffers.UOffsetT{
		fbOperator(b, 0, []int32{0, 1, 2}, []int32{3}, optionsConv2D, conv1Opts),
		fbOperator(b, 1, []int32{3}, []int32{4}, optionsPool2D, pool1Opts),
		fbOperator(b, 0, []int32{4, 5, 6}, []int32{7}, optionsConv2D, conv2Opts),
		fbOperator(b, 1, []int32{7}, []int32{8}, optionsPool2D, pool2Opts),
		fbOperator(b, 2, []int32{8, 9}, []int32{10}, optionsReshape, reshapeOpts),
		fbOperator(b, 3, []int32{10, 11, 12}, []int32{13}, optionsFullyConnected, fcOpts),
		fbOperator(b, 4, []int32{13}, []int32{14}, optionsSoftmax, smOpts),
	}

	subgraphName := b.CreateString("main")
	tensorsOff := fbOffsetVector(b, tensors)
	inputsOff := fbIntVector(b, []int32{0})
	outputsOff := fbIntVector(b, []int32{14})
	operatorsOff := fbOffsetVector(b, operators)
	b.StartObject(5)
	b.PrependUOffsetTSlot(0, tensorsOff, 0)
	b.PrependUOffsetTSlot(1, inputsOff, 0)
	b.PrependUOffsetTSlot(2, outputsOff, 0)
	b.PrependUOffsetTSlot(3, operatorsOff, 0)
	b.PrependUOffsetTSlot(4, subgraphName, 0)
	subgraph := b.EndObject()

	description := b.CreateString("MNIST digit classifier, trained in pure Go.")
	opcodesOff := fbOffsetVector(b, opcodes)
	subgraphsOff := fbOffsetVector(b, []flatbuffers.UOffsetT{subgraph})
	buffersOff := fbOffsetVector(b, buffers)
	b.StartObject(5)
	b.PrependUint32Slot(0, 3, 0) // schema version
	b.PrependUOffsetTSlot(1, opcodesOff, 0)
	b.PrependUOffsetTSlot(2, subgraphsOff, 0)
	b.PrependUOffsetTSlot(3, description, 0)
	b.PrependUOffsetTSlot(4, buffersOff, 0)
	model := b.EndObject()

	b.FinishWithFileIdentifier(model, []byte("TFL3"))
	return b.FinishedBytes()
}
