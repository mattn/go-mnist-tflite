// Command go-mnist-tflite reads handwritten digits with the trained
// convolutional TensorFlow Lite model.
//
// With no arguments it draws a few random images from the MNIST test set in
// the terminal, classifies them, and compares each answer with the dataset's
// label. -eval scores the whole test set through TFLite, which doubles as
// proof that the hand-built CONV_2D/MAX_POOL_2D flatbuffer computes exactly
// what the trainer trained.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand"
	"path/filepath"
	"strings"
	"time"

	"github.com/mattn/go-tflite"

	"github.com/mattn/go-mnist-tflite/mnist"
	"github.com/mattn/go-mnist-tflite/xnnpack"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// render draws a 28x28 grayscale image as 14 terminal lines, two pixel rows
// per line of ▀ half blocks on the 256-color grayscale ramp.
func render(img []byte) {
	const size = mnist.Size
	shade := func(v byte) int { return 232 + int(v)*23/255 }
	var sb strings.Builder
	for y := 0; y < size; y += 2 {
		for x := 0; x < size; x++ {
			fmt.Fprintf(&sb, "\x1b[38;5;%d;48;5;%dm▀", shade(img[y*size+x]), shade(img[(y+1)*size+x]))
		}
		sb.WriteString("\x1b[0m\n")
	}
	fmt.Print(sb.String())
}

func main() {
	modelPath := flag.String("model", "mnist_model.tflite", "path to model file")
	dir := flag.String("dir", "data", "directory with the MNIST idx files (see cmd/fetch)")
	n := flag.Int("n", 3, "how many random test images to classify")
	eval := flag.Bool("eval", false, "classify the whole test set and report accuracy")
	flag.Parse()

	images, err := mnist.LoadImages(filepath.Join(*dir, "t10k-images-idx3-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}
	labels, err := mnist.LoadLabels(filepath.Join(*dir, "t10k-labels-idx1-ubyte.gz"))
	if err != nil {
		log.Fatal(err)
	}

	model := tflite.NewModelFromFile(*modelPath)
	if model == nil {
		log.Fatal("cannot load model")
	}
	defer model.Delete()

	options := tflite.NewInterpreterOptions()
	defer options.Delete()
	if d := xnnpack.New(); d != nil {
		defer d.Delete()
		options.AddDelegate(d)
	}

	interpreter := tflite.NewInterpreter(model, options)
	if interpreter == nil {
		log.Fatal("cannot create interpreter")
	}
	defer interpreter.Delete()

	if interpreter.AllocateTensors() != tflite.OK {
		log.Fatal("cannot allocate tensors")
	}

	x := make([]float32, mnist.Size*mnist.Size)
	classify := func(img []byte) []float32 {
		for i, v := range img {
			x[i] = float32(v) / 255
		}
		interpreter.GetInputTensor(0).CopyFromBuffer(&x[0])
		if interpreter.Invoke() != tflite.OK {
			log.Fatal("cannot invoke interpreter")
		}
		return interpreter.GetOutputTensor(0).Float32s()
	}

	if *eval {
		started := time.Now()
		ok := 0
		for i, img := range images {
			if argmax(classify(img)) == int(labels[i]) {
				ok++
			}
		}
		fmt.Printf("test accuracy: %d/%d (%.2f%%, %v)\n", ok, len(images),
			float64(ok)*100/float64(len(images)), time.Since(started).Round(time.Millisecond))
		return
	}

	r := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < *n; i++ {
		j := r.Intn(len(images))
		render(images[j])
		p := classify(images[j])
		got := argmax(p)
		verdict := "ok"
		if got != int(labels[j]) {
			verdict = fmt.Sprintf("NG: dataset says %s", mnist.Names[labels[j]])
		}
		fmt.Printf("read as %s (%.1f%%) %s\n\n", mnist.Names[got], p[got]*100, verdict)
	}
}
