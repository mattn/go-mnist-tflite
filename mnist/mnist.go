// Package mnist holds what the trainer and the classifier share: the ten
// digit classes and the loader for the idx files that MNIST is distributed
// as.
package mnist

import (
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"strings"
)

// Size is the width and height of one image.
const Size = 28

// Names are the ten digit classes.
var Names = [10]string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}

// open reads a possibly gzipped file fully.
func open(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var r io.Reader = f
	if strings.HasSuffix(path, ".gz") {
		gz, err := gzip.NewReader(f)
		if err != nil {
			return nil, err
		}
		defer gz.Close()
		r = gz
	}
	return io.ReadAll(r)
}

// LoadImages reads an idx3-ubyte image file: each image is Size*Size bytes,
// row-major, 0 = background, 255 = full ink.
func LoadImages(path string) ([][]byte, error) {
	b, err := open(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 16 || binary.BigEndian.Uint32(b) != 0x803 {
		return nil, fmt.Errorf("%s: not an idx3-ubyte file", path)
	}
	n := int(binary.BigEndian.Uint32(b[4:]))
	rows := int(binary.BigEndian.Uint32(b[8:]))
	cols := int(binary.BigEndian.Uint32(b[12:]))
	if rows != Size || cols != Size {
		return nil, fmt.Errorf("%s: want %dx%d images, got %dx%d", path, Size, Size, rows, cols)
	}
	if len(b) != 16+n*Size*Size {
		return nil, fmt.Errorf("%s: truncated", path)
	}
	images := make([][]byte, n)
	for i := range images {
		images[i] = b[16+i*Size*Size : 16+(i+1)*Size*Size]
	}
	return images, nil
}

// LoadLabels reads an idx1-ubyte label file.
func LoadLabels(path string) ([]byte, error) {
	b, err := open(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 8 || binary.BigEndian.Uint32(b) != 0x801 {
		return nil, fmt.Errorf("%s: not an idx1-ubyte file", path)
	}
	n := int(binary.BigEndian.Uint32(b[4:]))
	if len(b) != 8+n {
		return nil, fmt.Errorf("%s: truncated", path)
	}
	for i, label := range b[8:] {
		if int(label) >= len(Names) {
			return nil, fmt.Errorf("%s: image %d has class %d", path, i, label)
		}
	}
	return b[8:], nil
}
