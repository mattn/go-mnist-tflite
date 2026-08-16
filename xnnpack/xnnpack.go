// Package xnnpack enables the XNNPACK delegate through the symbols that
// libtensorflowlite_c.so itself exports, so no separate libXNNPACK /
// libtensorflowlite-delegate_xnnpack install is needed (which is what the
// go-tflite delegates/xnnpack package would link against).
package xnnpack

/*
#cgo LDFLAGS: -ltensorflowlite_c
typedef struct TfLiteDelegate TfLiteDelegate;
extern TfLiteDelegate* TfLiteXNNPackDelegateCreate(const void* options);
extern void TfLiteXNNPackDelegateDelete(TfLiteDelegate* delegate);
*/
import "C"
import "unsafe"

type Delegate struct {
	d *C.TfLiteDelegate
}

// New creates an XNNPACK delegate with the library's default options. The
// options struct layout differs between TensorFlow versions, so passing NULL
// is the only choice that is safe against every libtensorflowlite_c build.
func New() *Delegate {
	d := C.TfLiteXNNPackDelegateCreate(nil)
	if d == nil {
		return nil
	}
	return &Delegate{d: d}
}

func (d *Delegate) Delete() {
	C.TfLiteXNNPackDelegateDelete(d.d)
}

func (d *Delegate) Ptr() unsafe.Pointer {
	return unsafe.Pointer(d.d)
}
