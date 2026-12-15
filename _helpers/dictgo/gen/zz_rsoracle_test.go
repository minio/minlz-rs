//go:build ignore

package minlz

import (
	"fmt"
	"testing"
)

// TestRSOracle prints vectors for the Rust port of the 0x41 index.
func TestRSOracle(t *testing.T) {
	ss := []StreamInfo{
		testStreamInfo(0, "\x86\x01", 0x0123456789abcdef, 50),
		testStreamInfo(200, "\x46", 0, 0),
		testStreamInfo(900, "\xf6\x01", 1<<64-1, 0),
	}
	b := testIndexBytes(-1, ss, 0, 61, 210, 500, 923)
	fmt.Printf("ss %x\n", b)
	var ix Index
	if _, err := ix.Load(b); err != nil {
		t.Fatal(err)
	}
	fmt.Printf("%s\n", ix.JSON())
	fmt.Printf("slim %x\n", RemoveIndexHeaders(b))
	e := testIndexBytes(-1, nil)
	fmt.Printf("empty41 %x\n", e)
	fmt.Printf("slim-empty41 %x\n", RemoveIndexHeaders(e))
}
