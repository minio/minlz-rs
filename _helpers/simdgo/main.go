// Command simdgo runs the Go MinLZ block codec for the Rust port's cross checks, and writes its SIMD fixtures.
//
//	simdgo enc -level N [-opts KEYS] IN OUT    minlz.EncodeOpt at Go's int level N (-1 to 3 and 8 classic, 4-7 and 9 SIMD,
//	                                           260-262 = SIMD|LevelSIMDDelta), with the options KEYS of mz -enc.opts
//	simdgo dec IN OUT                          minlz.Decode
//	simdgo fixtures [-text FILE] ZIP           simd.zip
//	simdgo optfixtures [-text FILE] ZIP        simd_opts.zip, the blocks of encoder options (optfixtures.go)
//
// See _SIMD_PORT.md and crates/minlz/tests/simd_fixtures.rs.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/minio/minlz"
)

func usage() {
	fmt.Fprintln(os.Stderr, "usage: simdgo enc -level N [-opts KEYS] IN OUT (N: -1 to 9, 260-262) | dec IN OUT | fixtures|optfixtures [-text FILE] ZIP")
	os.Exit(2)
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "simdgo:", err)
		os.Exit(1)
	}
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	level := fs.Int("level", minlz.LevelBalancedSIMD, "Go level")
	text := fs.String("text", "testdata/Mark.Twain-Tom.Sawyer.txt", "Tom Sawyer text, for fixtures")
	opts := fs.String("opts", "", "encoder options, as mz -enc.opts takes them: split=1,near")
	check(fs.Parse(os.Args[2:]))
	switch {
	case os.Args[1] == "enc" && fs.NArg() == 2:
		in, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := minlz.EncodeOpt(nil, in, *level, encodeOpts(*opts)...)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case os.Args[1] == "dec" && fs.NArg() == 2:
		in, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := minlz.Decode(nil, in)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case os.Args[1] == "fixtures" && fs.NArg() == 1:
		t, err := os.ReadFile(*text)
		check(err)
		check(fixtures(fs.Arg(0), t))
	case os.Args[1] == "optfixtures" && fs.NArg() == 1:
		t, err := os.ReadFile(*text)
		check(err)
		check(optFixtures(fs.Arg(0), t))
	default:
		usage()
	}
}
