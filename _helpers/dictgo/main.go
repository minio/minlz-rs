// Command dictgo runs the Go MinLZ dictionary code for the Rust port's cross checks, and writes its dictionary fixtures.
// Build it twice: `go build` and `go build -tags noasm -o dictgo-noasm.exe`. The Rust encoders follow the Go noasm path.
//
//	dictgo new [-repeat N] CONTENT OUT                  minlz.NewDict (N < 0: no repeat position)
//	dictgo info DICT                                    minlz.ParseDict: prints the ID and the info, or the error
//	dictgo enc -dict DICT -level N IN OUT               Dict.Encode at Go's int level N
//	dictgo dec -dict DICT IN OUT                        Dict.Decode
//	dictgo build -levels L,L [-size N] [-effort N] [-concurrency N] OUTDIR SAMPLE...
//	                                                    minlz.BuildDicts, one <OUTDIR>/L<level>.mzd per level
//	dictgo buildstream -levels L,L -bs N [-size N] [-effort N] [-concurrency N] OUTDIR FILE
//	                                                    minlz.BuildStreamDicts
//	dictgo fixtures [-text FILE] ZIP
//
// See _DICT_PORT.md and crates/minlz/tests/dict_fixtures.rs.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/minio/minlz"
)

func usage() {
	fmt.Fprintln(os.Stderr, "usage: dictgo new|info|enc|dec|build|buildstream|fixtures ..., see the source")
	os.Exit(2)
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "dictgo:", err)
		os.Exit(1)
	}
}

func readDict(path string) *minlz.Dict {
	b, err := os.ReadFile(path)
	check(err)
	d, err := minlz.ParseDict(b)
	check(err)
	return d
}

func levels(s string) (ls []int) {
	for _, f := range strings.Split(s, ",") {
		l, err := strconv.Atoi(f)
		check(err)
		ls = append(ls, l)
	}
	return ls
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	level := fs.Int("level", minlz.LevelBalanced, "Go level")
	dict := fs.String("dict", "", "dictionary file")
	repeat := fs.Int("repeat", -1, "repeat position, < 0 for none")
	lvls := fs.String("levels", "2", "comma separated Go levels")
	size := fs.Int("size", 0, "content size, 0 for the default")
	effort := fs.Int("effort", 0, "build effort, 0 for the default")
	conc := fs.Int("concurrency", 0, "build concurrency, 0 for the default")
	bs := fs.Int("bs", 1<<20, "stream block size")
	text := fs.String("text", "testdata/Mark.Twain-Tom.Sawyer.txt", "Tom Sawyer text, for fixtures")
	check(fs.Parse(os.Args[2:]))
	var opts []minlz.DictBuildOption
	if *size > 0 {
		opts = append(opts, minlz.DictBuildContentSize(*size))
	}
	if *effort > 0 {
		opts = append(opts, minlz.DictBuildEffort(*effort))
	}
	if *conc > 0 {
		opts = append(opts, minlz.DictBuildConcurrency(*conc))
	}
	switch cmd, n := os.Args[1], fs.NArg(); {
	case cmd == "new" && n == 2:
		c, err := os.ReadFile(fs.Arg(0))
		check(err)
		d, err := minlz.NewDict(c, *repeat)
		check(err)
		check(os.WriteFile(fs.Arg(1), d.Bytes(), 0o644))
	case cmd == "info" && n == 1:
		d := readDict(fs.Arg(0))
		fmt.Printf("%016x %+v %q\n", d.ID(), d.Info(), d.Comment())
	case cmd == "enc" && n == 2:
		in, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := readDict(*dict).Encode(nil, in, *level)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case cmd == "dec" && n == 2:
		in, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := readDict(*dict).Decode(nil, in)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case cmd == "build" && n >= 3:
		var samples [][]byte
		for _, f := range fs.Args()[1:] {
			b, err := os.ReadFile(f)
			check(err)
			samples = append(samples, b)
		}
		builds, err := minlz.BuildDicts(samples, levels(*lvls), opts...)
		check(err)
		writeBuilds(fs.Arg(0), builds)
	case cmd == "buildstream" && n == 2:
		f, err := os.Open(fs.Arg(1))
		check(err)
		st, err := f.Stat()
		check(err)
		builds, err := minlz.BuildStreamDicts(f, st.Size(), *bs, levels(*lvls), opts...)
		check(err)
		writeBuilds(fs.Arg(0), builds)
	case cmd == "fixtures" && n == 1:
		t, err := os.ReadFile(*text)
		check(err)
		check(fixtures(fs.Arg(0), t))
	default:
		usage()
	}
}

func writeBuilds(dir string, builds []minlz.DictBuild) {
	check(os.MkdirAll(dir, 0o755))
	for _, b := range builds {
		check(os.WriteFile(filepath.Join(dir, fmt.Sprintf("L%d.mzd", b.Level)), b.Dict.Bytes(), 0o644))
		fmt.Printf("L%d %016x %d bytes, test samples %d -> %d\n", b.Level, b.Dict.ID(), len(b.Dict.Bytes()), b.Without, b.Size)
	}
}
