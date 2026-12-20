// Command dictgo runs the Go MinLZ dictionary code for the Rust port's cross checks, and writes its dictionary fixtures.
// Build it twice: `go build` and `go build -tags noasm -o dictgo-noasm.exe`. The Rust encoders follow the Go noasm path.
//
//	dictgo new [-repeat N] CONTENT OUT                  minlz.NewDict (N < 0: no repeat position)
//	dictgo info DICT                                    minlz.ParseDict: prints the ID and the info, or the error
//	dictgo enc -dict DICT -level N [-opts KEYS] IN OUT  Dict.Encode at Go's int level N, with the options KEYS of
//	                                                    mz -enc.opts
//	dictgo dec -dict DICT IN OUT                        Dict.Decode
//	dictgo build -levels L,L [BUILD OPTIONS] OUTDIR SAMPLE...
//	                                                    minlz.BuildDicts, one <OUTDIR>/L<level>.mzd per level
//	dictgo buildstream -levels L,L -bs N [BUILD OPTIONS] OUTDIR FILE
//	                                                    minlz.BuildStreamDicts
//	dictgo fixtures [-text FILE] ZIP
//	dictgo strip DICT OUT                               DICT without its phrase book and comment (a new ID)
//
// BUILD OPTIONS: -size N -effort N -concurrency N -memory N -phrases N -tables N -share F -phrasesize N -anylevel -whole
// (each unset or 0 for the default, -phrases and -tables -1). With -pack, each SAMPLE file of build holds samples, each a uvarint of its size and
// its bytes, which avoids command lines too long for many samples. Both print per level a line
// "L<level> <id> <n> bytes, ..." and a line "fields <level> <id> <n> <the DictBuild fields from Without to TestBytes>".
//
// See _DICT_PORT.md and crates/minlz/tests/dict_fixtures.rs.
package main

import (
	"encoding/binary"
	"errors"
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
	memory := fs.Int64("memory", 0, "build memory, 0 for the default")
	phrases := fs.Int("phrases", -1, "most phrase book entries, -1 for the default")
	tables := fs.Int("tables", -1, "most dictionary tables, -1 for the default")
	pack := fs.Bool("pack", false, "build: each SAMPLE file holds samples, each a uvarint size and its bytes")
	share := fs.Float64("share", 0, "least share of phrase uses, 0 for none")
	phraseSize := fs.Int("phrasesize", 0, "most bytes of a phrase book, 0 for no limit")
	anyLevel := fs.Bool("anylevel", false, "phrase books usable at every level")
	whole := fs.Bool("whole", false, "fit the dictionaries to the whole input")
	text := fs.String("text", "testdata/Mark.Twain-Tom.Sawyer.txt", "Tom Sawyer text, for fixtures")
	encOpts := fs.String("opts", "", "encoder options, as mz -enc.opts takes them: split=1,near")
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
	if *memory > 0 {
		opts = append(opts, minlz.DictBuildMemory(*memory))
	}
	if *phrases >= 0 {
		opts = append(opts, minlz.DictBuildPhrases(*phrases))
	}
	if *tables >= 0 {
		opts = append(opts, minlz.DictBuildTables(*tables))
	}
	if *share > 0 {
		opts = append(opts, minlz.DictBuildPhraseMinShare(*share))
	}
	if *phraseSize > 0 {
		opts = append(opts, minlz.DictBuildPhraseMaxSize(*phraseSize))
	}
	if *anyLevel {
		opts = append(opts, minlz.DictBuildPhrasesAnyLevel(true))
	}
	if *whole {
		opts = append(opts, minlz.DictBuildWholeInput(true))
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
		out, err := readDict(*dict).Encode(nil, in, *level, encodeOpts(*encOpts)...)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case cmd == "dec" && n == 2:
		in, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := readDict(*dict).Decode(nil, in)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
	case cmd == "build" && n >= 2:
		var samples [][]byte
		for _, f := range fs.Args()[1:] {
			b, err := os.ReadFile(f)
			check(err)
			for *pack && len(b) > 0 {
				v, n := binary.Uvarint(b)
				if n <= 0 || v > uint64(len(b)-n) {
					check(fmt.Errorf("%s: bad sample pack", f))
				}
				samples, b = append(samples, b[n:n+int(v)]), b[n+int(v):]
			}
			if !*pack {
				samples = append(samples, b)
			}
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
	case cmd == "strip" && n == 2:
		b, err := os.ReadFile(fs.Arg(0))
		check(err)
		out, err := stripPhrases(b)
		check(err)
		_, err = minlz.ParseDict(out)
		check(err)
		check(os.WriteFile(fs.Arg(1), out, 0o644))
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
		fmt.Printf("fields %d %016x %d %d %d %d %d %d %d %d %d %d %d %d\n", b.Level, b.Dict.ID(), len(b.Dict.Bytes()),
			b.Without, b.Content, b.Phrases, b.Size, b.StoredContent, b.StoredPhrases, b.StoredTables,
			b.TrainSamples, b.TestSamples, b.TrainBytes, b.TestBytes)
	}
}

// stripPhrases returns the dictionary b (SPEC_DICT.md 1) without its phrase book and comment, with the ID of that.
// The Rust tests compare blocks of type 2 that select dictionary tables with it: with a phrase book, the SIMD levels
// take entries.
func stripPhrases(b []byte) ([]byte, error) {
	const (
		flagRepeat, flagTables, flagPhrases, flagComment = 1, 2, 4, 8
	)
	if len(b) < 10 {
		return nil, errors.New("too short")
	}
	flags, rest := b[8], b[9:]
	section := func() ([]byte, error) {
		v, n := binary.Uvarint(rest)
		if n <= 0 || v > uint64(len(rest)-n) {
			return nil, errors.New("bad section")
		}
		sec := rest[:n+int(v)]
		rest = rest[n+int(v):]
		return sec, nil
	}
	out := []byte{flags &^ (flagPhrases | flagComment)}
	if flags&flagComment != 0 {
		if _, err := section(); err != nil {
			return nil, err
		}
	}
	if flags&flagRepeat != 0 {
		_, n := binary.Uvarint(rest)
		if n <= 0 {
			return nil, errors.New("bad repeat")
		}
		out, rest = append(out, rest[:n]...), rest[n:]
	}
	if flags&flagTables != 0 {
		sec, err := section()
		if err != nil {
			return nil, err
		}
		out = append(out, sec...)
	}
	if flags&flagPhrases != 0 {
		if _, err := section(); err != nil {
			return nil, err
		}
	}
	out = append(out, rest...)
	return append(binary.LittleEndian.AppendUint64(nil, xxh3Hash(out)), out...), nil
}
