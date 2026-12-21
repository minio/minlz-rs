package main

import (
	"archive/zip"
	"bytes"
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/minio/minlz"
)

// optSets are the option sets of Go's TestEncodeOpt, as mz -enc.opts takes them.
var optSets = []string{
	"noov=1", "noov=2", "noov=3", "split=1", "split=2", "maxlen=1", "maxlen=3", "split=1,maxlen=3",
	"ent=1", "ent=3", "ent=6", "opcost=4", "near", "shape", "backref=3", "minmatch=1", "minmatch=4", "nodelta",
	"bigchunks", "smallchunks", "lits", "noov=2,split=2,ent=2", "noov=3,split=1,maxlen=3", "near,backref=3,minmatch=3",
	"near,minmatch=1",
}

// optLevels are the SIMD levels, as Go's int levels.
var optLevels = []int{4, 5, 6, 7, 9, 260, 261, 262}

// optInputs are the inputs of every set and level: many short phrases, with near matches, and text.
var optInputs = []string{"textlike-8192", "sawyer-2048"}

// optExtra are inputs of the sets with a key whose effect the other inputs hardly show: matches beyond 64 KiB, which
// backref=3 cuts; text whose tables shape at every level; text and zeros on which the entropy limits of steps 3 and 6
// differ, together at every level; runs whose long matches maxlen=1 cuts at every level; and runs that Smallest and
// Ultra code with delta literals.
var optExtra = map[string][]string{"backref": {"sawyer-73728"}, "shape": {"sawyer-16384"},
	"ent": {"sawyer-16384", "zeros-65536"}, "maxlen": {"period33-4096"}, "nodelta": {"period2-65536"}}

// optDictInput takes every set and level with each dictionary.
const optDictInput = "textlike-2048"

// optChunkInput has more operations than a chunk of 32768, as a chunk takes without the chunk options.
const optChunkInput = "sparse-786432"

// optPinned are blocks of sets at levels whose code the blocks above leave unpinned, on inputs where Go's choices show
// it: LevelUltraSIMD's prices of the operations that maxlen splits, also with an op cost; the spill of big chunks with
// the no-overlap budget; and LevelSmallestSIMD's prices of the literal runs and long matches that maxlen splits.
var optPinned = []struct {
	opts   string
	input  string
	levels []int
}{
	{"maxlen=1", "sawyer-65536", []int{9}},
	{"maxlen=3", "sawyer-65536", []int{9}},
	{"maxlen=3,opcost=2", "sawyer-65536", []int{9}},
	{"maxlen=3,opcost=2", "sparse-65536", []int{9}},
	{"bigchunks,noov=1", "sparse-524288", []int{4, 5, 6}},
	{"opcost=4,maxlen=3", "dna-36864", []int{7}},
	{"opcost=4,maxlen=3", "dna-81920", []int{7}},
	{"maxlen=3", "sparse-200000", []int{7}},
}

const optManifestHeader = `# SIMD blocks of the Go encoder with encoder options, written by _helpers/simdgo built with -tags noasm against a
# clean git archive of Go 511a7b2:
#   simdgo-noasm optfixtures -text ../../testdata/Mark.Twain-Tom.Sawyer.txt ../../crates/minlz/tests/fixtures/simd_opts.zip
# Inputs are regenerated from their names, as those of simd.zip (crates/minlz/tests/simd_fixtures.rs).
# opts are mz -enc.opts keys, comma separated (Go cmd/mz/tune.go encOptKeys, the Rust mz --enc.opts).
# dict <name> <file>                                      dicts/<name>.mzd, a dictionary: plain, NewDict of the first
#                                                         8 KiB of the text with repeat position 1; phrases, built for
#                                                         LevelBalancedSIMD with a phrase book for every level
# block <input> <level> <opts> <dict> <encsize> <file>    EncodeOpt of the input at Go's int level with the options, or
#                                                         with a dict (not -) its Encode; in <input>.L<level>.<opts>.mzb,
#                                                         under <dict>/ with a dict. Lines of the same block bytes
#                                                         name one file, that of the first.
`

// optFixtures writes a zip of the blocks of the option sets and the manifest to path, checking that each decodes.
func optFixtures(path string, text []byte) error {
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	add := func(name string, b []byte) error {
		w, err := z.Create(name)
		if err == nil {
			_, err = w.Write(b)
		}
		return err
	}
	m := []byte(optManifestHeader)
	dicts := map[string]*minlz.Dict{}
	fileOf := map[string]string{}
	plain, err := minlz.NewDict(text[:8<<10], 1)
	if err != nil {
		return err
	}
	samples, err := input("textlike-65536", text)
	if err != nil {
		return err
	}
	var parts [][]byte
	for p := samples; len(p) > 0; p = p[min(len(p), 1024):] {
		parts = append(parts, p[:min(len(p), 1024)])
	}
	builds, err := minlz.BuildDicts(parts, []int{minlz.LevelBalancedSIMD}, minlz.DictBuildContentSize(8<<10),
		minlz.DictBuildPhrasesAnyLevel(true))
	if err != nil {
		return err
	}
	if builds[0].Dict.Info().PhraseEntries <= 0 {
		return fmt.Errorf("dictionary phrases: no phrase book")
	}
	for _, d := range []struct {
		name string
		d    *minlz.Dict
	}{{"plain", plain}, {"phrases", builds[0].Dict}} {
		dicts[d.name] = d.d
		file := "dicts/" + d.name + ".mzd"
		m = fmt.Appendf(m, "dict %s %s\n", d.name, file)
		if err := add(file, d.d.Bytes()); err != nil {
			return err
		}
	}
	block := func(name string, level int, opts, dict string) error {
		src, err := input(name, text)
		if err != nil {
			return err
		}
		o := encodeOpts(opts)
		var enc, dec []byte
		file := fmt.Sprintf("%s.L%d.%s.mzb", name, level, opts)
		if d := dicts[dict]; d != nil {
			file = dict + "/" + file
			if enc, err = d.Encode(nil, src, level, o...); err == nil {
				dec, err = d.Decode(nil, enc)
			}
		} else if enc, err = minlz.EncodeOpt(nil, src, level, o...); err == nil {
			dec, err = minlz.Decode(nil, enc)
		}
		if err != nil || !bytes.Equal(dec, src) {
			return fmt.Errorf("%s: does not decode: %v", file, err)
		}
		if f, ok := fileOf[string(enc)]; ok {
			file = f
		} else {
			fileOf[string(enc)] = file
			if err := add(file, enc); err != nil {
				return err
			}
		}
		m = fmt.Appendf(m, "block %s %d %s %s %d %s\n", name, level, opts, dict, len(enc), file)
		return nil
	}
	for _, opts := range optSets {
		for _, level := range optLevels {
			inputs := optInputs
			for kv := range strings.SplitSeq(opts, ",") {
				k, _, _ := strings.Cut(kv, "=")
				for _, in := range optExtra[k] {
					if !slices.Contains(inputs, in) {
						inputs = append(inputs[:len(inputs):len(inputs)], in)
					}
				}
			}
			for _, name := range inputs {
				if err := block(name, level, opts, "-"); err != nil {
					return err
				}
			}
			for _, dict := range []string{"plain", "phrases"} {
				if err := block(optDictInput, level, opts, dict); err != nil {
					return err
				}
			}
		}
	}
	for _, opts := range []string{"bigchunks", "smallchunks"} {
		for _, level := range []int{4, 6, 7, 262} {
			if err := block(optChunkInput, level, opts, "-"); err != nil {
				return err
			}
		}
	}
	for _, p := range optPinned {
		for _, level := range p.levels {
			if err := block(p.input, level, p.opts, "-"); err != nil {
				return err
			}
		}
	}
	if err := add("manifest.txt", m); err != nil {
		return err
	}
	if err := z.Close(); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}
