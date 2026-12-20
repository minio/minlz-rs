package main

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/minio/minlz"
)

// fixtureLevels are Go's int levels: classic, SIMD, and SIMD with delta literals (LevelSIMDDelta = 256).
var fixtureLevels = []int{-1, 1, 2, 3, 8, 4, 5, 6, 7, 9, 260, 261, 262}

// dict.zip is written by this helper built with -tags noasm against a clean git archive of Go 511a7b2 (older commits
// lack its encoder and build options) with Go 1.27, whose deflate writes other bytes than Go 1.26's.
const manifestHeader = `# Dictionary fixtures of the Go implementation (github.com/minio/minlz), written by _helpers/dictgo:
#   cd _helpers/dictgo && go build -tags noasm -o dictgo-noasm.exe && ./dictgo-noasm.exe fixtures -text ../../testdata/Mark.Twain-Tom.Sawyer.txt ../../crates/minlz/tests/fixtures/dict.zip
# Blocks come from the noasm build, whose encoders the Rust port follows.
# dict <name> <id> <stored size> <info>                      dicts/<name>.mzd
# input <name> <size>                                        inputs/<name>
# block <dict> <input> <level> <encoded size> <file>         Dict.Encode of the input
# stream <file> <inputs joined by +> <dicts it needs, or ->  the stream decodes to the inputs
`

// rng is xorshift64*, for inputs that don't depend on Go's math/rand.
type rng uint64

func (r *rng) next() uint64 {
	*r ^= *r >> 12
	*r ^= *r << 25
	*r ^= *r >> 27
	return uint64(*r) * 0x2545f4914f6cdd1d
}

func (r *rng) pick(s []string) string { return s[r.next()%uint64(len(s))] }

// records returns n JSON records of a fixed schema, one per line.
func records(seed uint64, n int) []byte {
	r := rng(seed)
	first := []string{"Ann", "Bo", "Carla", "Dmitri", "Eve", "Farid", "Gita", "Hugo", "Ines", "Jun", "Kofi", "Lena"}
	last := []string{"Smith", "Ng", "Okafor", "Larsen", "Garcia", "Kowalski", "Tanaka", "Haddad", "Silva"}
	cities := []string{"Oslo", "Lagos", "Lima", "Osaka", "Berlin", "Austin", "Pune", "Quito", "Perth"}
	tags := []string{"admin", "beta", "billing", "eu", "free", "pro", "trial", "us", "verified", "vip"}
	agents := []string{"Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Mozilla/5.0 (X11; Linux x86_64)",
		"curl/8.4.0", "Go-http-client/2.0", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1)"}
	var b bytes.Buffer
	for i := 0; i < n; i++ {
		f, l := r.pick(first), r.pick(last)
		fmt.Fprintf(&b, `{"id":%d,"name":"%s %s","email":"%s.%s@example.com","city":"%s","created":"2026-%02d-%02dT%02d:%02d:%02dZ",`,
			100000+r.next()%900000, f, l, strings.ToLower(f), strings.ToLower(l), r.pick(cities),
			1+r.next()%12, 1+r.next()%28, r.next()%24, r.next()%60, r.next()%60)
		fmt.Fprintf(&b, `"score":%d.%02d,"tags":[`, r.next()%1000, r.next()%100)
		for j := uint64(0); j < 1+r.next()%4; j++ {
			if j > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, `"%s"`, r.pick(tags))
		}
		fmt.Fprintf(&b, `],"agent":"%s","logins":%d,"active":%v}`+"\n", r.pick(agents), r.next()%5000, r.next()%3 != 0)
	}
	return b.Bytes()
}

// phraseSection returns the phrase book section of a dictionary, its uvarint size included (SPEC_DICT.md 1).
func phraseSection(d []byte) []byte {
	flags, rest := d[8], d[9:]
	skip := func() []byte {
		v, n := binary.Uvarint(rest)
		s := rest[:n+int(v)]
		rest = rest[n+int(v):]
		return s
	}
	if flags&8 != 0 {
		skip()
	}
	if flags&1 != 0 {
		_, n := binary.Uvarint(rest)
		rest = rest[n:]
	}
	if flags&2 != 0 {
		skip()
	}
	if flags&4 == 0 {
		panic("no phrase book")
	}
	return skip()
}

// fixtures writes a zip of dictionaries, inputs, the blocks Dict.Encode makes of them at every level, and streams,
// and a manifest, to path. Every block and stream is checked to decode.
func fixtures(path string, text []byte) error {
	var buf bytes.Buffer
	z := zip.NewWriter(&buf)
	var man strings.Builder
	man.WriteString(manifestHeader)
	add := func(name string, b []byte) error {
		w, err := z.Create(name)
		if err != nil {
			return err
		}
		_, err = w.Write(b)
		return err
	}

	train, test := records(1, 6000), records(2, 2500)
	inputs := map[string][]byte{
		"tiny15": test[:15], "tiny100": test[:100], "rec1": test[:bytes.IndexByte(test, '\n')+1],
		"rec4k": test[:4096], "rec16k": test[:16384], "rec64k": test[:65536], "sawyer4k": text[:4096],
	}
	var inputNames []string
	for n := range inputs {
		inputNames = append(inputNames, n)
	}
	sort.Strings(inputNames)
	for _, n := range inputNames {
		fmt.Fprintf(&man, "input %s %d\n", n, len(inputs[n]))
		if err := add("inputs/"+n, inputs[n]); err != nil {
			return err
		}
	}
	streamIn := test[:300<<10]
	fmt.Fprintf(&man, "input stream %d\n", len(streamIn))
	if err := add("inputs/stream", streamIn); err != nil {
		return err
	}

	dicts := map[string]*minlz.Dict{}
	var dictNames []string
	newDict := func(name string, d *minlz.Dict, err error) error {
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		dicts[name] = d
		dictNames = append(dictNames, name)
		fmt.Fprintf(&man, "dict %s %016x %d %+v\n", name, d.ID(), len(d.Bytes()), d.Info())
		return add("dicts/"+name+".mzd", d.Bytes())
	}
	for _, c := range []struct {
		name    string
		content []byte
		repeat  int
	}{{"empty", nil, -1}, {"c4k", train[:4096], -1}, {"c64k", train[:65536], 60000}, {"c128k", train[:131072], -1},
		{"sawyer", text[4096:], 100}} {
		d, err := minlz.NewDict(c.content, c.repeat)
		if err := newDict(c.name, d, err); err != nil {
			return err
		}
	}
	d, err := dicts["c4k"].WithComment("dictgo fixture ✓")
	if err := newDict("comment", d, err); err != nil {
		return err
	}
	contentDicts := append([]string(nil), dictNames...)

	// Built dictionaries, one per level, from samples of 8 records.
	lines := bytes.SplitAfter(train, []byte("\n"))
	var samples [][]byte
	for i := 0; i+8 <= len(lines); i += 8 {
		samples = append(samples, bytes.Join(lines[i:i+8], nil))
	}
	builtLevels := []int{-1, 1, 2, 3, 8, 4, 5, 6, 7, 9}
	builds, err := minlz.BuildDicts(samples, builtLevels, minlz.DictBuildContentSize(16<<10))
	if err != nil {
		return err
	}
	builtFor := map[string]int{}
	for _, b := range builds {
		name := fmt.Sprintf("L%d", b.Level)
		builtFor[name] = b.Level
		if err := newDict(name, b.Dict, nil); err != nil {
			return err
		}
	}
	// Dictionaries of a stream of 64 KiB blocks, which keep dictionary tables at the SIMD levels.
	streamBuilds, err := minlz.BuildStreamDicts(bytes.NewReader(train), int64(len(train)), 64<<10, []int{5, 6, 7},
		minlz.DictBuildContentSize(16<<10))
	if err != nil {
		return err
	}
	for _, b := range streamBuilds {
		name := fmt.Sprintf("S%d", b.Level)
		builtFor[name] = b.Level
		if err := newDict(name, b.Dict, nil); err != nil {
			return err
		}
	}
	// A phrase book without content.
	pb := phraseSection(dicts["L2"].Bytes())
	raw := append(append([]byte{0, 0, 0, 0, 0, 0, 0, 0, 4}, pb...), 0)
	d, err = minlz.ParseDict(withID(raw))
	if err := newDict("phrases", d, err); err != nil {
		return err
	}
	contentDicts = append(contentDicts, "phrases")

	block := func(dn, in string, level int) error {
		d, src := dicts[dn], inputs[in]
		out, err := d.Encode(nil, src, level)
		if err != nil {
			return fmt.Errorf("%s %s L%d: %w", dn, in, level, err)
		}
		back, err := d.Decode(nil, out)
		if err != nil || !bytes.Equal(back, src) {
			return fmt.Errorf("%s %s L%d: does not decode: %v", dn, in, level, err)
		}
		file := fmt.Sprintf("blocks/%s/%s.L%d", dn, in, level)
		fmt.Fprintf(&man, "block %s %s %d %d %s\n", dn, in, level, len(out), file)
		return add(file, out)
	}
	for _, dn := range contentDicts {
		for _, in := range inputNames {
			for _, l := range fixtureLevels {
				if err := block(dn, in, l); err != nil {
					return err
				}
			}
		}
	}
	for _, dn := range dictNames {
		l, ok := builtFor[dn]
		if !ok {
			continue
		}
		for _, in := range inputNames {
			for i, lv := range []int{l, l | 256} {
				// By index: -1 has the bit 256 set too.
				if i > 0 && (l < 4 || l > 6) {
					continue
				}
				if err := block(dn, in, lv); err != nil {
					return err
				}
			}
		}
	}

	stream := func(name string, parts []string, opts ...[]minlz.WriterOption) error {
		var s, want bytes.Buffer
		for _, o := range opts {
			w := minlz.NewWriter(&s, append(o, minlz.WriterConcurrency(1))...)
			if _, err := w.Write(streamIn); err != nil {
				return err
			}
			if err := w.Close(); err != nil {
				return err
			}
			want.Write(streamIn)
		}
		var rd []*minlz.Dict
		for _, p := range parts {
			if p != "-" {
				rd = append(rd, dicts[p])
			}
		}
		r := minlz.NewReader(bytes.NewReader(s.Bytes()), minlz.ReaderDicts(rd...))
		var got bytes.Buffer
		if _, err := got.ReadFrom(r); err != nil || !bytes.Equal(got.Bytes(), want.Bytes()) {
			return fmt.Errorf("stream %s does not decode: %v", name, err)
		}
		ins := strings.TrimSuffix(strings.Repeat("stream+", len(opts)), "+")
		file := "streams/" + name + ".mz"
		fmt.Fprintf(&man, "stream %s %s %s\n", file, ins, strings.Join(parts, ","))
		return add(file, s.Bytes())
	}
	type wo = []minlz.WriterOption
	embed := wo{minlz.WriterDict(dicts["c64k"]), minlz.WriterLevel(2), minlz.WriterBlockSize(128 << 10)}
	byID := wo{minlz.WriterDictID(dicts["L6"]), minlz.WriterLevel(6), minlz.WriterBlockSize(256 << 10)}
	for _, s := range []struct {
		name  string
		dicts []string
		opts  []wo
	}{
		{"embed-L2", []string{"-"}, []wo{embed}},
		{"id-L6", []string{"L6"}, []wo{byID}},
		{"id-L3-index", []string{"c4k"}, []wo{{minlz.WriterDictID(dicts["c4k"]), minlz.WriterLevel(3),
			minlz.WriterBlockSize(64 << 10), minlz.WriterAddIndex(true)}}},
		{"embed-S5", []string{"-"}, []wo{{minlz.WriterDict(dicts["S5"]), minlz.WriterLevel(5), minlz.WriterBlockSize(64 << 10)}}},
		{"concat", []string{"L6"}, []wo{embed, {minlz.WriterLevel(1)}, byID}},
	} {
		if err := stream(s.name, s.dicts, s.opts...); err != nil {
			return err
		}
	}

	if err := add("manifest.txt", []byte(man.String())); err != nil {
		return err
	}
	if err := z.Close(); err != nil {
		return err
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}

// withID sets the ID of the dictionary b, which has no comment.
func withID(b []byte) []byte {
	binary.LittleEndian.PutUint64(b, xxh3Hash(b[8:]))
	return b
}
