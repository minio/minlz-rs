//go:build ignore

package reference

// Throwaway: writes the dictionary vectors of the Rust reference (crates/minlz/src/reference/testdata).
// Run: RSREF_OUT=<zip> go test -run TestZZRsDictRefVectors ./internal/reference/

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"

	"github.com/minio/minlz"
	"github.com/zeebo/xxh3"
)

type vecWriter struct {
	b        []byte
	ok, errs int
}

func (w *vecWriter) uv(v int)       { w.b = binary.AppendUvarint(w.b, uint64(v)) }
func (w *vecWriter) bytes(b []byte) { w.uv(len(b)); w.b = append(w.b, b...) }
func (w *vecWriter) u64(v uint64)   { w.b = binary.LittleEndian.AppendUint64(w.b, v) }
func (w *vecWriter) errMsg(e error) { w.b = append(w.b, 1); w.bytes([]byte(e.Error())); w.errs++ }
func (w *vecWriter) result(got []byte, err error) {
	if err != nil {
		w.errMsg(err)
		return
	}
	w.ok++
	w.b = append(w.b, 0)
	w.uv(len(got))
	w.u64(xxh3.Hash(got))
}

func (w *vecWriter) parseResult(d *Dict, err error) {
	if err != nil {
		w.errMsg(err)
		return
	}
	w.ok++
	w.b = append(w.b, 0)
	w.u64(d.ID())
	w.uv(len(d.Content()))
	w.u64(xxh3.Hash(d.Content()))
	w.uv(d.repeat)
	w.uv(d.RepeatPosition() + 1)
	if d.Entries() == nil {
		w.uv(0)
		w.u64(0)
	} else {
		var e []byte
		for _, x := range d.Entries() {
			e = append(append(e, byte(len(x))), x...)
		}
		w.uv(len(d.Entries()) + 1)
		w.u64(xxh3.Hash(e))
	}
	var t []byte
	for _, ts := range d.Tables() {
		w.b = append(w.b, byte(len(ts)))
		for _, x := range ts {
			t = append(append(t, byte(x.Mode)), x.Lens[:]...)
		}
	}
	w.u64(xxh3.Hash(t))
	w.bytes([]byte(d.Comment()))
}

// mutations returns n positions and xors of a blob of size n, xor 0 truncating it.
func mutations(rng *rand.Rand, size, n int) (pos []int, xor []byte) {
	for range n {
		pos = append(pos, rng.Intn(size))
		xor = append(xor, byte(1+rng.Intn(255)))
	}
	for range 3 {
		pos = append(pos, rng.Intn(size))
		xor = append(xor, 0)
	}
	return pos, xor
}

func jsonSamples(rng *rand.Rand, n int) [][]byte {
	names := []string{"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"}
	var s [][]byte
	for range n {
		var b strings.Builder
		b.WriteString("[")
		for i := range 5 + rng.Intn(30) {
			if i > 0 {
				b.WriteString(",\n")
			}
			fmt.Fprintf(&b, `{"id":%d,"name":"%s","tags":["%s","%s"],"value":%d.%02d,"enabled":%v}`,
				rng.Intn(100000), names[rng.Intn(8)], names[rng.Intn(8)], names[rng.Intn(8)],
				rng.Intn(1000), rng.Intn(100), rng.Intn(2) == 0)
		}
		b.WriteString("]\n")
		s = append(s, []byte(b.String()))
	}
	return s
}

func TestZZRsDictRefVectors(t *testing.T) {
	out := os.Getenv("RSREF_OUT")
	if out == "" {
		t.Skip("RSREF_OUT not set")
	}
	rng := rand.New(rand.NewSource(42))
	w := &vecWriter{}
	content := []byte(strings.Repeat("The content that blocks copy from. ", 3))
	text := streamTestData()
	randContent := make([]byte, 1000)
	rng.Read(randContent)
	randEntries := make([][]byte, 100)
	for i := range randEntries {
		randEntries[i] = make([]byte, 3+rng.Intn(62))
		rng.Read(randEntries[i])
	}
	full := fullTables()
	dicts := [][]byte{
		testDict{content: content, repeat: uv(95), entries: testEntries(400)}.bytes(),
		testDict{content: content, repeat: uv(95), entries: testEntries(300), tables: tablesSection(full)}.bytes(),
		testDict{entries: testEntries(10)}.bytes(),
		testDict{content: text[:2000], repeat: uv(500)}.bytes(),
		testDict{content: randContent, entries: randEntries, comment: []byte("random")}.bytes(),
	}
	samples := jsonSamples(rng, 120)
	builds, err := minlz.BuildDicts(samples, []int{minlz.LevelSmallest, minlz.LevelSmallestSIMD},
		minlz.DictBuildContentSize(4<<10), minlz.DictBuildTables(4))
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range builds {
		dicts = append(dicts, b.Dict.Bytes())
	}
	levels := []int{minlz.LevelSuperFast, minlz.LevelFastest, minlz.LevelBalanced, minlz.LevelSmallest, minlz.LevelUltra,
		minlz.LevelSuperFastSIMD, minlz.LevelFastestSIMD, minlz.LevelBalancedSIMD, minlz.LevelSmallestSIMD, minlz.LevelUltraSIMD,
		minlz.LevelBalancedSIMD | minlz.LevelSIMDDelta}
	nblocks, blockBytes := 0, 0
	types := map[int]int{}
	block := func(di int, d *Dict, blk []byte) {
		nblocks++
		blockBytes += len(blk)
		typ, _, _, _ := blockHeader(blk)
		types[typ]++
		w.b = append(w.b, 'B')
		w.uv(di + 1)
		w.bytes(blk)
		w.result(DecodeBlockDict(d, blk))
		pos, xor := mutations(rng, len(blk), 20)
		for i := range pos {
			m := bytes.Clone(blk)
			if xor[i] == 0 {
				m = m[:pos[i]]
			} else {
				m[pos[i]] ^= xor[i]
			}
			w.b = append(w.b, 'M')
			w.uv(pos[i])
			w.b = append(w.b, xor[i])
			w.result(DecodeBlockDict(d, m))
		}
	}
	for di, db := range dicts {
		w.b = append(w.b, 'P')
		w.bytes(db)
		d, err := ParseDict(db)
		w.parseResult(d, err)
		if err != nil {
			t.Fatal(err)
		}
		pos, xor := mutations(rng, len(db)-8, 40)
		for i := range pos {
			body := bytes.Clone(db[8:])
			if xor[i] == 0 {
				body = body[:pos[i]]
			} else {
				body[pos[i]] ^= xor[i]
			}
			w.b = append(w.b, 'Q')
			w.uv(pos[i])
			w.b = append(w.b, xor[i])
			w.parseResult(ParseDict(withID(body)))
		}

		// The last P dictionary is the dictionary of the next blocks.
		w.b = append(w.b, 'D')
		// Blocks of the reference encoder, types 3 and 5.
		for _, ent := range []bool{false, true} {
			if ent && !d.phrases {
				continue
			}
			for _, n := range []int{50, 300, 1200} {
				blk, err := EncodeBlockDict(d, dictInput(rng, d, n), ent)
				if err != nil {
					t.Fatal(err)
				}
				block(di, d, blk)
			}
		}
		// Hand-made SIMD blocks, types 2 and 4, with every chunk flag, and with dictionary tables.
		for _, typ := range []int{2, 4} {
			if typ == 4 && !d.phrases {
				continue
			}
			for flags := range 4 {
				b := newSIMDBuilder(d)
				b.chunk(byte(flags), randomOps(rng, 10+rng.Intn(30), typ == 4)...)
				b.pad(4)
				blk, _ := b.block(typ, "end")
				block(di, d, blk)
			}
			if len(d.tables[streamTokens]) == 4 {
				b := newSIMDBuilder(d)
				for i := range 4 {
					c := b.chunk(byte(i&1), randomOps(rng, 15, typ == 4)...)
					for _, k := range []int{streamTokens, streamLitLens, streamOffsets, streamEscapes} {
						c.code[k] = coding{mode: 4 + i, lens: full[k][i].lens}
					}
				}
				b.pad(4)
				n := len(b.lits) / 3
				blk, _ := b.block(typ, "", litBlock{n, coding{mode: 5, lens: full[streamLiterals][0].lens}},
					litBlock{n, coding{mode: 6, lens: full[streamLiterals][1].lens}},
					litBlock{len(b.lits) - 2*n, coding{mode: 7, lens: full[streamLiterals][2].lens}})
				block(di, d, blk)
			}
		}
		// Blocks of the encoders of minlz at every level: types 0-3 and 5.
		md, err := minlz.ParseDict(db)
		if err != nil {
			t.Fatal(err)
		}
		src := dictInput(rng, d, 1500)
		if di >= 5 {
			src = samples[rng.Intn(len(samples))]
		}
		for _, level := range levels {
			blk, err := md.Encode(nil, src, level)
			if err != nil {
				t.Fatal(err)
			}
			block(di, d, blk)
		}
	}
	// Blocks without a dictionary.
	for _, level := range levels {
		blk, err := minlz.Encode(nil, text[:1500], level)
		if err != nil {
			t.Fatal(err)
		}
		block(-1, nil, blk)
	}
	var z bytes.Buffer
	zw := zip.NewWriter(&z)
	f, err := zw.Create("dict_vectors.bin")
	if err != nil {
		t.Fatal(err)
	}
	f.Write(w.b)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(out, z.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Logf("types %v, block bytes %d", types, blockBytes)
	t.Logf("%d dicts, %d blocks, %d ok, %d errors, %d bytes, zip %d bytes", len(dicts), nblocks, w.ok, w.errs, len(w.b), z.Len())
}
