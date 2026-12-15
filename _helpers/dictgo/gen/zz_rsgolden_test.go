//go:build ignore

package cover

// Throwaway: golden values for the Rust port (minlz-rs crates/minlz/src/dict/build/cover/tests.rs).
// Run: go test -run TestRsGolden -v ./internal/cover

import (
	"bytes"
	"cmp"
	"fmt"
	"hash/crc32"
	"os"
	"testing"

	"github.com/zeebo/xxh3"
)

type rsInput struct {
	name    string
	samples [][]byte
}

func rsRnd(seed uint64) func(int) int {
	x := seed
	return func(n int) int {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		return int(x % uint64(n))
	}
}

func rsInputs(t *testing.T) []rsInput {
	txt, err := os.ReadFile("../../testdata/Mark.Twain-Tom.Sawyer.txt")
	if err != nil {
		t.Fatal(err)
	}
	var lines [][]byte
	for len(txt) > 0 {
		i := bytes.IndexByte(txt, '\n') + 1
		if i == 0 {
			i = len(txt)
		}
		lines, txt = append(lines, txt[:i]), txt[i:]
	}
	rnd := rsRnd(7)
	noise := make([][]byte, 400)
	for i := range noise {
		s := make([]byte, rnd(1200))
		for j := range s {
			s[j] = 'a' + byte(rnd(4))
		}
		noise[i] = s
	}
	rnd = rsRnd(9)
	runs := make([][]byte, 300)
	for i := range runs {
		s := make([]byte, 1000)
		for j := range s {
			s[j] = 'a'
			if rnd(100) == 0 {
				s[j] = 'b' + byte(rnd(4))
			}
		}
		runs[i] = s
	}
	return []rsInput{{"Records", records(800)}, {"Lines", lines}, {"Noise", noise}, {"Runs", runs}}
}

func rsP(p Params) string {
	return fmt.Sprintf("p(%d, %d, %d, %d, %v)", p.K, p.D, p.F, p.Accel, p.PerSample)
}

func rsOpt(v int) string {
	if v == 0 {
		return "None"
	}
	return fmt.Sprintf("Some(%d)", v)
}

func TestRsGolden(t *testing.T) {
	in := rsInputs(t)
	for _, s := range in {
		var n int
		for _, b := range s.samples {
			n += len(b)
		}
		fmt.Printf("// %s: %d samples, %d bytes, xxh3 of joined %#016x\n", s.name, len(s.samples), n, xxh3.Hash(bytes.Join(s.samples, nil)))
	}
	for _, rc := range recordCases {
		got, err := FastCover(in[0].samples, rc.size, rc.p)
		if err != nil || crc32.ChecksumIEEE(got) != rc.crc {
			t.Fatalf("recordCases %+v: %v", rc.p, err)
		}
	}

	const (
		records, lines, noise, runs = 0, 1, 2, 3
	)
	fmt.Println("const FAST_COVER: &[(Input, Params, usize, usize, u64)] = &[")
	for _, c := range []struct {
		in   int
		p    Params
		size int
	}{
		{records, Params{K: 200, D: 8}, 16 << 10},
		{records, Params{K: 64, D: 6, F: 12, Accel: 3}, 4 << 10},
		{records, Params{K: 1024, D: 8, PerSample: true}, 32 << 10},
		{records, Params{K: 50, D: 6, F: 16, Accel: 10}, 1000},
		{lines, Params{K: 200, D: 6}, 4 << 10},
		{lines, Params{K: 1000, D: 8}, 64 << 10},
		{lines, Params{K: 64, D: 8, F: 10, Accel: 2, PerSample: true}, 2 << 10},
		{noise, Params{K: 300, D: 8, F: 14}, 8 << 10},
		{noise, Params{K: 128, D: 6, F: 8, Accel: 5, PerSample: true}, 6000},
		{noise, Params{K: 2000, D: 6}, 50 << 10},
		{runs, Params{K: 100000, D: 8, F: 1}, 120000},
		{runs, Params{K: 70000, D: 6, F: 2, PerSample: true}, 70000},
		{runs, Params{K: 16, D: 8, F: 22}, 512},
	} {
		got, err := FastCover(in[c.in].samples, c.size, c.p)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("    (%s, %s, %d, %d, 0x%016x),\n", in[c.in].name, rsP(c.p.withDefaults()), c.size, len(got), xxh3.Hash(got))
	}
	fmt.Println("];")

	fmt.Println("const OPTIMIZE: &[(Input, usize, OptimizeParams, &[(usize, u64, Params)])] = &[")
	for _, c := range []struct {
		in   int
		size int
		o    OptimizeParams
	}{
		{records, 8 << 10, OptimizeParams{Steps: 4, Levels: 2, Workers: 3}},
		{records, 8 << 10, OptimizeParams{Steps: 4, PerSample: true}},
		{lines, 4 << 10, OptimizeParams{Steps: 8, F: 12, Accel: 2, PerSample: true, Levels: 2, Workers: 2}},
		{noise, 8 << 10, OptimizeParams{K: 300, Steps: 4, Workers: 4}},
		{noise, 2 << 10, OptimizeParams{D: 6, Steps: 3, Levels: 2}},
	} {
		got, ps, err := Optimize(in[c.in].samples, c.size, c.o, uncovered)
		if err != nil {
			t.Fatal(err)
		}
		o := c.o
		fmt.Printf("    (%s, %d, OptimizeParams { k: %s, d: %s, steps: %d, f: %d, accel: %d, per_sample: %v, levels: %d, workers: %d }, &[",
			in[c.in].name, c.size, rsOpt(o.K), rsOpt(o.D), cmp.Or(o.Steps, 40), cmp.Or(o.F, 20), cmp.Or(o.Accel, 1), o.PerSample, max(o.Levels, 1), max(o.Workers, 1))
		for l := range got {
			fmt.Printf("(%d, 0x%016x, %s), ", len(got[l]), xxh3.Hash(got[l]), rsP(ps[l]))
		}
		fmt.Println("]),")
	}
	fmt.Println("];")

	// Refill: keep a part of FastCover's content from the first 3/4 of the samples.
	for _, c := range []struct {
		in       int
		p        Params
		size     int
		from, to int // keep = base[len*from/6 : len*to/6]
		wants    []struct {
			keep bool
			size int
			p    Params
		}
	}{
		{records, Params{K: 1024, D: 8}, 8 << 10, 3, 6, []struct {
			keep bool
			size int
			p    Params
		}{{true, 4 << 10, Params{K: 1024, D: 8}}, {true, 4 << 10, Params{K: 1024, D: 6}}, {false, 8 << 10, Params{K: 1024, D: 8}}}},
		{noise, Params{K: 300, D: 6, F: 14, PerSample: true}, 6000, 0, 2, []struct {
			keep bool
			size int
			p    Params
		}{{true, 3000, Params{K: 300, D: 6, F: 14, PerSample: true}}, {true, 5000, Params{K: 9000, D: 8, F: 14, PerSample: true}}, {true, 7, Params{K: 300, D: 6, F: 14, PerSample: true}}}},
	} {
		s := in[c.in].samples
		train := s[:len(s)*3/4]
		base, err := FastCover(train, c.size, c.p)
		if err != nil {
			t.Fatal(err)
		}
		keep := base[len(base)*c.from/6 : len(base)*c.to/6]
		var keeps [][]byte
		var sizes []int
		var ps []Params
		for _, w := range c.wants {
			k := keep
			if !w.keep {
				k = nil
			}
			keeps, sizes, ps = append(keeps, k), append(sizes, w.size), append(ps, w.p.withDefaults())
		}
		rs, err := Refill(train, keeps, sizes, ps)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("// refill %s base %s %d: base %d 0x%016x keep [%d/6, %d/6) = %d bytes\n", in[c.in].name, rsP(c.p.withDefaults()), c.size, len(base), xxh3.Hash(base), c.from, c.to, len(keep))
		for i, r := range rs {
			fmt.Printf("//   want keep=%v %d %s: (%d, 0x%016x)\n", c.wants[i].keep, sizes[i], rsP(ps[i]), len(r), xxh3.Hash(r))
		}
	}
}
