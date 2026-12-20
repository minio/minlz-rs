package main

// The keys of mz -enc.opts, copied from Go's cmd/mz/tune.go at 511a7b2, which doesn't export them. simdgo and dictgo
// hold the same copy.

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/minio/minlz"
)

// encOptKey is a key of -enc.opts. max is its largest step, 0 for an option without steps.
type encOptKey struct {
	key string
	max uint8
	opt func(n uint8) minlz.EncodeOption
}

// encOptKeys are the keys of -enc.opts.
var encOptKeys = [...]encOptKey{
	{"noov", 3, minlz.EncoderNoOverlap},
	{"split", 2, minlz.EncoderSplitLong},
	{"maxlen", 3, minlz.EncoderMaxLength},
	{"ent", 6, minlz.EncoderEntropyLimit},
	{"opcost", 4, minlz.EncoderOpCost},
	{"near", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderNearAlign(true) }},
	{"shape", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderShapeTables(true) }},
	{"backref", 3, minlz.EncoderLimitBackRef},
	{"minmatch", 5, minlz.EncoderMinMatch},
	{"nodelta", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderDelta(false) }},
	{"bigchunks", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderBigChunks(true) }},
	{"smallchunks", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderSmallChunks(true) }},
	{"lits", 0, func(uint8) minlz.EncodeOption { return minlz.EncoderLiteralsOnly(true) }},
}

// encSteps holds a step of each option of encOptKeys, 0 for off.
type encSteps [len(encOptKeys)]uint8

// encChunkKeys are the indexes in encOptKeys of bigchunks and smallchunks, which exclude each other.
var encChunkKeys = [2]int{encOptIndex("bigchunks"), encOptIndex("smallchunks")}

// encOptIndex returns the index of key in encOptKeys, or -1.
func encOptIndex(key string) int {
	return slices.IndexFunc(encOptKeys[:], func(o encOptKey) bool { return o.key == key })
}

// set sets option i to step n. A chunk size that is on turns the other off, as the library takes the last.
func (st *encSteps) set(i int, n uint8) {
	st[i] = n
	if j := slices.Index(encChunkKeys[:], i); j >= 0 && n > 0 {
		st[encChunkKeys[1-j]] = 0
	}
}

// parseEncOpts returns the steps of an -enc.opts value, such as "split=1,ent=2,shape".
func parseEncOpts(s string) (st encSteps, err error) {
	var seen uint32
	for kv := range strings.SplitSeq(s, ",") {
		if kv = strings.TrimSpace(kv); kv == "" {
			continue
		}
		k, v, hasV := strings.Cut(kv, "=")
		k, v = strings.TrimSpace(k), strings.TrimSpace(v)
		i := encOptIndex(k)
		if i < 0 {
			return st, fmt.Errorf("-enc.opts: unknown option %q", k)
		}
		if seen&(1<<i) != 0 {
			return st, fmt.Errorf("-enc.opts: %s given twice", k)
		}
		seen |= 1 << i
		n, top := uint64(1), max(1, uint64(encOptKeys[i].max))
		if hasV {
			if n, err = strconv.ParseUint(v, 10, 8); err != nil || n > top {
				return st, fmt.Errorf("-enc.opts: %s: must be 0 to %d", kv, top)
			}
		}
		st.set(i, uint8(n))
	}
	return st, nil
}

// opts returns the options of st.
func (st encSteps) opts() (o []minlz.EncodeOption) {
	for i, n := range st {
		if n > 0 {
			o = append(o, encOptKeys[i].opt(n))
		}
	}
	return o
}

// encodeOpts returns the options of an -opts value.
func encodeOpts(s string) []minlz.EncodeOption {
	st, err := parseEncOpts(s)
	check(err)
	return st.opts()
}
