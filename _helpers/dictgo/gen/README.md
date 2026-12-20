# Generators of test vectors

Go tests that wrote test vectors of the dictionary port from Go's internals, at Go
9a8a7ce. `//go:build ignore` keeps them out of builds. To run one, copy it into the Go
repository where the table says, delete its `//go:build ignore` line and run its command.

| File | Copy to | Command | Writes |
| --- | --- | --- | --- |
| `zz_rsgolden_test.go` | `internal/cover/` | `go test -run TestRsGolden -v ./internal/cover` | the expected contents in `crates/minlz/src/dict/build/cover/tests.rs` |
| `zz_rsdictref_vectors_test.go` | `internal/reference/` | `RSREF_OUT=<zip> go test -run TestZZRsDictRefVectors ./internal/reference/` | `crates/minlz/src/reference/testdata/dict_vectors.zip` |
| `zz_rsoracle_test.go` | the root | `go test -run TestRSOracle -v .` | `GO_INDEX` and `GO_JSON` in `crates/minlz/src/index/stream_tests.rs` |
