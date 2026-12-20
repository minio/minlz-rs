// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Dictionaries of `--dict` files, and those that streams name, found as `<id>.mzd` (Go
//! `cmd/mz/dict.go`: `loadDict`, `loadDicts`, `dictResolver`).

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use minlz::Dict;
use minlz::stream::{self, ReaderBuilder};

use crate::args::Options;
use crate::io_util;

/// More than the largest dictionary, about 4.4 MB (Go `maxDictFile`).
const MAX_DICT_FILE: u64 = 5 << 20;

/// The dictionary ID as Go's mz and the library print it.
fn id_string(id: u64) -> String {
    format!(
        "{:04x}-{:04x}-{:04x}-{:04x}",
        id >> 48,
        id >> 32 & 0xffff,
        id >> 16 & 0xffff,
        id & 0xffff
    )
}

/// The name of the file that mz finds the dictionary with ID `id` by.
fn file_name(id: u64) -> String {
    id_string(id) + ".mzd"
}

/// Returns the dictionary in the file `p`. Errors name the file and keep the kind of a read error.
fn read(p: &Path) -> io::Result<Dict> {
    let read = || {
        let mut b = Vec::new();
        File::open(p)?.take(MAX_DICT_FILE + 1).read_to_end(&mut b)?;
        if b.len() as u64 > MAX_DICT_FILE {
            return Err(io::Error::other(format!(
                "holds more than {MAX_DICT_FILE} bytes"
            )));
        }
        Dict::parse(&b).map_err(io::Error::other)
    };
    read().map_err(|e| io::Error::new(e.kind(), format!("dictionary {}: {e}", p.display())))
}

/// Returns the dictionary in the file `p`, which no output may then overwrite.
pub fn load(p: &Path) -> io::Result<Dict> {
    let d = read(p)?;
    io_util::add_dict_file(p);
    Ok(d)
}

/// The dictionaries for decompressing one input: those of `--dict`, and the directories to look
/// for `<id>.mzd` in when a stream names another.
pub struct Dicts {
    dicts: Vec<Dict>,
    dirs: Vec<PathBuf>,
}

impl Dicts {
    /// Loads the `--dict` files of `opts`, comma-separated lists as in Go, and lists the
    /// directories in Go's order: that of `input`, the current one, `--dict.dir`, then those of
    /// `MZ_DICT_PATH`.
    pub fn new(opts: &Options, input: &Path) -> io::Result<Self> {
        let names = opts.dict.iter().flat_map(|s| s.split(','));
        let dicts = names
            .filter(|s| !s.is_empty())
            .map(|s| load(Path::new(s)))
            .collect::<io::Result<_>>()?;
        if let Some(d) = &opts.dict_dir
            && !d.as_os_str().is_empty()
            && !d.is_dir()
        {
            return Err(io::Error::other(format!(
                "--dict.dir {} is not a directory",
                d.display()
            )));
        }
        let mut all = Vec::new();
        if input != Path::new("-") {
            let parent = input.parent().filter(|p| !p.as_os_str().is_empty());
            all.push(parent.unwrap_or(Path::new(".")).to_owned());
        }
        all.push(PathBuf::from("."));
        all.extend(opts.dict_dir.clone());
        all.extend(
            std::env::var_os("MZ_DICT_PATH")
                .map_or_else(Vec::new, |p| std::env::split_paths(&p).collect()),
        );
        let mut dirs = Vec::new();
        for d in all {
            if !d.as_os_str().is_empty() && !dirs.contains(&d) {
                dirs.push(d);
            }
        }
        Ok(Self { dicts, dirs })
    }

    /// A reader builder with the dictionaries, and a resolver that looks for the others.
    pub fn reader(&self) -> ReaderBuilder {
        let dirs = self.dirs.clone();
        ReaderBuilder::new()
            .dicts(self.dicts.iter().cloned())
            .dict_resolver(move |id| find(&dirs, id))
    }

    /// Decodes a block. Blocks don't name their dictionary, so one `--dict` must give it.
    pub fn decode_block(&self, dst: &mut Vec<u8>, src: &[u8]) -> io::Result<()> {
        let res = match &self.dicts[..] {
            [d] => d.decode(dst, src),
            _ => minlz::decode(dst, src),
        };
        res.map_err(|e| match e {
            minlz::Error::DictMissing if self.dicts.is_empty() => {
                io::Error::other(format!("{e}: give the dictionary of the block with --dict"))
            }
            minlz::Error::DictMissing => {
                io::Error::other("blocks don't name their dictionary: give one --dict file")
            }
            e => io::Error::other(e),
        })
    }

    /// Adds where to give a missing dictionary, and where mz looked, to `e`.
    pub fn explain(&self, e: io::Error) -> io::Error {
        let Some(&stream::Error::DictMissing(id)) = e.get_ref().and_then(|i| i.downcast_ref())
        else {
            return e;
        };
        let dirs: Vec<_> = self.dirs.iter().map(|d| d.display().to_string()).collect();
        io::Error::new(
            e.kind(),
            format!(
                "{e}: give it with --dict, or as {} next to the input, in the current directory, \
                 in --dict.dir or in MZ_DICT_PATH (looked in {})",
                file_name(id),
                dirs.join(", ")
            ),
        )
    }
}

/// Returns the dictionary with ID `id` from the first of `dirs` that has `<id>.mzd` as a regular
/// file: opening a FIFO would block until it has a writer.
fn find(dirs: &[PathBuf], id: u64) -> io::Result<Option<Dict>> {
    let name = file_name(id);
    for p in dirs.iter().map(|d| d.join(&name)) {
        if p.metadata().is_ok_and(|m| !m.is_file()) {
            continue;
        }
        return match read(&p) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Ok(d) if d.id() != id => Err(io::Error::other(format!(
                "dictionary {} has the ID {}",
                p.display(),
                id_string(d.id())
            ))),
            res => res.map(Some),
        };
    }
    Ok(None)
}
