use core::slice;
use minlz::{Level, pivco};
use std::cell::RefCell;

const CAP: usize = 256 * 1024;

struct State {
    src: Vec<u8>,
    dst: Vec<u8>,
    lens: [u8; 256],
    enc: pivco::Encoder,
    dec: pivco::Decoder,
    tab: pivco::Table,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        src: vec![0u8; CAP],
        dst: vec![0u8; CAP],
        lens: [0u8; 256],
        enc: pivco::Encoder::default(),
        dec: pivco::Decoder::default(),
        tab: pivco::Table::default(),
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn src_ptr() -> *mut u8 {
    STATE.with(|s| s.borrow_mut().src.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn dst_ptr() -> *mut u8 {
    STATE.with(|s| s.borrow_mut().dst.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn lens_ptr() -> *mut u8 {
    STATE.with(|s| s.borrow_mut().lens.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn buf_cap() -> usize {
    CAP
}

fn level_from_u32(l: u32) -> Level {
    match l {
        0 => Level::Fastest,
        1 => Level::Smallest,
        2 => Level::Balanced,
        3 => Level::FastestSimd,
        4 => Level::SuperFastSimd,
        5 => Level::BalancedSimd,
        6 => Level::UltraSimd,
        7 => Level::SuperFast,
        8 => Level::Ultra,
        9 => Level::SmallestSimd,
        10 => Level::SuperFastSimdDelta,
        11 => Level::FastestSimdDelta,
        12 => Level::BalancedSimdDelta,
        _ => Level::FastestSimd,
    }
}

/// Encodes `src[..len]` at `level` into `dst`. Returns encoded length (>= 0) or negative on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_encode(len: usize, level: u32) -> i32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let st = &mut *st;
        let mut out = Vec::new();
        if minlz::encode(&mut out, &st.src[..len], level_from_u32(level)).is_err() {
            return -1;
        }
        if out.len() > st.dst.len() {
            return -2;
        }
        st.dst[..out.len()].copy_from_slice(&out);
        out.len() as i32
    })
}

/// Decodes `src[..len]` into `dst`. Returns decoded length (>= 0) or -1 on Err.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_decode(len: usize) -> i32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let st = &mut *st;
        let mut out = Vec::new();
        match minlz::decode(&mut out, &st.src[..len]) {
            Ok(()) => {
                if out.len() > st.dst.len() {
                    return -2;
                }
                st.dst[..out.len()].copy_from_slice(&out);
                out.len() as i32
            }
            Err(_) => -1,
        }
    })
}

/// Disables CPU feature bits in `mask` inside wasm, or re-enables all when `mask == 0`.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_cpu_force(mask: u32) {
    if mask == 0 {
        minlz::cpu::enable_all();
    } else {
        minlz::cpu::disable(mask);
    }
}

/// Pivco encode `src[..len]` using histogram -> build_lengths -> Table::set_lengths -> encode -> dst.
/// Also writes computed lengths into `lens`. Returns encoded length (>= 0) or negative on error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_pivco_encode(len: usize) -> i32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let st = &mut *st;
        let src = &st.src[..len];
        let mut hist = [0u64; 256];
        st.enc.histogram(&mut hist, src);
        if !pivco::build_lengths(&hist, &mut st.lens) {
            return -10;
        }
        if st.tab.set_lengths(&st.lens).is_err() {
            return -11;
        }
        let Some(sz) = st.tab.block_size(&hist) else {
            return -12;
        };
        if sz > st.dst.len() {
            return -13;
        }
        if st.enc.encode(&mut st.dst[..sz], src, &st.tab).is_err() {
            return -14;
        }
        sz as i32
    })
}

/// Pivco decode `src[..src_len]` into `dst[..dst_len]` using table built from `lens[..256]`.
/// Returns `dst_len` (>= 0) on Ok, -1 on table error, -2 on decode error.
#[unsafe(no_mangle)]
pub extern "C" fn wasm_pivco_decode(src_len: usize, dst_len: usize) -> i32 {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let st = &mut *st;
        if st.tab.set_lengths(&st.lens).is_err() {
            return -1;
        }
        if dst_len > st.dst.len() {
            return -3;
        }
        let src = unsafe { slice::from_raw_parts(st.src.as_ptr(), src_len) };
        match st.dec.decode(&mut st.dst[..dst_len], src, &st.tab) {
            Ok(()) => dst_len as i32,
            Err(_) => -2,
        }
    })
}
