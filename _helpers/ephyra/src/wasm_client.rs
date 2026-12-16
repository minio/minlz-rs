use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

pub struct WasmClient {
    _child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmResp {
    Ok(Vec<u8>),
    Err(i32),
    Trap(String),
}

impl WasmClient {
    fn spawn() -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let worker = dir.join("wasm_worker.mjs");
        let wasm_path = dir
            .join("wasm-oracle")
            .join("target")
            .join("wasm32-unknown-unknown")
            .join("release")
            .join("minlz_wasm_oracle.wasm");
        assert!(
            wasm_path.exists(),
            "missing {} — build wasm-oracle first (see _helpers/ephyra/README.md)",
            wasm_path.display()
        );
        let mut child = Command::new("node")
            .arg(&worker)
            .arg(&wasm_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn node wasm_worker.mjs");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        WasmClient {
            _child: child,
            stdin,
            stdout,
        }
    }

    fn call(&mut self, op: u8, arg1: u32, arg2: u32, payload: &[u8]) -> WasmResp {
        let mut hdr = [0u8; 13];
        hdr[0] = op;
        hdr[1..5].copy_from_slice(&arg1.to_le_bytes());
        hdr[5..9].copy_from_slice(&arg2.to_le_bytes());
        hdr[9..13].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        self.stdin.write_all(&hdr).expect("write hdr");
        if !payload.is_empty() {
            self.stdin.write_all(payload).expect("write payload");
        }
        self.stdin.flush().expect("flush");
        let mut rhdr = [0u8; 8];
        self.stdout.read_exact(&mut rhdr).expect("read rhdr");
        let rc = i32::from_le_bytes(rhdr[0..4].try_into().unwrap());
        let len = u32::from_le_bytes(rhdr[4..8].try_into().unwrap()) as usize;
        let mut out = vec![0u8; len];
        if len > 0 {
            self.stdout.read_exact(&mut out).expect("read body");
        }
        if rc == -999 {
            WasmResp::Trap(String::from_utf8_lossy(&out).into_owned())
        } else if rc < 0 {
            WasmResp::Err(rc)
        } else {
            WasmResp::Ok(out)
        }
    }

    pub fn encode(&mut self, src: &[u8], level: u32) -> WasmResp {
        self.call(1, level, 0, src)
    }

    pub fn decode(&mut self, block: &[u8]) -> WasmResp {
        self.call(2, 0, 0, block)
    }

    pub fn cpu_force(&mut self, mask: u32) {
        let r = self.call(3, mask, 0, &[]);
        assert_eq!(r, WasmResp::Ok(vec![]));
    }

    pub fn pivco_encode(&mut self, src: &[u8]) -> WasmResp {
        self.call(4, 0, 0, src)
    }

    pub fn pivco_decode(&mut self, lens: &[u8; 256], src: &[u8], dst_len: usize) -> WasmResp {
        let mut payload = Vec::with_capacity(256 + src.len());
        payload.extend_from_slice(lens);
        payload.extend_from_slice(src);
        self.call(5, dst_len as u32, 0, &payload)
    }

    pub fn reset(&mut self) {
        let _ = self.call(6, 0, 0, &[]);
    }
}

pub fn wasm() -> &'static Mutex<WasmClient> {
    static W: OnceLock<Mutex<WasmClient>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(WasmClient::spawn()))
}
