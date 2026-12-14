//! Serves code completions to an editor on 127.0.0.1 (see
//! [`coder::server`] for the protocol).
//!
//! cargo run --release -p coder --bin serve [-- --port 8737 --gpu
//!     --weights runs/coder-small/best.safetensors --data data/dart --quiet]
//!
//! Runs on the CPU by default: a line of completion takes tens of
//! milliseconds there, and the GPU can stay asleep (saving battery).

use std::net::TcpListener;

use coder::{DEFAULT_DATA_DIR, Engine, server};
use storyteller::{Args, exit_with};

fn main() {
    let args = Args::from_env();
    let port: u16 = args.parse("--port", 8737);
    let data = args
        .value("--data")
        .unwrap_or_else(|| DEFAULT_DATA_DIR.into());
    let engine = Engine::load(
        args.value("--weights").as_deref(),
        &data,
        args.flag("--gpu"),
    )
    .unwrap_or_else(|e| exit_with(&e));
    // Warm up (first use allocates and, on the GPU, compiles kernels).
    engine.complete("warmup.dart", "void main() {\n", Default::default());

    let listener = TcpListener::bind(("127.0.0.1", port))
        .unwrap_or_else(|e| exit_with(&format!("cannot listen on 127.0.0.1:{port}: {e}")));
    eprintln!("serving {} on http://127.0.0.1:{port}", engine.description);
    let verbose = !args.flag("--quiet");
    if let Err(e) = server::serve(&listener, &engine.description, verbose, |req| {
        engine.complete(&req.path, &req.before, req.options)
    }) {
        exit_with(&format!("server stopped: {e}"));
    }
}
