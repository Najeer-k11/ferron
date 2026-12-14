# Ferron Coder

Inline Dart completions in VS Code from a small GPT trained from scratch
on your own code with [Ferron](../../README.md). The model runs on your
machine; requests only ever go to `127.0.0.1`.

## Use it

1. Build and start the server from the Ferron repository (it loads the
   best trained weights it finds under `runs/`):

   ```sh
   cargo build --release -p coder --bin serve
   target/release/serve            # http://127.0.0.1:8737, CPU
   ```

   `--gpu` runs the model on the GPU (about 10× faster per token, but it
   keeps the GPU awake); `--weights FILE` picks other weights; `--quiet`
   stops the one-line-per-completion log.

2. Install the extension:

   ```sh
   coder/vscode/build_vsix.sh --install
   ```

   Then reload VS Code. The status bar shows **✨ Ferron** when the
   server answers, **⚠ Ferron** when it doesn't; click it to turn
   completions on or off.

3. Type in a Dart file. A grey suggestion appears after a short pause;
   **Tab** accepts it, **Esc** dismisses it.

To have VS Code start the server itself, set `ferronCoder.serverCommand`
to `target/release/serve --quiet` and `ferronCoder.serverCwd` to the
Ferron repository.

## Settings

| Setting | Default | |
|---|---|---|
| `ferronCoder.enabled` | `true` | Show suggestions |
| `ferronCoder.serverUrl` | `http://127.0.0.1:8737` | Must be this machine |
| `ferronCoder.languages` | `["dart"]` | Language ids to complete |
| `ferronCoder.maxLines` | `1` | Lines per suggestion |
| `ferronCoder.debounceMs` | `120` | Typing pause before asking |
| `ferronCoder.minConfidence` | `-2.5` | Hide less likely suggestions (mean token log-probability) |
| `ferronCoder.serverCommand` / `serverCwd` | empty | Start the server automatically |

## How it works

On a pause in typing, the extension sends the code before the cursor and
the file's path (`<workspace folder>/<path>`, the same header the model
was trained with) to `POST /complete`. The server completes the line
greedily with token healing, so a half-typed word like `setSt` continues
as `setState`. Suggestions are offered at the end of a line, or before
closing brackets and quotes that the completion itself closes.

Tests: `node --test coder/vscode/` (extension logic) and
`cargo test -p coder` (server).
