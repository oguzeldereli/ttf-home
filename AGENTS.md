# ttf-home: agent notes

One command line (`ttf`) and one runtime program (`ttf-home`) for ternary
models on a home computer: data preparation, training (via ttf-ternary),
conversion, continued training, and running `.ttf` models (text, chat, an
OpenAI-style server, and VoxCPM2 speech) on ggml with its own ternary kernels
for CUDA and CPU. Released Qwen3.8 weights also run through the patched
llama.cpp kept in `llama.cpp/`.

## Setup and checks

- Running models needs `git`, `cmake`, and a C++17 compiler; CUDA builds also
  need the CUDA toolkit (`nvcc`). No Python is needed to run models.
- Build: `cmake -S engine -B engine/build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release`
  then `cmake --build engine/build-cuda -j --target ttf-home`
  (`-DGGML_CUDA=OFF` for a CPU-only build).
- Python CLI and tests: `pip install -e ".[train,test]" && pytest -q tests`.
- If the CUDA compiler identification step fails with a newer gcc, add
  `-DCMAKE_CUDA_HOST_COMPILER=g++-13` (or another gcc your nvcc accepts).

## Layout

- `engine/` — the ggml runtime: model loading from `.ttf` files, ternary
  kernels (CUDA and CPU), the CLI program, and the HTTP server (`--serve`).
- `ttfhome/` — the Python side: `cli.py` (the `ttf` command: data, train,
  convert, run, chat, serve, bench, import/export), `train_ext.py`,
  `q38_import.py` / `q38_export.py`, `gguf_import.py` / `gguf_export.py`.
- `llama.cpp/` — numbered patches applied to llama.cpp for the released GGUF
  files; keep patch order and numbering when adding one.
- `tools/` — small utilities (bench server, dump/score/patch helpers).
- `tests/` — import/export tests (`pytest -q tests`).

## Rules that matter

- A `.ttf` file is self-describing: the runtime reads the architecture from
  the file. Format changes must keep old files readable or be called out in
  the README model notes, with the runtime version that reads them.
- The server runs one request at a time and binds to loopback by default; do
  not widen its bind address or concurrency without updating the README.
- Training itself lives in ttf-ternary and conversion in ttf-conversion; this
  repository orchestrates them (see `ttfhome/train_ext.py`) rather than
  reimplementing them. Checkpoint compatibility runs through `--init-ckpt`.
