# Running Workers and Clients on NVIDIA, AMD and Apple Silicon

BloomBee workers run on NVIDIA GPUs (CUDA), AMD GPUs (ROCm) and Apple Silicon (MPS). The backend is detected
automatically at start-up, and workers on different backends can serve different blocks of the same model in one swarm.

| Backend | PyTorch build | Device | Notes |
|---|---|---|---|
| NVIDIA | CUDA wheel | `cuda` | Full feature set |
| AMD | ROCm wheel | `cuda` (PyTorch's ROCm builds reuse the `torch.cuda` API) | Full feature set; CUDA graphs can be turned off |
| Apple Silicon | default macOS wheel | `mps` | No tensor parallelism, CUDA graphs, pinned memory or bfloat16 |
| CPU | any | `cpu` | Fallback when no accelerator is found |

Detection order on a worker: CUDA/ROCm, then MPS, then CPU. Pass `--device cuda|mps|cpu` to `run_server` to override it.

A worker's backend is fixed for the life of its process. A single process cannot mix NVIDIA and AMD GPUs, but
separate processes on separate machines can.

---

## 1. Install

All machines need Python 3.9+ and this repository. Use a fresh virtual environment per machine.

### NVIDIA or AMD (Linux)

```bash
python3 -m venv ~/venvs/bloombee && . ~/venvs/bloombee/bin/activate
python scripts/install_compatible_torch.py --dry-run   # preview the choice
python scripts/install_compatible_torch.py             # install the matching PyTorch wheel
pip install -e .
```

`--backend auto` is the default. The script looks for `nvidia-smi` or `/dev/kfd` and `amd-smi`/`rocm-smi`. Force a vendor with
`--backend cuda` or `--backend rocm`.

For AMD:

- ROCm itself must already be installed on the host. The script reads its version from `$ROCM_PATH/.info/version`
  (default `/opt/rocm`) and installs the PyTorch wheel from the matching ROCm index.
- Your user must be able to open the GPU devices: add yourself to the `render` and `video` groups, then log in again.
- GPUs that ROCm does not officially support may need `HSA_OVERRIDE_GFX_VERSION` (for example `export HSA_OVERRIDE_GFX_VERSION=11.0.0`
  for some RDNA3 cards). Newer cards such as RDNA4 (R9700 / gfx1201) need a ROCm 7.x build.
- Manual override: `BLOOMBEE_TORCH_SPEC` and `BLOOMBEE_TORCH_INDEX_URL`, or `--torch-spec` and `--index-url`.

Check the install:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip, torch.cuda.get_device_name(0))"
```

`torch.version.hip` is a version string on ROCm and `None` on CUDA.

### Apple Silicon (macOS)

The standard PyTorch wheel already includes MPS, so `install_compatible_torch.py` is not needed.

```bash
/opt/homebrew/bin/python3.11 -m venv ~/venvs/bloombee && . ~/venvs/bloombee/bin/activate
pip install -e .
python -c "import torch; print(torch.backends.mps.is_available())"   # True
```

Set this before starting a worker so operators missing from MPS fall back to the CPU instead of failing:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

---

## 2. Start a swarm

### Bootstrap node (one per swarm)

Run it on any reachable machine. It loads no model and needs no GPU.

```bash
python -m bloombee.cli.run_dht --host_maddrs /ip4/0.0.0.0/tcp/31340 --identity_path bootstrap.id
```

Copy the `--initial_peers /ip4/<IP>/tcp/31340/p2p/Qm...` address it prints. The `<IP>` must be an address the
other machines can reach (LAN IP or public IP, not `127.0.0.1`). Behind NAT, add `--announce_maddrs`.

```bash
export BBSERVER=/ip4/192.0.2.10/tcp/31340/p2p/Qm...
```

### Workers

Run the same command on every machine; the backend is picked up automatically. Each worker hosts `--num_blocks`
consecutive transformer blocks. Together the workers must cover every block of the model.

```bash
# NVIDIA or AMD worker (device autodetected, logs "GPU backend: cuda" or "rocm")
python -m bloombee.cli.run_server meta-llama/Llama-2-7b-hf \
  --initial_peers $BBSERVER --num_blocks 16 --identity_path worker_gpu.id

# Apple Silicon worker (bfloat16 is converted to float16)
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m bloombee.cli.run_server meta-llama/Llama-2-7b-hf \
  --initial_peers $BBSERVER --num_blocks 16 --device mps --torch_dtype float16 --identity_path worker_mac.id
```

Rules of thumb:

- Give each worker its own `--identity_path`.
- Size `--num_blocks` to the device memory. Apple Silicon shares system RAM with the OS, so leave several GB free.
- If `--num_blocks` is omitted, the worker picks a count from its free memory and may take over blocks other workers lack.
- On a client, `MissingBlocksError: No servers holding blocks [...]` means the workers do not cover all blocks of the model.
- Use `--torch_dtype float16` on Apple Silicon; MPS has no bfloat16.
- Tensor parallelism (`--tensor_parallel_devices`) is CUDA/ROCm only.

### Single-machine test (any backend)

```bash
python -m bloombee.cli.run_server TinyLlama/TinyLlama-1.1B-Chat-v1.0 --new_swarm \
  --num_blocks 22 --throughput 1 --skip_reachability_check \
  --host_maddrs /ip4/127.0.0.1/tcp/31337 --identity_path server.id
```

The log shows the swarm address to use as `initial_peers`. TinyLlama has 22 blocks; a smaller `--num_blocks` leaves some
blocks unserved.

---

## 3. Run a client

Clients only need PyTorch, `transformers` and BloomBee. They do not need a GPU. Install the same way as above. On
Linux with no GPU the default `pip` PyTorch wheel is enough.

```python
import torch
from transformers import AutoTokenizer
from bloombee import AutoDistributedModelForCausalLM

name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tok = AutoTokenizer.from_pretrained(name, use_fast=False)
model = AutoDistributedModelForCausalLM.from_pretrained(
    name,
    initial_peers=["/ip4/192.0.2.10/tcp/31340/p2p/Qm..."],
    torch_dtype=torch.float32,
)
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]
out = model.generate(ids, max_new_tokens=8, do_sample=False)
print(tok.decode(out[0]))
```

Or run the benchmark:

```bash
python benchmarks/benchmark_inference.py --model meta-llama/Llama-2-7b-hf \
  --initial_peers $BBSERVER --torch_dtype float32 --seq_len 128
```

The client runs the embeddings and the LM head locally. For models with a very large vocabulary (Qwen3, Gemma-4)
move the client model to the accelerator (`model.to("cuda")` or `model.to("mps")`).

Client and workers do not need to share a dtype; activations are converted as they cross the network.

---

## 4. Environment variables

| Variable | Where | Effect |
|---|---|---|
| `BLOOMBEE_DISABLE_CUDA_GRAPHS=1` | worker | Skip CUDA/HIP graph capture. Use it to debug a ROCm build. Graphs are skipped automatically on MPS and CPU. |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | Apple Silicon worker or client | Run operators that MPS lacks on the CPU. |
| `PYTORCH_HIP_ALLOC_CONF` | ROCm worker | Defaults to `expandable_segments:False` unless you set it. |
| `HSA_OVERRIDE_GFX_VERSION` | ROCm | Needed on some GPUs that ROCm does not officially list. |
| `ROCM_PATH` | install script | ROCm install location (default `/opt/rocm`). |
| `BLOOMBEE_TORCH_SPEC`, `BLOOMBEE_TORCH_INDEX_URL` | install script | Manual PyTorch wheel selection. |

Other switches are listed in [README.environment-switches.md](README.environment-switches.md).

---

## 5. Mixed swarm checklist

1. Install on every machine as in section 1. The BloomBee and `transformers` versions should match across machines.
2. Start one bootstrap node reachable by all machines.
3. Start workers on every machine with the same model name, the same `--initial_peers` and non-overlapping or
   complementary `--num_blocks`. Confirm each worker logs its backend and `Started`.
4. Start a client with the same `initial_peers` and check that it logs `Route found: 0:<N>`.
5. Use `--device` explicitly if a machine has several accelerator types and you want a specific one.

---

## 6. Troubleshooting

- **`torch.cuda.is_available()` is `False` on a GPU host:** the worker logs a diagnostic (driver, ROCm and device
  permissions). On ROCm check `/dev/kfd` permissions and the `render` group; on NVIDIA check `nvidia-smi`.
- **`MissingBlocksError`:** not all blocks are served. Check each worker's log and `--num_blocks`.
- **HF downloads from every worker:** pre-populate `HF_HOME` or use `huggingface-cli download` first.
- **A client process does not exit after printing its result:** the output is complete; stop it with Ctrl-C.
  This was seen on macOS with hivemind's background processes.
- **Tests:** `python -m pytest tests -q --timeout=120`. `tests/test_peft.py`, `tests/test_priority_pool.py` and the
  Mixtral remote-cache tests fail on `main` as well. Avoid `tests/test_flex_llama_gqa_parity.py` without a timeout; it hangs.
