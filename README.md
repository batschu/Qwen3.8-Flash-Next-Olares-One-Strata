# Qwen3.8-Flash-Next on Olares One (Strata + DFlash2 + 1M Context)

Run **Qwen3.8-Flash-Next** (`UD-IQ4_XS` or `UD-Q3_K_XL`) locally on a single **Olares One** (Intel Core Ultra 9 275HX, RTX 5090 Laptop GPU 24 GB VRAM, 96 GB DDR5) with **Strata 0.1.70**, **DFlash2 speculative drafting**, **P-core pinned hybrid CPU/GPU expert streaming**, and **1M token context via INT8 KV streaming**.

> **Lab note:** Every number below was measured on real hardware on November 28, 2026 — no cherry-picking, no synthetic extrapolations.

---

## Hardware & Environment

| Component | Spec |
|---|---|
| Machine | **Olares One** (single node) |
| CPU | Intel Core Ultra 9 275HX (8 P-cores + 16 E-cores) |
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU (24 GB GDDR7, Blackwell `sm_120`, 175 W EC Perf Mode) |
| System RAM | 96 GB DDR5 (~91 GiB usable) |
| OS / Driver | Ubuntu 26.04.1 LTS · NVIDIA Driver `595.99.02` |
| Engine | **Strata `0.1.70`** (with `sm_120` Blackwell perf optimizations enabled) |

---

## Measured Benchmarks (Single Olares One)

### Decode Throughput (DFlash2 Speculative Decoding, Greedy `t=0`)

| Configuration | Quant Size | Mean Decode | Prompt A (Prose) | Prompt B (Mixed) | Prompt C (Code/Struct) | Draft Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| **Strata `UD-Q3_K_XL`** (`--spec 6 --draft-conf 0.55`) | 57 GB | **108.8 tok/s** | 85.1 tok/s | 99.4 tok/s | **141.8 tok/s** | 70.6% |
| **Strata `UD-IQ4_XS`** (`--spec 6 --draft-conf 0.75`) | 88 GB | **97.6 tok/s** | 78.5 tok/s | 93.5 tok/s | **120.8 tok/s** | 79.4% |
| **Strata `UD-IQ4_XS`** (`--spec 6 --draft-conf 0.55`, Gumbel) | 88 GB | **96.5 tok/s** | 77.9 tok/s | 91.7 tok/s | 119.9 tok/s | 77.4% |
| **Strata `UD-IQ4_XS`** (Production 1M baseline `51a`) | 88 GB | **94.1 tok/s** | 78.0 tok/s | 85.5 tok/s | 118.7 tok/s | 71.7% |
| *Reference: `llama.cpp-avalon` `UD-Q3_K_XL`* | 57 GB | *80.1 tok/s* | *58.7 tok/s* | *88.1 tok/s* | *93.6 tok/s* | *74.0%* |
| *Warning: Strata with E-cores enabled (`53a`)* | 88 GB | *41.2 tok/s* | *34.6 tok/s* | *38.0 tok/s* | *51.1 tok/s* | *70.9%* |

### Long-Context Prefill (`UD-IQ4_XS`, 1M Context Window, INT8 KV Streaming)

| Prompt Length | Read Time | Prefill Speed | Decode Expert Cache Hit |
|---:|---:|---:|---:|
| **25,763 tokens** | 6.68 s | **3,855.3 tok/s** | ~78% |
| **290,069 tokens** | 83.48 s | **3,474.7 tok/s** | 59.2% (39.0 tok/s decode @ 290K) |

---

## Key Tuning Findings (Don't Skip These)

1. **Pin to P-cores (`0-7`) ONLY**: Letting Strata's worker pool spill onto Intel E-cores cuts throughput more than in half (**94.1 tok/s → 41.2 tok/s**). Always launch with `taskset -c 0-7` and `--pool-affinity p-cores --pool-workers 7`.
2. **Unlock 175 W GPU TGP on Olares One**: Install [`configs/olares-perfmode.service`](configs/olares-perfmode.service) to write the EC performance registers (`outb 0x302 0x60` and `outb 0x303 3`) at boot.
3. **1M Context in 24 GB VRAM**: Combine `--kv int8 --kv-resident 32768 --max-context 1048576 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144` so the hot 32K KV window stays in GPU VRAM while long history streams cleanly from 96 GB DDR5.
4. **DFlash2 Confidence Threshold**: `--draft-conf 0.55` is a solid daily-driver default; bumping to `0.75` reached **97.6 tok/s** mean with **79.4%** acceptance on `UD-IQ4_XS`.

---

## Files Included

- [`configs/olares-perfmode.service`](configs/olares-perfmode.service) — Unlocks 175 W EC performance mode on Olares One
- [`configs/strata-flash-next.json`](configs/strata-flash-next.json) — Production Strata config (`UD-IQ4_XS`, DFlash2, 1M YaRN + INT8 KV streaming)
- [`configs/run-flash-next.sh`](configs/run-flash-next.sh) — P-core pinned launch wrapper (`taskset -c 0-7`)
- [`configs/strata-flash-next.service`](configs/strata-flash-next.service) — systemd service unit exposing an OpenAI-compatible API on `:8080`

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into **Claude Code**, **Codex**, or **Hermes** running on your Olares One (or via SSH):

```text
Set up Qwen3.8-Flash-Next (UD-IQ4_XS + DFlash2 + 1M context KV streaming) on this Olares One (Intel Core Ultra 9 275HX, RTX 5090 Laptop 24 GB, 96 GB DDR5, Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen3.8-Flash-Next-Olares-One-Strata

Steps:
1. Install and enable configs/olares-perfmode.service (requires outb / ioperm tooling) to unlock the 175 W EC performance profile, and verify nvidia-smi reports up to 175 W power capability.
2. Verify Strata 0.1.70 is installed under /opt/strata (engine + control + packed UD-IQ4_XS tokenizer/metadata) and the Qwen3.8-Flash-Next UD-IQ4_XS GGUF shards + DFlash2 pack exist under /srv/models/Qwen3.8-Flash-Next-GGUF/.
3. Generate an API key at /etc/llama/api-key (chmod 600, owned by the service user) if not already present.
4. Install configs/strata-flash-next.json to /etc/llama/strata-flash-next.json, configs/run-flash-next.sh to /opt/strata/run-flash-next.sh (chmod +x), and configs/strata-flash-next.service to /etc/systemd/system/.
5. Make sure taskset -c 0-7 and --pool-affinity p-cores --pool-workers 7 are preserved (never schedule workers on E-cores).
6. Enable and start strata-flash-next.service, wait for http://127.0.0.1:8080/health, and run a smoke test completion against /v1/chat/completions to confirm DFlash2 drafting and tok/s.
```

---

**More recipes & benchmarks:** [batschu.com](https://batschu.com) · **X:** [@ZWc2i569131](https://x.com/ZWc2i569131)
