# Qwen3.8-Flash-Next on Olares One (Strata + DFlash2 + 1M Context)

Run **Qwen3.8-Flash-Next** (`UD-IQ4_XS` or `UD-Q3_K_XL`) locally on a single **Olares One** (Intel Core Ultra 9 275HX, RTX 5090 Laptop GPU 24 GB VRAM, 96 GB DDR5) with **[Strata](https://github.com/Niko1221/Strata) `0.1.70`**, **DFlash2 speculative drafting**, **P-core pinned hybrid CPU/GPU expert streaming**, and **1M token context via INT8 KV streaming**.

> **Lab note:** Every number below was measured on real hardware on November 28, 2026 — no cherry-picking, no synthetic extrapolations. Full write-up at **[batschu.com/recipes/qwen3.8-flash-next-olares-one/](https://batschu.com/recipes/qwen3.8-flash-next-olares-one/)**.

---

## Hardware & Environment

| Component | Spec |
|---|---|
| Machine | **Olares One** (single node) |
| CPU | Intel Core Ultra 9 275HX (8 P-cores + 16 E-cores) |
| GPU | NVIDIA GeForce RTX 5090 Laptop GPU (24 GB GDDR7, Blackwell `sm_120`, 175 W EC Perf Mode) |
| System RAM | 96 GB DDR5 (~91 GiB usable) |
| OS / Driver | Ubuntu 26.04.1 LTS · NVIDIA Driver `595.99.02` |
| Engine | **[Strata](https://github.com/Niko1221/Strata) `0.1.70`** (with `sm_120` Blackwell perf optimizations enabled) |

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

## Step-by-Step Setup (Fresh Olares One)

### 1. Unlock 175 W GPU TGP on Olares One
Install `ioport` (provides `/usr/bin/outb`) and enable the EC performance-mode unit:

```bash
sudo apt-get update && sudo apt-get install -y ioport curl jq
sudo cp configs/olares-perfmode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service
```

### 2. Install Strata + Model Weights + DFlash2 Pack
Install [Strata](https://github.com/Niko1221/Strata) (carries its own bundled Python 3.12 runtime and fetches the signed Blackwell `sm_120` engine + model pack):

```bash
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh
sh install.sh
```

Place or symlink the Strata distribution under `/opt/strata` (`engine/` + `control/` + `pack_ud_iq4xs/`), and download the `Qwen3.8-Flash-Next` GGUF shards (`UD-IQ4_XS` 4-shard GGUF or `UD-Q3_K_XL`) plus the DFlash2 drafter (`qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`) under `/srv/models/Qwen3.8-Flash-Next-GGUF/`.

> Tip: Running `strata launch` interactively once can download the engine, pack the tokenizer/metadata, and fetch the tuned DFlash2 drafter (`0.34 GB`) automatically.

### 3. Create API Key & Install Production Configs

```bash
sudo mkdir -p /etc/llama /var/log/llama-flash-next
sudo chown -R "$USER:$USER" /var/log/llama-flash-next

# Generate a random bearer token if you don't already have one
if [ ! -f /etc/llama/api-key ]; then
  openssl rand -hex 24 | sudo tee /etc/llama/api-key > /dev/null
  sudo chown "$USER:$USER" /etc/llama/api-key
  sudo chmod 600 /etc/llama/api-key
fi

sudo cp configs/strata-flash-next.json /etc/llama/strata-flash-next.json
sudo cp configs/run-flash-next.sh /opt/strata/run-flash-next.sh
sudo chmod +x /opt/strata/run-flash-next.sh
sudo cp configs/strata-flash-next.service /etc/systemd/system/strata-flash-next.service
```

*(If your Linux username is not `olares`, update `User=` and `Group=` in `/etc/systemd/system/strata-flash-next.service`.)*

### 4. Start & Verify

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now strata-flash-next.service
bash scripts/smoke-test.sh
```

---

## Key Tuning Findings (Don't Skip These)

1. **Pin to P-cores (`0-7`) ONLY**: Letting Strata's worker pool spill onto Intel E-cores cuts throughput more than in half (**94.1 tok/s → 41.2 tok/s**). Always keep `taskset -c 0-7` and `--pool-affinity p-cores --pool-workers 7`.
2. **1M Context in 24 GB VRAM**: Combine `--kv int8 --kv-resident 32768 --max-context 1048576 --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 262144` so the hot 32K KV window stays in GPU VRAM while long history streams cleanly from 96 GB DDR5.
3. **DFlash2 Confidence Threshold**: `--draft-conf 0.55` is a solid daily-driver default; bumping to `0.75` reached **97.6 tok/s** mean with **79.4%** acceptance on `UD-IQ4_XS`.

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into **Claude Code**, **Codex**, or **Hermes** running on your Olares One (or via SSH):

```text
Set up Qwen3.8-Flash-Next (UD-IQ4_XS + DFlash2 + 1M context KV streaming) on this Olares One (Intel Core Ultra 9 275HX, RTX 5090 Laptop 24 GB, 96 GB DDR5, Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen3.8-Flash-Next-Olares-One-Strata

Steps:
1. Install ioport (apt-get install -y ioport) and enable configs/olares-perfmode.service to unlock the 175 W EC performance profile.
2. Verify Strata 0.1.70 (https://github.com/Niko1221/Strata) is installed under /opt/strata and the Qwen3.8-Flash-Next UD-IQ4_XS GGUF shards + DFlash2 pack exist under /srv/models/Qwen3.8-Flash-Next-GGUF/.
3. Generate an API key at /etc/llama/api-key (chmod 600) if not already present.
4. Install configs/strata-flash-next.json to /etc/llama/strata-flash-next.json, configs/run-flash-next.sh to /opt/strata/run-flash-next.sh (chmod +x), and configs/strata-flash-next.service to /etc/systemd/system/.
5. Preserve taskset -c 0-7 and --pool-affinity p-cores --pool-workers 7 (E-cores cut throughput in half).
6. Enable and start strata-flash-next.service and run scripts/smoke-test.sh to confirm health and decode speed.
```

---

**More recipes & benchmarks:** [batschu.com](https://batschu.com) · **X:** [@ZWc2i569131](https://x.com/ZWc2i569131)
