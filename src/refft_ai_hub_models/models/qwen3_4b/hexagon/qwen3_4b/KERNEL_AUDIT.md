# 原语底层 Kernel 审计：VISA vs C++ v0.6.3

结论先说：

> **编排已按 Tile IR 对齐，但多数原语底层 kernel 并没有与 C++ 逐指令一致。**  
> 慢主要来自 **kernel / DMA 重叠 / XOP 默认关 / barrier 税**，不是“少写了某层”。

同机实测：VISA ~13 TPS，C++ cli_fast ~14.3 TPS（gold 日志 20.6 是另一套配置/构建）。

---

## 1. 总表（按 TPS 影响排序）

| 原语 | C++ 实现 | VISA 实现 | 一致？ | 对 TPS |
|------|----------|-----------|--------|--------|
| **LINEAR / ColumnProj** | `RunColumnProjection` + `LinearQ4Int8Fp16Worker` R=8 | `ExecLinearHvxColumnProjRm` R=8 bias-fold | **部分** | **高** |
| **DMA kick / overlap** | `dma_queue_push` + **`dmpoll()`** 立刻开引擎 | `DmaIssueSlot` / `ExecCopy` async **均 `dmpoll()`** | **是** | — |
| **XOP handoff** | multi-tile 末 tile prefetch + `first_tile_resident` + **norm fold** | opcode + **默认 ON**（`REFFT_VM_XOP_PREFETCH/RESIDENT=1`）；v 消费 k XOP；无 norm fold | **近（无 norm fold）** | **中** |
| **Act quant** | `DynamicQuantizeFp16Int8` → **signed i8** + f32 scale | `QUANT U8_PER_TOKEN` → **u8 zp128** + f32 scale | **否** | 中（正确性路径不同） |
| **wscale 布局** | 页内 **fp16**，DMA `(hi-lo)*2` | 页内 **f32**，DMA `nrows*4` | **否** | 低–中 |
| **GEMV 内积** | `vrmpy_VbVb(nibble, act_i8)` | `vrmpy_VubVb(act_u8, nibble)` | **近似**（R=8 ILP 同） | 低 |
| **Collective** | RankBarrier（AllGather/Broadcast） | `COLL` barrier | **语义同**；实现成本可能更高 | 中 |
| **SDPA** | `SdpaFp16` token_major=2 streaming, **q-head column** | `SDPA_U8_I8` **kv-head work unit** | **否** | 中 |
| **SiluMul** | 单 worker f16→f32 silu×mul→f16 | 5 条 VMAP/VZIP | **数值近、发射粗** | 低 |
| **RMS / residual** | HVX worker | RMS_NORM / VZIP ADD | **基本同** | 低 |
| **Launch 模型** | 常驻 SPMD ranks | `LAUNCH_ASYNC`×R + `WAIT` 每 token | **同构** | 低 |

---

## 2. LINEAR kernel 细拆（最大头）

### 2.1 已对齐的部分

| 点 | C++ | VISA RM |
|----|-----|---------|
| 权重 | RM int4 `codes[N][K/2]` zp8 | 同 `pack_projection_row_major` |
| 分片 | `per=ceil(N/R), lo=rank*per` | 同 |
| dual-buffer | floor-even tile into half | 同算法 |
| R-batch | R=8 independent acc | `kBatchR=8` |
| K chunk | 256 | `kKChunk=256` |
| bias-fold | unsigned nibble + 8*act_sum | 同思路 |
| epi 批 | 32 行向量化 *as*wscale | `kEpiRows=32` |

### 2.2 未对齐（会吃周期）

#### A. Activation 类型

```
C++:  int8_t* act     // DynamicQuantize → signed codes, scale = max|x|/127
VISA: uint8_t* act_u8 // U8_PER_TOKEN, zp128
```

- C++：`ActSumInt8` + `RowDotQ4Uint8BatchedRows(..., int8_t* act)`
- VISA：`ActSumU8` + `RowDotQ4U8BiasFold(..., uint8_t* act)` + 页内 `sums i32`（128×signed_w 行和）

数值可各自自洽，但 **不是同一套 quant kernel**；C++ 的 i8 act 与 vrmpy_VbVb 是 gold 调过的路径。

#### B. wscale 类型

```
C++:  __fp16* wscale   // DMA 2B/row；epi: Fp16ToFp32Low
VISA: float*  wscale   // DMA 4B/row；epi: 直接 f32 load
```

影响：sideband DMA 量 2×，epi 指令不同。

#### C. DMA 引擎 kick — **已对齐**

`DmaIssueSlot` / `ExecCopy` async / `ExecCopy2dAsync` 在 `dma_queue_push` 后均 `dmpoll()`；
RM 主循环节奏与 C++ 一致：`wait → [XOP] → dmpoll → compute → issue t+2 → dmpoll`。

#### D. XOP / first_tile_resident — **默认 ON，链对齐**

| | C++ | VISA 默认 |
|--|-----|-----------|
| 何时 XOP | multi-tile 且 last tile（producer） | last tile（**含 single-tile**，更激进） |
| 消费链 | q→k→v；o→gate→up→down→next.q | **同**（v 现消费 k XOP） |
| norm fold | o→gate / down→next 折 γ DMA | **无**（γ 开局 parent DMA） |

gate/down 常是 **n_tiles=2**：XOP 覆盖 MLP 冷 DMA。`REFFT_VM_XOP_PREFETCH=0` / `REFFT_VM_XOP_RESIDENT=0` 可关。

#### E. 典型 tile 数（half≈1.5 MiB, thr=4）

| proj | nrows/rank | n_tiles | tile0 约 |
|------|----------:|--------:|---------:|
| q | 1024 | **1** | 1.25 MiB |
| k/v | 256 | **1** | 0.3 MiB |
| o | 640 | **1** | 1.25 MiB |
| gate/up | 2432 | **2** | 1.5 MiB |
| down | 640 | **2** | 1.5 MiB |

→ MLP 两跳 **最吃 XOP**；默认关 XOP 时 gate/up/down 每层多付冷 DMA。

---

## 3. 其它原语

### Collective

- C++：SPMD RankBarrier，极轻  
- VISA：`COLL` 在 launch 组上同步；**每层 ~15 次 × 36 ≈ 540 次**  
- 若 coll 实现有全局锁 / 忙等不对称，会直接加 ms

### SDPA

- C++：`SdpaFp16` + int8 KV streaming，`shard_mode=column` 在 **q-heads**  
- VISA：`SDPA_U8_I8` 按 **kv_head** 切 work  
- 不是同一 kernel；decode 每层一次，量级可能 0.5–1 ms/层量级差异

### Silu

- C++：一条 `SiluMulFp16` worker  
- VISA：5 条 vector 指令（convert/silu/convert/mul/convert）  
- 相对 LINEAR 小，但 36 层可积

### Launch

- C++ ranks 进程内常驻  
- VISA 每 token `LAUNCH_ASYNC`×4 + `WAIT`（同构但有一次 fork/join 税）

---

## 4. 为何“编排对齐了还是慢”

```
墙钟 decode ≈ max(GEMV, DMA) + barrier + SDPA + glue
```

| 因子 | 估算 |
|------|------|
| LINEAR 与 C++ 同 R=8，但 **无 dmpoll 重叠 + 无 XOP** | 每层 gate/up/down 多暴露 DMA |
| **540× barrier** | 累计 ms 级 |
| SDPA 非 gold streaming 路径 | 每层固定税 |
| 同机 C++ 已是 ~14.3 不是 20.6 | 设备/构建上限接近 |

**不是**“少了一层 norm”，而是 **kernel 与 DMA 流水没有复刻 gold**。

---

## 5. 要对齐到 C++ kernel 必须改什么（按优先级）

1. **`DmaIssueSlot` 后 `dmpoll()`**（对齐 C++ kick）— 让 dual-buffer 真重叠  
2. **修 XOP first_resident bitexact 后默认开** — 尤其 gate/up/down multi-tile  
3. **可选：act 改 signed i8 + wscale f16** — 与 `LinearQ4Int8Fp16Worker` 同路径  
4. **SDPA 对齐 streaming + q-head column**（或证明 kv-head 等价且等速）  
5. **收紧 coll 实现 / 合并无数据移动的 barrier 批**（仅在不破坏 stall 语义时）

---

## 6. 代码锚点

| 侧 | 文件 |
|----|------|
| C++ GEMV | `refft-v0.6.3/.../interpreter.cc` `RunColumnProjection` + `LinearQ4Int8Fp16Worker` |
| C++ quant | `DynamicQuantizeFp16Int8Worker` → i8 |
| VISA GEMV | `htp_native_linear_hvx_column_rm.h` `ExecLinearHvxColumnProjRm` |
| VISA DMA | `htp_native_linear_hvx_column.h` `DmaIssueSlot`（**无 dmpoll**） |
| VISA 编排 | `decode_cli_fast_v063.py` |

---

## 7. 一句话

> 编排原语顺序已经按 C++ 拆好了；  
> **慢是因为 LINEAR/DMA/XOP/SDPA 的底层 kernel 与 C++ 仍有多处不一致**  
> （尤其 **DMA 不 kick、XOP 默认关、act/wscale 类型不同**）。  
> 要冲同机 C++ ~14+ 乃至 gold ~20，必须改 **VISA engine kernel**，不是再改一层 Python for 循环。
