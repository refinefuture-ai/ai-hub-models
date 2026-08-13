# C++ AppendLayer → VISA Tile IR 基础原语拆解

目标：把 v0.6.3 `lfm2_5_vl_3b_cli_fast` 的 decode 编排 **完整** 表达成  
VISA Tile IR 的 **DMA / control / compute / collective / launch** 五类原语序列。  
Python `decode_cli_fast_v063` 只应是这套原语的合法发射器，不能再发明第三套语义。

---

## 0. 两套 ISA 的对应关系

### 0.1 C++ DSP VM（legacy）— 粗粒度

| 类 | C++ opcode | 语义 |
|----|------------|------|
| **DMA** | `kDspVmOpSubmitDma` / `WaitDma` / `DmaIn` | 权重/激活搬 VTCM |
| **Compute** | `kDspVmOpCompute` + `consumer_kind` | 一个 fused 消费算子 |
| **Collective** | `kDspVmOpCollective` (Broadcast/AllGather/…) | SPMD 同步 / 交换 |
| **Control** | `kDspVmOpLoopBegin/End` | 按 token 循环 decode |
| **Async** | `AsyncCompute` / `JoinCompute` | worker pool（非 TP 路径） |

`LinearColumnProj` / `RmsNorm` / `SiluMul` / `Sdpa` 在 C++ 侧都是 **一个 Compute 节点**；  
其 **内部** 仍是 dual-buffer DMA + HVX compute 环（interpreter 内联，不出现在 program 流里）。

### 0.2 VISA Tile IR — 可显式展开的原语

| 类 | Opcode 段 | 代表指令 |
|----|-----------|----------|
| **control** | `0x00xx` | `HALT` `LOOP` `JMP` `BR_*` |
| **DMA / move** | `0x02xx` | `DMA_ASYNC` `DMA_WAIT` `MEMCPY` `DMA_ASYNC_2D` |
| **layout** | `0x03xx` | `PACK_*`（decode 主路径不用） |
| **vector / scalar** | `0x04xx` | `VMAP` `VZIP` `LOAD_GPR` `GPR_*` |
| **quant** | `0x06xx` | `QUANT`（U8_PER_TOKEN 等） |
| **compute fused** | `0x07xx` | `RMS_NORM` `LINEAR_HVX_COLUMN_PROJ_RM` `SDPA_U8_I8` `LM_HEAD_*` |
| **sync / launch** | `0x08xx` | `LAUNCH_ASYNC` `LAUNCH_WAIT` `COLL` `BARRIER` `FENCE_*` |

**原则：**

1. **Collective / Launch / Control / 跨 op 的 DMA** 必须在 Tile IR 流里 **显性** 出现。  
2. **算子内部 dual-buffer DMA** 可以封装在 fused compute 里（与 C++ `LinearColumnProj` 一致），但 contract 必须写清（见 §2）。  
3. **谁跑（Replicated vs Column）** 在 C++ 是 `shard_mode`；在 VISA 是  
   - `LAUNCH` 多 rank 长 pipeline +  
   - rank body 内 `if rank==0`（Replicated）或 `if sh`（Column 切片）。

---

## 1. 五类原语（Tile IR 词汇表）

### 1.1 DMA

| 原语 | Tile IR | 用途 |
|------|---------|------|
| 异步搬 | `DMA_ASYNC(h, dst, src)` | IO/weight → Scratch；XOP 权重 strip/tile0 |
| 等 handle | `DMA_WAIT(h)` | 消费前 drain |
| 同步搬 | `MEMCPY(dst, src)` | KV 写 DDR、act_scale 进 workspace |
| 索引写 | `MEMCPY` + `index_last` / `LOAD_GPR` 改 offset | KV store 到 `cache[pos]` |
| 2D | `DMA_ASYNC_2D` | 非 decode 主路径 |

**C++ 对照：** `SubmitDma`/`WaitDma`/`DmaWeightChunk`/`DmaVtcmToActivation`/`WithKvStore`。

### 1.2 Control / bookkeeping

| 原语 | Tile IR | 用途 |
|------|---------|------|
| 标量 | `LOAD_GPR` `GPR_MUL` `LOAD_GPR_MEM` | pos、KVOFF、softmax scale |
| 循环 | C++ `LoopBegin/End`；VISA parent 每 token 一次 `prog_run` | decode 外层 |
| 停 | `HALT` | program 结束 |

### 1.3 Compute（fused = 仍是一条 Tile IR，内部可含 DMA 环）

| 语义 | Tile IR | 内部（对标 C++ interpreter） |
|------|---------|------------------------------|
| RMSNorm | `RMS_NORM` / `emit_rmsnorm_loop` | 纯 HVX，无 DMA |
| Quant | `QUANT` U8_PER_TOKEN | 纯 compute |
| Column GEMV | `LINEAR_HVX_COLUMN_PROJ_RM` | dual-buffer weight DMA + R=8 vrmpy + epi；可选 XOP |
| Head norm | RMS_NORM over heads | 纯 compute |
| RoPE | rope emit (`VMAP`/专用) | 纯 compute |
| SDPA | `SDPA_U8_I8` | 内部 KV 读 + softmax；工作分片 |
| SiluMul | `VMAP CONVERT/SILU` + `VZIP MUL` | ≡ C++ SiluMulFp16Worker |
| Residual | `VZIP ADD` f16 | ≡ AddFp16 |
| LM head | `LM_HEAD` + argmax | dual-buffer codes |

### 1.4 Collective

| C++ | Tile IR `COLL` kind | 何时 |
|-----|---------------------|------|
| `Broadcast` (AppendTpBroadcast) | `COLL` Barrier（共享写后 fence）或 Broadcast | 每个 “act 发布 / residual 发布” |
| `AllGather` after LinearColumnProj | `COLL` Barrier（列切片已写共享 buffer） | 每个 colproj 后 |

> 共享 VTCM 上列切片写完后的 AllGather ≡ **RankBarrier only**（C++ `AllGather` 实现亦如此）。  
> Tile IR 用 `coll_barrier()` 表达；若未来私有 IoHead 需真 gather，改 `COLL_ALLGATHER`。

### 1.5 Launch

| 原语 | Tile IR | 用途 |
|------|---------|------|
| 提交 rank 体 | `LAUNCH_ASYNC` × R | 每 rank 一条 **全模型长 pipeline** |
| 汇合 | `LAUNCH_WAIT` (all) | 等价 C++ 持久 SPMD ranks 跑完本 token 的 layer 链 |

C++：`CreateDecode` 里 R 个 rank **常驻** 同一 instruction stream。  
VISA：`launch_group([r0..rR-1], wait=all)` 一次，body 内 `for layer` — **同构**。

---

## 2. 复合节点的内部展开（必须写进 contract）

### 2.1 `LinearColumnProj` / `LINEAR_HVX_COLUMN_PROJ_RM`

**对外（program 流）= 1 条 fused compute**，对内：

```
// AP 侧先：
LOAD_GPR(sums_off)
LOAD_GPR(wscale_off)
[optional] LOAD_GPR(xop_base); LOAD_GPR(xop_pack)

// fused 内（DSP）：
DMA_ASYNC sideband sums, wscale
if first_resident:
  WAIT xop_handle          // 消费上一条 XOP
else:
  DMA_ASYNC tile0 → half[rh]
if n_tiles >= 2:
  DMA_ASYNC tile1 → half[rh^1]
for t in 0..n_tiles-1:
  WAIT half[t]
  if xop && t == last:
    DMA_ASYNC next_tile0 → free_half   // XOP producer
  HVX R=8 GEMV + f32 scale epi → y[r0:]
  if t+2 < n_tiles: DMA_ASYNC tile[t+2]
```

**Tile IR 层不得再拆成“每个 strip 一条 MMA”**（那是另一条路径）；  
与 C++ 一样：**一条 fused = 一整次 N-shard 投影**。

### 2.2 XOP 跨 op 交接

| 角色 | C++ | Tile IR |
|------|-----|---------|
| Producer | 本 op 最后 tile 期间 `prefetch_next_*` | fused 内 `kLinHvxColXopNext` |
| Consumer | `first_tile_resident` + `pf_resident_half_` | `first_resident` + `resident_half_b` |
| 同步 | 同 rank FIFO DMA wait | `DmaWaitSlot(kHXop)` |

开关：`REFFT_VM_XOP_PREFETCH` + `REFFT_VM_XOP_RESIDENT`。

### 2.3 Replicated vs Column（不是 opcode，是 **发射谓词**）

| C++ | Tile IR 发射 |
|-----|----------------|
| Replicated | 仅 `rank==0` 的 pipeline 发射该 compute |
| Column | 仅 `sh = ceil_shard(N,R,rank)` 非空时发射；输出写 `out[lo:hi]` |
| Collective | **所有** rank 发射 `COLL` |

---

## 3. CreateDecode 外壳 → Tile IR

```
# Parent (rank world 尚未启动)
DMA_ASYNC  resid ← io.hidden
DMA_ASYNC  norms ← io.gammas
DMA_ASYNC  rope  ← io.rope[pos]
LOAD_GPR_MEM POS ← io.pos
DMA_WAIT ×3
LOAD_GPR / GPR_MUL → KVOFF, SCOFF
LOAD_GPR_F32 softmax_scale

LAUNCH_ASYNC r0..r3  body=AppendLayer×L   # 长 pipeline
LAUNCH_WAIT all

# Parent again
RMS_NORM final
LM_HEAD + argmax
DMA_ASYNC io.token ← tok
HALT
```

C++ 对应：`LoopBegin` 包一层 token；VISA 每次 `prog_run` = 一个 token。

---

## 4. 单层 AppendLayer 展开成 Tile IR 序列

下列每行 = **program 中可见的一条（或一组同构）原语**。  
`[R0]` = 仅 rank0 发射；`[C]` = 列分片；`[A]` = 全 rank。

```
# --- phase A: prep (Replicated) ---
[R0]  RMS_NORM          normed ← resid, γ_in
[R0]  QUANT             act_in  ← normed          # U8_PER_TOKEN planar
[A]   COLL_BARRIER                                # ≡ Broadcast

# --- phase B: QKV ColumnParallel + AG ---
[C]   LINEAR_HVX_COLUMN_PROJ_RM  q[lo:hi]  act=act_in  + XOP→k
[A]   COLL_BARRIER                                # ≡ AllGather q
[C]   LINEAR_HVX_COLUMN_PROJ_RM  k[lo:hi]  + XOP→v
[A]   COLL_BARRIER
[C]   LINEAR_HVX_COLUMN_PROJ_RM  v[lo:hi]
[A]   COLL_BARRIER

# --- phase C: head norm / rope ---
[C]   RMS_NORM (per-head)  q heads
[R0]  RMS_NORM (per-head)  k all
[C]   ROPE                 q heads
[R0]  ROPE                 k all

# --- phase D: KV store ---
[R0]  QUANT k,v → kq/vq
[R0]  MEMCPY  cache.k[pos] ← kq.codes     # + index_last / KVOFF
[R0]  MEMCPY  cache.ks[pos] ← kq.scales
[R0]  MEMCPY  cache.v[pos] / vs

# --- phase E: SDPA ---
[C]   SDPA_U8_I8   attn ← q, cache  (work = kv_head shard)
[A]   COLL_BARRIER                                # sdpa_barrier

# --- phase F: o_proj ---
[R0]  QUANT  act_o ← attn
[A]   COLL_BARRIER                                # Broadcast before o
[C]   LINEAR_HVX_COLUMN_PROJ_RM  o[lo:hi]  act=act_o  + XOP→gate
[A]   COLL_BARRIER
[C]   VZIP_ADD  resid[lo:hi] += o[lo:hi]
[A]   COLL_BARRIER                                # resid_publish

# --- phase G: post-attn ---
[R0]  RMS_NORM  post ← resid, γ_post
[R0]  QUANT     act_mlp ← post
[A]   COLL_BARRIER

# --- phase H: MLP ---
[C]   LINEAR_HVX_COLUMN_PROJ_RM  gate[lo:hi]  + XOP→up
[A]   COLL_BARRIER
[C]   LINEAR_HVX_COLUMN_PROJ_RM  up[lo:hi]    + XOP→down
[A]   COLL_BARRIER
[C]   VMAP/VZIP  silu(gate)*up → h_f16[lo:hi]  # ≡ SiluMulFp16
[A]   COLL_BARRIER                                # silu_publish
[R0]  QUANT  silu_q ← h_f16
[A]   COLL_BARRIER
[C]   LINEAR_HVX_COLUMN_PROJ_RM  down[lo:hi]  act=silu_q  + XOP→next.q
[A]   COLL_BARRIER
[R0]  VZIP_ADD  resid += down   # 全 H，Replicated！
[A]   COLL_BARRIER                                # hidden_publish
```

**计数（36 层）粗量：**

| 原语类 | 每层约 | ×36 |
|--------|------:|----:|
| fused LINEAR_RM | 7 | 252 |
| COLL_BARRIER | ~15 | ~540 |
| QUANT | 5 | 180 |
| RMS/ROPE/SDPA/SILU/ADD | ~10 | ~360 |
| DMA（parent + KV store） | 少量 + fused 内 | — |

---

## 5. 与 C++ program 流的一一映射表

| # | C++ 节点名 | C++ ISA | Tile IR 原语流 |
|---|------------|---------|----------------|
| 1 | input_layernorm | Compute RmsNormFp16 | `[R0] RMS_NORM` |
| 2 | input_layernorm.quant | Compute DynamicQuantize | `[R0] QUANT` |
| 3 | Broadcast | Collective Broadcast | `[A] COLL_BARRIER` |
| 4 | q_proj.ColumnParallelLinear | Compute LinearColumnProj + XOP | `[C] LINEAR_RM` (+内 XOP) |
| 4b | (emit_allgather) | Collective AllGather | `[A] COLL_BARRIER` |
| 5–6 | k/v 同 q | 同 | 同 |
| 7 | q_norm | Compute RmsNormHead column | `[C] RMS_NORM heads` |
| 8 | k_norm | Compute RmsNormHead **Replicated** | `[R0] RMS_NORM heads` |
| 9–10 | q/k rope | Compute RopeFp16 | `[C]/[R0] ROPE` |
| 11 | KV store | Compute Quant + DmaVtcmToAct | `[R0] QUANT` + `MEMCPY`×4 |
| 12 | HeadParallelSDPA | Compute SdpaFp16 column | `[C] SDPA_U8_I8` |
| 13 | sdpa_barrier | Collective Broadcast | `[A] COLL_BARRIER` |
| 14 | attn_quant | Compute DynamicQuantize | `[R0] QUANT` |
| 15 | Broadcast | Collective | `[A] COLL_BARRIER` |
| 16 | o_proj | LinearColumnProj + XOP | `[C] LINEAR_RM` + AG |
| 17 | o_residual | AddFp16 column | `[C] VZIP_ADD` |
| 18 | resid_publish | Collective | `[A] COLL_BARRIER` |
| 19–20 | post_norm + quant | Replicated | `[R0] RMS` + `QUANT` |
| 21 | Broadcast | Collective | `[A] COLL_BARRIER` |
| 22–23 | gate/up | LinearColumnProj | `[C] LINEAR_RM` + AG each |
| 24 | silu | SiluMulFp16 column | `[C] VMAP×3 + VZIP` |
| 25–27 | silu_publish / quant / bcast | Collective + Replicated | barrier + `[R0] QUANT` + barrier |
| 28 | down | LinearColumnProj + XOP next.q | `[C] LINEAR_RM` + AG |
| 29 | down_residual | AddFp16 **Replicated** | `[R0] VZIP_ADD full H` |
| 30 | hidden_publish | Collective | `[A] COLL_BARRIER` |

---

## 6. Python 发射器职责（只能做这些事）

`decode_cli_fast_v063.py` **不是** “另一种编排”，而是：

1. 按 §3 发射 parent DMA + `launch_group`  
2. 按 §4 在每个 rank body 里按表发射 Tile IR  
3. 用 `if is_r0` / `if sh` 实现 Replicated / Column（§2.3）  
4. 权重 layout / page offset 来自 modeling pack（RM decode）

禁止：

- 私有 act 复制冒充 Broadcast（已改掉）  
- 合并多个 AllGather 成一个（会改变 stall 点）  
- 把 Linear 再拆成 AP 侧多条 DMA+MMA（除非整条路径换 contract）

---

## 7. 验收

| 检查项 | 方法 |
|--------|------|
| 原语顺序 | `APPENDLAYER_SCHEDULE.md` + 本节 §4 对照 program dump |
| Replicated | rank≠0 无 input_norm/quant/silu_quant/down_resid |
| Column AG | 每个 LINEAR_RM 后紧跟 `COLL_BARRIER` |
| Launch | 仅 1 次 `LAUNCH_WAIT` 包 36 层 |
| 数值 | golden 序列 `I am Qwen, a large-scale` |
| XOP | 可选；完整 C++ 需 PREFETCH+RESIDENT 都开且 bitexact |

---

## 8. 一句话

> **C++ AppendLayer = SPMD ranks 上的  
> `DMA* · Compute* · Collective*` 交错流；  
> VISA 用 Tile IR 的 `DMA_*` / fused `0x07xx` / `COLL` / `LAUNCH_*` 原样承载，  
> 不另造编排语义。**
