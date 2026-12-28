// ============================================================================
// npudefs.s - what npu.s and nattn.s share: the driver's flags, the buffer
// descriptors, the register lists, npa_task's parameters (npa_*: npu.s)
// ============================================================================
        .equ NPU_MEM_PAGES,     0x403           // NON_CONTIGUOUS | CACHEABLE |
                                                // IOMMU_LIMIT_IOVA_ALIGNMENT
        .equ NPU_MEM_UNCACHED,  0               // contiguous, mapped uncached
        .equ NPU_MEM_KMAP,      8               // and mapped in the kernel (task table)
        .equ NPU_MEM_LEAST,     0x40000         // bytes of a buffer (npu_alloc)
        .equ NPU_JOB_FLAGS,     5               // PC mode | ping-pong (blocking)
        .equ NPU_TASK_OPS,      126             // 64-bit ops of a task's register list
        .equ NPU_TASK_BODY,     122             // without the 4 ops of the PC tail
        .equ NPU_TASK_STRIDE,   1024            // bytes between register lists
        .equ NPU_CHAIN_AMOUNT,  62              // (body + 4 + 1) / 2 - 1, as the driver
                                                // sets it for the first task
        .equ NPU_OP_EW_CFG,     75              // ops of the template: DPU_EW_CFG,
        .equ NPU_OP_RDMA,       104             // the 18 of the DPU RDMA

        // buffer descriptors
        .equ NB_PTR,    0
        .equ NB_OBJ,    8
        .equ NB_DMA,    16
        .equ NB_SIZE,   24
        .equ NB_HANDLE, 32
        .equ NB_SZ,     40
        .equ NB_IN,     0                       // inputs of a pass
        .equ NB_OUT,    40                      // outputs of a pass
        .equ NB_RC,     80                      // register lists
        .equ NB_TASK,   120                     // task table
        .equ NB_ATT,    160                     // attention: Q, O^T, P, scores
        .equ NB_DSZ,    200                     // the five of a slot in a domain

        // the attention (npa_*): a half of a pass in a slot
        .equ NPA_PT,    1024                    // positions of a QK^T task, at most
        .equ NPA_KP,    1024                    // positions of a part of P V (npa_half)
        .equ NPA_MIN_WORK, 40000                // a pass in one piece below: its
                                                // attention on the threads (npa_pass)
        .if     NPA_PT != 1024 || NPA_KP != 1024
        .error  "npa_setup and npa_half divide by NPA_PT and NPA_KP with shifts"
        .endif
        .equ NG_N,      0                       // tokens of the half
        .equ NG_T0,     8                       // its first token in the pass
        .equ NG_A0,     16                      // its first position
        .equ NG_MQ,     24                      // tokens rounded up to 16
        .equ NG_NK,     32                      // kernels per kv head: G * Mq
        .equ NG_NPAD,   40                      // positions it attends to, up to 32
        .equ NG_NT,     48                      // QK^T tasks per kv head
        .equ NG_PT,     56                      // their positions (the last fewer)
        .equ NG_NP,     64                      // parts of P V per kv head
        .equ NG_KP,     72                      // their positions (the last fewer)
        .equ NG_SZ,     80
        .equ NC_QW,     80                      // npa_cur: the slot's Q weights,
        .equ NC_OT,     88                      // O^T, P weights and scores, and the
        .equ NC_PW,     96                      // layer's K and V features (CPU
        .equ NC_S,      104                     // addresses)
        .equ NC_KF,     112
        .equ NC_VF,     120
        .equ NC_SZ,     128
        .equ NT_W,      0                       // npa_task: an image of W x H pixels
        .equ NT_H,      8
        .equ NT_K,      16                      // channels
        .equ NT_N,      24                      // kernels
        .equ NT_IN,     32                      // features, their plane stride
        .equ NT_FS,     40
        .equ NT_WT,     48                      // weights
        .equ NT_OUT,    56                      // outputs, their plane stride
        .equ NT_OS,     64
        .equ NT_EW,     72                      // 1: add the fp16 outputs there
        .equ NT_F32,    80                      // 1: fp32 outputs
        .equ NT_SZ,     88

        // targets of the register list ops (block | 1)
        .equ T_PC,      0x0101
        .equ T_CNA,     0x0201
        .equ T_CORE,    0x0801
        .equ T_DPU,     0x1001
        .equ T_RDMA,    0x2001                  // DPU RDMA

        // Qwen4's attention on the NPU: nattn.s, nahot.s
        .equ NA_H,      16              // heads, kv heads, heads of each, their values
        .equ NA_KV,     2
        .equ NA_G,      8
        .equ NA_D,      256
        .equ NA_JT,     24              // tasks of a job at most: 3 cores x 2 kv heads x
                                        // 4 (NA_N / NA_PT, or 2 halves x 2 parts)
