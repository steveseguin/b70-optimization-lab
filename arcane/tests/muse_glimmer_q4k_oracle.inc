// Diagnostic branch in the standalone CPU reference only. No Arcane code in this calculation.
    if (src0->type == GGML_TYPE_Q4_K && getenv("MUSE_Q4K_ORACLE")) {
        const int threads = params->nth;
        const int me = params->ith;
        const int k = (int)src0->ne[0];
        const int n = (int)src0->ne[1];
        const int m = (int)src1->ne[1];
        GGML_ASSERT(k % 256 == 0 && k <= 19968 && m <= 1024 && n <= 202048);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(src1->ne[0] == k && dst->ne[0] == n && dst->ne[1] == m);
        GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1);
        GGML_ASSERT(src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
        int lda = (int) (src1->nb[1] / sizeof(float));
        const int ldc = (int) (dst->nb[1] / sizeof(float));
        const float * x = src1->data;
        const int round_q8 = strcmp(getenv("MUSE_Q4K_ORACLE"), "q8") == 0;
        if (!me) fprintf(stderr, "CPU_Q4K input=%s M=%d N=%d K=%d\n", round_q8 ? "Q8" : "FP32", m, n, k);
        float * rounded = NULL;
        if (round_q8) {
            block_q8_K * packed = malloc(sizeof(block_q8_K) * (size_t)(k / 256));
            rounded = malloc(sizeof(float) * (size_t)k * m);
            GGML_ASSERT(packed && rounded);
            for (int i = 0; i < m; ++i) {
                quantize_row_q8_K_ref(x + i*lda, packed, k);
                dequantize_row_q8_K(packed, rounded + i*k, k);
            }
            free(packed);
            x = rounded;
            lda = k;
        }
        const int tile = 192;
        float * w = malloc(sizeof(float) * (size_t)k * tile);
        GGML_ASSERT(w);
        const int end = ((me + 1) * n) / threads;
        for (int first = me * n / threads; first < end; first += tile) {
            const int b = end - first < tile ? end - first : tile;
            for (int j = 0; j < b; ++j) {
                const void* row = (const char*)src0->data + src0->nb[1] * (size_t)(first + j);
                dequantize_row_q4_K(row, w + j*k, k);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, b, k, 1.f, x, lda, w, k, 0.f,
                        (float*)dst->data + first, ldc);
        }
        free(w);
        free(rounded);
        return;
    }
