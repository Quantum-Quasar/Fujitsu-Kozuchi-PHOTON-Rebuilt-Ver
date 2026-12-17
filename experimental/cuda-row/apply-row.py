from pathlib import Path
import sys

source = Path(sys.argv[1])
target = Path(sys.argv[2])
s = source.read_text()


def inject(old, new):
    global s
    if old not in s:
        raise ValueError(old)
    s = s.replace(old, new, 1)


m = '// Communication context for multi-GPU AllReduce'
inject(m, '#include "row-split-buffer.inc"\n\n' + m)
m = '// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue or cuBLASLt fp8 fold),'
inject(m, '#include "row-split-matmul.inc"\n\n' + m)
inject(
    '        case GGML_OP_MUL_MAT: {\n                const bool scale_folded',
    '        case GGML_OP_MUL_MAT: {\n                if (photon_row_tensor(dst->src[0])) { photon_row_matmul(ctx,dst); break; }\n                const bool scale_folded',
)
m = '    // check if all the sources are allocated on this device'
inject(
    m,
    '''    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (photon_row_tensor(op->src[i]) &&
            (i != 0 || op->src[0]->buffer->buft->device != dev || !photon_row_supported(op))) return false;
    }
'''
    + m,
)
inject(
    '(ggml_backend_buft_is_cuda(buft) && buft->device == dev)',
    '((ggml_backend_buft_is_cuda(buft) || photon_row_is(buft)) && buft->device == dev)',
)
inject(
    '    GGML_UNUSED(reg);\n    if (strcmp(name, "ggml_backend_comm_init")',
    '''    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) return reinterpret_cast<void *>(photon_row_type_for);
    if (strcmp(name, "ggml_backend_comm_init")''',
)
# Per-node fusion guard: bypass CUDA fusion only for nodes/windows that touch a
# row-split tensor, preserving full fusion on all non-split ops.
inject(
    'int nodes_to_skip = ggml_cuda_fusion_disabled() ? 0',
    'int nodes_to_skip = (ggml_cuda_fusion_disabled() || photon_row_blocks_fusion(cgraph, i)) ? 0',
)
inject(
    'assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||',
    'assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) || photon_row_tensor(node->src[j]) ||',
)
inject(
    'if (graph->is_enabled()) {\n        // graph->uid',
    'if (graph->is_enabled() && !photon_row_graph(cgraph)) {\n        // graph->uid',
)
inject(
    'ggml_backend_graph_optimize_params * params) {\n    ggml_backend_cuda_context * cuda_ctx',
    'ggml_backend_graph_optimize_params * params) {\n    if (photon_row_graph(cgraph)) return;\n    ggml_backend_cuda_context * cuda_ctx',
)
target.write_text(s)
