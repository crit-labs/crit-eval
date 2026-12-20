"""Faster or leaner forms of modeling code the reference would otherwise run as a Python loop per token, or in a
tensor larger than the device.

transformers' qwen4_exp sparse-attention indexer (Qwen4ExpTextQSAIndexer.forward) selects, for every query token, the
top blocks of pooled keys among the complete blocks it sees, in a loop over the queries: on a 32K-token text that is
about 33,000 iterations of a host-synchronising nonzero, a pooling of every visible block, RoPE, a matmul and a top-k
per full-attention layer, which made the reference of Qwen3.8 Flash-Next take hours. `qsa_indexer_forward` selects
exactly what that loop selects, ties included, when every query sees a prefix of the keys (a causal mask without
padding, as the reference's chunks are); any other mask runs transformers' own loop.

Exactly, because it does the loop's arithmetic: a query's keys are its complete blocks pooled, normed and rotated in a
tensor of that query's shape, its scores the matmul of its own heads with them, and its blocks the top-k of that row,
each op as the loop has it on the same device. Only what cannot change a value is left out: with a prefix mask, the
queries that see the same number of complete blocks pool the same tokens into the same keys, so those are pooled once
per block count, not once per query; a query that sees no more blocks than its budget keeps all of them (a top-k of all
of a row), so its scores are not computed; and no step reads anything back to the host. Batching queries or pooling all
blocks at once would be faster, but rounds in tensors of other shapes, and the loop's top-k breaks ties its own way
(which of several blocks scoring exactly 0 after the ReLU it keeps, common with few heads, depends on the device's top-k
over that query's own row): an earlier form did both and kept other blocks than the loop on some queries (0.43 nats on
a target of the tiny qwen4exp model's 23-token test text; tests/test_eval_indexers.py).

transformers' deepseek_v4 indexer scorer (DeepseekV4IndexerScorer.forward) scores every query against every
compressed key in one FP32 tensor of [batch, queries, index heads, keys] and two more of its size: for an 8192-token
chunk of a 32K-token text against its 8192 compressed keys that is 17 GiB each, more than a 32 GB device holds.
`indexer_scorer_forward` computes the same ops over blocks of query rows, each block's tensor at most SCORER_BYTES, so
every value is the same matmul of the same rows, ReLU, scale and sum over the heads: equal bit for bit to the whole
tensor on an RTX 5090 at the model's shapes (blocks of 512 to 4,194 rows) and on the CPU at the test's
(tests/test_eval_indexers.py). Blocks of a few rows can round otherwise, since a batched matmul may pick its kernel by
the batch count, so a block is never smaller than SCORER_BYTES allows; a tensor within SCORER_BYTES runs transformers'
own forward.

transformers' glm5_next indexer (Glm5NextTextIndexer.forward) scores every query against every k-pool in one FP32
tensor of [batch, queries, index heads, pools], and its ReLU makes a second: for an 8192-token chunk of a 32K-token
text against its 8192 pools that is 8.6 GiB each, which a 32 GB device holding the layer cannot map.
`glm5_indexer_forward` is that forward with its scores computed over blocks of query rows, each block's tensor at most
SCORER_BYTES, as indexer_scorer_forward does: the same matmul of the same rows, ReLU, scale and weighted sum over the
heads; the rest (pools, visibility, top-k, tail) as transformers has it. A tensor within SCORER_BYTES runs
transformers' own forward.

`exact_forms(model)` binds these forms to a model's modules whose forward is the code they were checked against
(by a hash of its source, so a changed transformers keeps its own) and returns their names.
"""
import hashlib
import inspect
import math
import sys
import types

# sha256 of the source of each forward a form replaces, as each transformers release the form was checked against
# (tests/test_eval_indexers.py) has it, and that release.
CHECKED = {
    "Qwen4ExpTextQSAIndexer": {
        "cc3b0347832752a530a86a4b69e5147daea9b58d29f756e8f60a580bf519f093": "5.20.2",
        "5b998d399ae7028c935532f744ce948f86648efef846a384aa5256af2c852a67": "5.23.0",
    },
    "DeepseekV4IndexerScorer": {
        "7e1489dad5000d0243a37d6d2bb97a4ee1017d13a63a01d7b941c947dcd4b092": "5.20.2",   # 5.23.0 the same
    },
    "Glm5NextTextIndexer": {
        "9ae93cd369a383f335ea2f4f0fbc39088d60a6c239a6bf150494784535067a7d": "5.20.2",
    },
}
# The indexer sources whose loop returns its selection as a boolean mask whatever the attention mask (from 5.23); the
# earlier one gives an additive float mask for a float attention mask.
BOOLEAN_SELECTION = {"5b998d399ae7028c935532f744ce948f86648efef846a384aa5256af2c852a67"}
# Bytes of one block's FP32 scores in indexer_scorer_forward (three such tensors are alive at once).
SCORER_BYTES = 1 << 30


def source_hash(function):
    return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()


_BOOLEAN = {}


def boolean_selection(cls):
    """Whether `cls`'s own forward returns a boolean selection whatever the attention mask (BOOLEAN_SELECTION)."""
    if cls not in _BOOLEAN:
        _BOOLEAN[cls] = source_hash(cls.forward) in BOOLEAN_SELECTION
    return _BOOLEAN[cls]


def qsa_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values):
    """Qwen4ExpTextQSAIndexer.forward without its per-query pooling and host reads, selecting exactly as it does
    (module docstring)."""
    import torch
    rope = sys.modules[type(self).__module__].apply_rotary_pos_emb
    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
    full_cos, full_sin = position_embeddings
    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]

    qk = self.index_qk_proj(hidden_states)
    q, token_k = torch.split(
        qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1)
    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
    q = self.q_layernorm(q)
    q = rope(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)
    if past_key_values is not None:
        raw_keys = past_key_values.update_indexer(raw_keys, self.layer_idx)

    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    kv_length = attention_mask.shape[-1]
    counts = visible[:, 0].sum(-1)   # (batch, queries): every query sees a prefix of this many keys, or the loop runs
    positions = torch.arange(kv_length, device=visible.device)
    if not torch.equal(positions < counts[..., None], visible[:, 0]):
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, past_key_values)

    ratio = self.compress_ratio
    selected = torch.zeros((batch_size, seq_length, kv_length), dtype=torch.bool, device=attention_mask.device)
    complete = counts // ratio                                    # each query's complete blocks
    # Its tail: the visible tokens after its complete blocks.
    selected |= (positions >= (complete * ratio)[..., None]) & (positions < counts[..., None])
    # Up to its budget a query keeps every complete block it sees: topk(n, dim=0) of n blocks returns them all.
    within = complete <= self.block_topk
    selected |= within[..., None] & (positions < (complete * ratio)[..., None])
    for batch in range(batch_size):
        counted = complete[batch].tolist()
        by_count = {}
        for query, n in enumerate(counted):
            if n > self.block_topk:
                by_count.setdefault(n, []).append(query)
        for n, queries in by_count.items():
            # The loop's keys for any query that sees n complete blocks of a prefix: its visible indices are 0, 1, ...
            block_token_indices = torch.arange(n * ratio, device=raw_keys.device).view(n, ratio)
            key_groups = raw_keys[batch].index_select(0, block_token_indices.flatten())
            key_groups = key_groups.view(*block_token_indices.shape, self.index_head_dim)
            pooled_keys = key_groups.float().mean(dim=1).to(raw_keys.dtype)
            pooled_keys = self.k_layernorm(pooled_keys)
            group_starts = block_token_indices[:, 0]
            block_key_states = rope(
                pooled_keys.unsqueeze(1),
                cos=full_cos[batch].index_select(0, group_starts),
                sin=full_sin[batch].index_select(0, group_starts),
            ).squeeze(1)
            for query in queries:
                scores = torch.matmul(q[batch, query].float(), block_key_states.float().transpose(-1, -2)).transpose(
                    -1, -2)
                scores = torch.relu(scores).sum(dim=-1) / math.sqrt(self.index_head_dim)
                selected_block_indices = scores.topk(min(self.block_topk, n), dim=0).indices
                selected[batch, query, block_token_indices.index_select(0, selected_block_indices).flatten()] = True
    selected_token_mask = selected.unsqueeze(1)
    if attention_mask.is_floating_point() and not boolean_selection(type(self)):
        min_dtype = torch.finfo(attention_mask.dtype).min
        selected_token_mask = torch.where(selected_token_mask, attention_mask.new_zeros(()), min_dtype)
    return selected_token_mask


def indexer_scorer_forward(self, q, compressed_kv, hidden_states):
    """DeepseekV4IndexerScorer.forward over blocks of query rows whose scores take at most SCORER_BYTES each, the same
    values (module docstring)."""
    import torch
    batch, rows, heads, _ = q.shape
    width = batch * heads * compressed_kv.shape[1] * 4   # bytes of one query row's scores
    if rows * width <= SCORER_BYTES:
        return type(self).forward(self, q, compressed_kv, hidden_states)
    keys = compressed_kv.transpose(-1, -2).float().unsqueeze(1)
    weights = self.weights_proj(hidden_states).float() * self.weights_scaling  # [B, S, H]
    out = torch.empty((batch, rows, compressed_kv.shape[1]), dtype=torch.float32, device=q.device)
    block = max(1, SCORER_BYTES // width)
    for start in range(0, rows, block):
        scores = torch.matmul(q[:, start:start + block].float(), keys)  # [B, block, H, T]
        scores = torch.nn.functional.relu(scores) * self.softmax_scale
        out[:, start:start + block] = (scores * weights[:, start:start + block].unsqueeze(-1)).sum(dim=2)
    return out


def glm5_indexer_forward(self, hidden_states, q_resid, attention_mask, past_key_values):
    """Glm5NextTextIndexer.forward with its pool scores over blocks of query rows of at most SCORER_BYTES each, the
    same values (module docstring)."""
    import torch
    import torch.nn.functional as F
    batch_size, seq_len = hidden_states.shape[:2]
    hidden_shape = (batch_size, seq_len, -1, self.head_dim)
    q = self.wq_b(q_resid).view(hidden_shape)
    k = self.k_norm(self.wk(hidden_states)).view(hidden_shape).squeeze(2)
    gate_scores = F.linear(hidden_states, self.index_kpool_compress_gate)
    valid_channel = attention_mask.to(k.dtype)[..., None]
    packed_states = torch.cat([k, gate_scores, valid_channel], dim=-1)
    kv_len = seq_len
    current_length = seq_len
    if past_key_values is not None:
        cache_layer = past_key_values.layers[self.layer_idx]
        packed_states = past_key_values.update_indexer(packed_states, self.layer_idx)
        kv_len = cache_layer.keys.shape[-2]
        current_length = cache_layer.get_seq_length()
    valid_keys = packed_states[..., -1].bool()
    visible_tokens = self.get_visible_tokens(valid_keys=valid_keys, q_length=seq_len, current_length=current_length)
    pool_keys, pool_indices, pool_valid = self.get_pooled_states(packed_states=packed_states)
    weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads**-0.5)
    keys = pool_keys.transpose(-1, -2).float().unsqueeze(1)
    width = batch_size * q.shape[2] * pool_keys.shape[1] * 4   # bytes of one query row's scores
    block = max(1, SCORER_BYTES // width)
    index_scores = torch.empty((batch_size, seq_len, pool_keys.shape[1]), dtype=torch.float32, device=q.device)
    for start in range(0, seq_len, block):
        scores = torch.matmul(q[:, start:start + block].float(), keys)
        scores = F.relu(scores * self.softmax_scale)
        index_scores[:, start:start + block] = torch.matmul(weights[:, start:start + block].unsqueeze(-2),
                                                            scores).squeeze(-2)
    pool_end = pool_indices[..., -1].clamp(0, kv_len - 1)
    pool_visible = visible_tokens.gather(dim=-1, index=pool_end[:, None, :].expand(batch_size, seq_len, -1))
    valid_candidates = pool_visible & pool_valid[:, None]
    index_scores = index_scores.masked_fill(~valid_candidates, torch.finfo(index_scores.dtype).min)
    select_k = min(self.index_topk // self.index_kpool, index_scores.shape[-1])
    selected = index_scores.topk(select_k, dim=-1).indices
    batch_idx = torch.arange(batch_size, device=hidden_states.device)[:, None, None]
    selected_valid = valid_candidates.gather(-1, selected)
    selected_indices = pool_indices[batch_idx, selected]
    topk_indices = selected_indices.flatten(-2)
    topk_indices = topk_indices.masked_fill(~selected_valid[..., None].expand_as(selected_indices).flatten(-2), -1)
    output_width = self.index_topk
    if self.index_kpool_always_select_tail:
        topk_indices = self.append_visible_tail(topk_indices, visible_tokens, valid_keys)
        output_width += self.index_kpool - 1
    topk_indices = F.pad(topk_indices, (0, output_width - topk_indices.shape[-1]), value=-1)
    topk_indices = topk_indices[..., :output_width]
    topk_indices = topk_indices.masked_fill(~attention_mask[..., None], -1)
    return topk_indices.to(torch.int32)


def _glm5_indexer(self, hidden_states, q_resid, attention_mask, past_key_values):
    """transformers' own forward where its scores fit SCORER_BYTES, glm5_indexer_forward otherwise."""
    import torch
    rows = hidden_states.shape[1]
    # the keys it scores: the cache's (the attention updated it before its indexer runs), else the rows'
    seen = past_key_values.layers[self.layer_idx].get_seq_length() if past_key_values is not None else rows
    pools = -(-max(seen, rows) // self.index_kpool)
    if hidden_states.shape[0] * rows * self.n_heads * pools * 4 <= SCORER_BYTES:
        return type(self).forward(self, hidden_states, q_resid, attention_mask, past_key_values)
    with torch.no_grad():
        return glm5_indexer_forward(self, hidden_states, q_resid, attention_mask, past_key_values)


FORMS = {"Qwen4ExpTextQSAIndexer": qsa_indexer_forward, "DeepseekV4IndexerScorer": indexer_scorer_forward,
         "Glm5NextTextIndexer": _glm5_indexer}
# Each form's version in the reference's identity: stored scores of an earlier version are scored again. 2: selects
# exactly as transformers' loop, ties included (1 broke ties among blocks scoring 0 its own way).
FORM_VERSIONS = {"Qwen4ExpTextQSAIndexer": 2, "DeepseekV4IndexerScorer": 1, "Glm5NextTextIndexer": 1}


def exact_forms(model):
    """Bind FORMS to `model`'s modules whose class forward is the source they were checked against (CHECKED).
    Returns the class names bound."""
    bound = set()
    for module in model.modules():
        name = type(module).__name__
        found = source_hash(type(module).forward) if name in FORMS else None
        if found in CHECKED.get(name, ()):
            module.forward = types.MethodType(FORMS[name], module)
            bound.add(name)
    return sorted(bound)
