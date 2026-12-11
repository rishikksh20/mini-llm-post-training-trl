"""Tokenizer constants shared by SFT, RL, and inference."""
RESERVED_MAPPING = dict(zip(
    [f"<|extra_id_{i}|>" for i in range(1, 9)],
    ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
     "</tool_response>", "<tools>", "</tools>"],
))

# Literal markers in training text can change the meaning of the rendered conversation.
PROTOCOL_MARKERS = (
    *RESERVED_MAPPING.values(), "<|im_start|>", "<|im_end|>", "<function=",
    "</function>", "<parameter=", "</parameter>",
)


def unassigned_token_ids(tokenizer, vocab_size):
    return set(range(vocab_size)) - set(tokenizer.get_vocab().values())
