from dataclasses import dataclass
import torch

@dataclass
class MaskedCollator:
    pad_id: int

    def __call__(self, rows):
        # No padding to fixed context length; never mask genuine EOS by token ID.
        width = max(len(r["input_ids"]) for r in rows)
        ids, labels, attention = [], [], []
        for row in rows:
            n = len(row["input_ids"])
            if len(row["labels"]) != n:
                raise ValueError("unaligned labels")
            pad = width - n
            ids.append(row["input_ids"] + [self.pad_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            attention.append([1] * n + [0] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in
                (("input_ids", ids), ("labels", labels), ("attention_mask", attention))}
