"""
PyTorch Dataset for Multimodal Medical Report Generation.

Each sample:
  image          : FloatTensor (3, 224, 224)  preprocessed chest X-ray
  ehr_conditions : LongTensor  (max_conditions,) padded condition token ids
  input_ids      : LongTensor  (max_length,)   report tokens (decoder input)
  attention_mask : LongTensor  (max_length,)   1=real token, 0=pad
  labels         : LongTensor  (max_length,)   same as input_ids; pad -> -100
"""

import csv
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from omegaconf import OmegaConf


class IUXRayDataset(Dataset):
    def __init__(
        self,
        split: str,
        cfg_path: str = "configs/config.yaml",
        params_path: str = "configs/params.yml",
    ):
        cfg    = OmegaConf.load(cfg_path)
        params = OmegaConf.load(params_path)

        self.split          = split
        self.max_length     = cfg.model.decoder.max_length
        self.max_conditions = params.ehr.max_conditions
        self.processed_dir  = Path(cfg.data.processed_dir)

        # GPT-2 tokenizer (reused for report generation)
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load image manifest and filter by split
        manifest_path = self.processed_dir / "image_manifest.csv"
        self.image_map = {}   # image_id -> tensor_path
        split_ids      = set()
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                self.image_map[row["image_id"]] = row["tensor_path"]
                if row["split"] == split:
                    split_ids.add(row["image_id"])

        # Build condition vocabulary from full EHR file
        ehr_path = self.processed_dir / "ehr_data.csv"
        self._build_condition_vocab(ehr_path)

        # Load samples for this split
        self.samples = []
        with open(ehr_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                image_ids = row["image_ids"].split("|") if row["image_ids"] else []
                matched   = next((iid for iid in image_ids if iid in split_ids), None)
                if matched:
                    self.samples.append({
                        "image_id":    matched,
                        "conditions":  row["conditions"],
                        "full_report": row["full_report"],
                    })

        print(f"[{split}] {len(self.samples)} samples")

    def _build_condition_vocab(self, ehr_path: Path):
        """Map each MeSH condition string to a unique integer. 0=PAD, 1=UNK."""
        all_conditions = set()
        with open(ehr_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for cond in row["conditions"].split("|"):
                    cond = cond.strip().lower()
                    if cond:
                        all_conditions.add(cond)
        self.condition_vocab = {c: i + 2 for i, c in enumerate(sorted(all_conditions))}
        self.condition_vocab_size = len(self.condition_vocab) + 2  # +2 for PAD/UNK

    def _encode_conditions(self, conditions_str: str) -> torch.Tensor:
        conds = [c.strip().lower() for c in conditions_str.split("|") if c.strip()]
        ids   = [self.condition_vocab.get(c, 1) for c in conds]   # 1 = UNK
        ids   = ids[:self.max_conditions]
        ids  += [0] * (self.max_conditions - len(ids))            # 0 = PAD
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Image tensor (already preprocessed)
        image = torch.load(self.image_map[sample["image_id"]], weights_only=True)

        # EHR condition ids
        ehr_conditions = self._encode_conditions(sample["conditions"])

        # Tokenize report text
        enc = self.tokenizer(
            sample["full_report"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = enc["input_ids"].squeeze(0)       # (max_length,)
        attention_mask = enc["attention_mask"].squeeze(0)

        # Labels: pad positions -> -100 so CrossEntropyLoss ignores them
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "image":          image,
            "ehr_conditions": ehr_conditions,
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


def get_dataloader(split: str, batch_size: int, num_workers: int = 4) -> DataLoader:
    dataset = IUXRayDataset(split=split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )