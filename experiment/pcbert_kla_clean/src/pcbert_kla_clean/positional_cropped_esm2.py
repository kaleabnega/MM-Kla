"""Site-specific ESM2 inputs for protein-context length controls."""

from __future__ import annotations

import torch

from pcbert_kla_clean.data import KlaRecord


def crop_sites(records: list[KlaRecord], proteins: dict[str, str], radius: int):
    if radius not in {25, 128}:
        raise ValueError("Only the prespecified 51- and 257-residue inputs are allowed")
    cropped_records: list[KlaRecord] = []
    crops: dict[str, str] = {}
    for index, record in enumerate(records):
        sequence = proteins[record.name]
        site = record.position - 1
        if site < 25 or site + 25 >= len(sequence):
            raise ValueError(f"Site lacks its complete 51-residue window: {record.name}:{record.position}")
        if sequence[site - 25:site + 26] != record.sequence:
            raise ValueError(f"Protein and locked window differ: {record.name}:{record.position}")
        start, end = max(0, site - radius), min(len(sequence), site + radius + 1)
        name = f"site_{index}"
        crop = sequence[start:end]
        crops[name] = crop
        cropped_records.append(KlaRecord(
            name=name, position=site - start + 1,
            label=record.label, sequence=record.sequence,
        ))
    return cropped_records, crops


def extract_cropped_bank(crops: dict[str, str], snapshot, device: torch.device,
                         batch_size: int) -> dict[str, torch.Tensor]:
    from transformers import AutoModel, AutoTokenizer

    expected_revision = "a695f6045e2e32885fa60af20c13cb35398ce30c"
    if (snapshot.name != expected_revision or not (snapshot / "model.safetensors").is_file()
            or device.type != "cuda" or batch_size < 1):
        raise ValueError("A pinned ESM2 snapshot and CUDA batch are required")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                     use_safetensors=True).to(device).eval()
    model.requires_grad_(False)
    if model.config.hidden_size != 640:
        raise ValueError("Unexpected ESM2 embedding width")
    bank: dict[str, torch.Tensor] = {}
    items = list(crops.items())
    for offset in range(0, len(items), batch_size):
        chunk = items[offset:offset + batch_size]
        names, sequences = zip(*chunk)
        tokens = tokenizer(list(sequences), padding=True, return_tensors="pt",
                           add_special_tokens=True)
        lengths = tokens["attention_mask"].sum(dim=1).tolist()
        if any(length != len(sequence) + 2 for length, sequence in zip(lengths, sequences)):
            raise ValueError("ESM2 tokenization does not align with crop residues")
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            states = model(**{key: value.to(device) for key, value in tokens.items()}).last_hidden_state
        for row, (name, sequence) in enumerate(chunk):
            bank[name] = states[row, 1:len(sequence) + 1].detach().to(
                dtype=torch.float16, device="cpu").contiguous()
        if (offset // batch_size + 1) % 100 == 0 or offset + batch_size >= len(items):
            print(f"Cropped ESM2 sites: {min(offset + batch_size, len(items))}/{len(items)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return bank
