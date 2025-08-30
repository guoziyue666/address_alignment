from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, AutoTokenizer

from configuration import config


def get_dataset(dtype='train'):
    dataset = load_from_disk(config.PROCESSED_DATA_DIR / dtype)
    dataset.set_format(type="torch")
    return dataset


def get_dataloader(tokenizer, dtype='train'):
    collate_fn = DataCollatorWithPadding(tokenizer, padding=True, return_tensors="pt")
    dataloader = DataLoader(get_dataset(dtype), batch_size=2, shuffle=True, collate_fn=collate_fn)
    return dataloader


if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')
    dataloader = get_dataloader(tokenizer, 'train')
    for batch in dataloader:
        for k, v in batch.items():
            print(k, v)
        break