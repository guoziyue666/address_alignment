import random
from datasets import load_dataset, ClassLabel, Dataset, DatasetDict
from transformers import AutoTokenizer
from configuration import config
import json


def process():
    # 1. 加载并聚合数据 - 假设原始数据每行是一个字和标签，空行分隔句子
    # 读取原始数据文件
    raw_data_path = config.RAW_DATA_DIR / "data.txt"
    sentences = []
    current_sentence = []
    current_labels = []

    with open(raw_data_path, 'r', encoding='utf-8') as f:
        # 跳过标题行
        next(f)
        for line in f:
            line = line.strip()
            if not line:  # 空行表示句子结束
                if current_sentence:
                    sentences.append({
                        "address": "".join(current_sentence),
                        "label": " ".join(current_labels)
                    })
                    current_sentence = []
                    current_labels = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    current_sentence.append(parts[0])
                    current_labels.append(parts[1])

    # 添加最后一个句子
    if current_sentence:
        sentences.append({
            "address": "".join(current_sentence),
            "label": " ".join(current_labels)
        })

    # 创建数据集
    dataset = Dataset.from_list(sentences)
    dataset_dict = DatasetDict({"train": dataset})

    # 2. 处理label - 获取所有可能的标签
    # labels
    with open(config.CHECKPOINT_DIR / 'labels.txt', 'r', encoding='utf-8') as f:
        all_labels = f.read().split('\n')

    # 创建标签映射
    label2id = {label: i for i, label in enumerate(all_labels)}
    id2label = {i: label for i, label in enumerate(all_labels)}

    # 3. 划分数据集
    dataset_dict = dataset_dict['train'].train_test_split(test_size=0.2, seed=42)

    # 4. 创建分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')

    def tokenize_and_align_labels(examples):
        # 分词
        tokenized_inputs = tokenizer(
            examples["address"],
            truncation=True,
            padding=False,  # 后面会用data collator统一padding
            max_length=config.MAX_LENGTH,
            is_split_into_words=False  # 告诉tokenizer输入是完整句子，不是预分词的
        )

        labels = []
        for i, label_str in enumerate(examples["label"]):
            # 获取原始标签序列
            original_labels = label_str.split()

            # 获取分词后的word IDs
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []

            for word_idx in word_ids:
                # 特殊token（[CLS], [SEP], padding）设为-100
                if word_idx is None:
                    label_ids.append(-100)
                # 当前词的第一个token赋予标签
                elif word_idx != previous_word_idx:
                    label_ids.append(label2id.get(original_labels[word_idx], label2id["O"]))
                # 同一个词的其他token保持相同的标签（不是设为-100）
                else:
                    # 对于中文，同一个词的后续token应该保持相同的标签
                    label_ids.append(label2id.get(original_labels[word_idx], label2id["O"]))

                previous_word_idx = word_idx

            labels.append(label_ids)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    # 应用tokenization
    tokenized_datasets = dataset_dict.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset_dict["train"].column_names
    )

    # 保存处理后的数据
    tokenized_datasets.save_to_disk(config.PROCESSED_DATA_DIR)

    # 保存标签映射
    with open(config.CHECKPOINT_DIR / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)

    # 打印样本以验证处理是否正确
    print("处理后的样本示例:")
    for i in range(min(2, len(tokenized_datasets["train"]))):
        print(f"样本 {i}:")
        print(f"  输入IDs: {tokenized_datasets['train'][i]['input_ids']}")
        print(f"  标签: {tokenized_datasets['train'][i]['labels']}")
        print(f"  原始地址: {sentences[i]['address']}")
        print(f"  原始标签: {sentences[i]['label']}")
        print()


if __name__ == "__main__":
    process()