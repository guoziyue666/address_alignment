import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification
from configuration import config
import warnings
from seqeval.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from preprocess.dataset import get_dataset

warnings.filterwarnings("ignore")


class NEREvaluator:
    def __init__(self, model_path=None, device=None):
        # 设置设备
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 加载模型和tokenizer
        model_path = model_path or config.CHECKPOINT_DIR / "best"
        self.model = AutoModelForTokenClassification.from_pretrained(model_path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 加载标签映射
        with open(config.CHECKPOINT_DIR / "labels.txt", 'r', encoding='utf-8') as f:
            self.labels = f.read().splitlines()

        self.id2label = {i: label for i, label in enumerate(self.labels)}
        self.label2id = {label: i for i, label in enumerate(self.labels)}

        # 数据整理器
        self.collate_fn = DataCollatorForTokenClassification(
            tokenizer=self.tokenizer,
            padding=True,
            max_length=config.MAX_LENGTH,
            pad_to_multiple_of=8,
            label_pad_token_id=-100
        )

    def evaluate(self, dataset):
        """评估模型在测试集上的性能"""
        # 创建数据加载器
        dataloader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            collate_fn=self.collate_fn
        )

        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # 移动到设备
                inputs = {k: v.to(self.device) for k, v in batch.items()}

                # 前向传播
                outputs = self.model(**inputs)
                loss = outputs.loss

                # 累加损失
                total_loss += loss.item()

                # 获取预测结果
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)

                # 收集预测和标签
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(inputs['labels'].cpu().numpy())

        # 计算平均损失
        avg_loss = total_loss / len(dataloader)

        # 转换预测和标签为适合seqeval的格式
        true_predictions, true_labels = self._convert_for_metrics(all_predictions, all_labels)

        # 计算指标
        accuracy = accuracy_score(true_labels, true_predictions)
        precision = precision_score(true_labels, true_predictions)
        recall = recall_score(true_labels, true_predictions)
        f1 = f1_score(true_labels, true_predictions)

        # 生成详细报告
        report = classification_report(true_labels, true_predictions)

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'report': report
        }

    def _convert_for_metrics(self, predictions, labels):
        """将预测和标签转换为适合seqeval的格式"""
        true_predictions = []
        true_labels = []

        for prediction, label in zip(predictions, labels):
            # 移除padding和特殊token的标签（值为-100）
            preds = [
                self.id2label[p] for p, l in zip(prediction, label) if l != -100
            ]
            labs = [
                self.id2label[l] for p, l in zip(prediction, label) if l != -100
            ]

            true_predictions.append(preds)
            true_labels.append(labs)

        return true_predictions, true_labels

    def predict_single(self, text):
        """对单个文本进行预测，返回输入token列表和预测标签列表"""
        # 将文本转换为字符列表
        chars = list(text)

        # 分词
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.MAX_LENGTH,
            return_offsets_mapping=True  # 获取字符到token的映射
        )

        # 获取offset mapping用于后续对齐
        offset_mapping = inputs.pop('offset_mapping').squeeze(0).tolist()

        # 移动到设备
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 预测
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)

        # 获取预测结果
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1).squeeze(0).tolist()

        # 创建输入token列表和预测标签列表
        input_tokens = []
        predicted_labels = []

        # 处理每个token的预测结果
        for i, (start, end) in enumerate(offset_mapping):
            # 跳过特殊token ([CLS], [SEP], padding)
            if start == end == 0:
                continue

            # 获取当前token对应的文本
            token_text = self.tokenizer.decode(inputs["input_ids"][0][i])

            # 如果是中文字符，直接对应
            if start < len(chars) and end - start == 1:
                input_tokens.append(chars[start])
                predicted_labels.append(self.id2label[predictions[i]])
            # 处理多字符token
            elif end > start:
                # 对于多字符token，我们将其视为一个整体
                token_chars = text[start:end]
                input_tokens.append(token_chars)
                predicted_labels.append(self.id2label[predictions[i]])

        return input_tokens, predicted_labels


def evaluate_model():
    """评估模型性能"""
    # 初始化评估器
    evaluator = NEREvaluator()

    # 加载测试数据集

    test_dataset = get_dataset('test')

    # 评估模型
    results = evaluator.evaluate(test_dataset)

    # 打印结果
    # print("模型评估结果:")
    # print("=" * 50)
    print(f"Test loss: {results['loss']}")
    # print(f"Accuracy: {results['accuracy']}")
    print(f"Test precision: {results['precision']}")
    print(f"Test recall: {results['recall']}")
    print(f"Test f1: {results['f1']}")
    # print("\n详细分类报告:")
    # print(results['report'])

    return results


def predict_and_evaluate_single(text):
    """预测单个文本并展示结果"""
    evaluator = NEREvaluator()
    input_tokens, predicted_labels = evaluator.predict_single(text)

    print(f"文本: {text}")
    print("Token\t\t预测标签")
    print("-" * 30)

    for token, label in zip(input_tokens, predicted_labels):
        print(f"{token}\t\t{label}")

    return {
        'input_tokens': input_tokens,
        'predicted_labels': predicted_labels
    }


if __name__ == '__main__':
    # 评估模型在测试集上的性能
    results = evaluate_model()

    # 预测单个文本示例
    # text = "中国浙江省杭州市余杭区葛墩路27号楼"
    # predict_and_evaluate_single(text)