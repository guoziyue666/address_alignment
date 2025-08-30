import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from configuration import config
import warnings

warnings.filterwarnings("ignore")


class NERPredictor:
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

    def predict(self, text):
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

    def predict_batch(self, texts):
        """批量预测，返回输入token列表和预测标签列表"""
        results = []
        for text in texts:
            input_tokens, predicted_labels = self.predict(text)
            results.append({
                'text': text,
                'input_tokens': input_tokens,
                'predicted_labels': predicted_labels
            })
        return results


def predict_example():
    """预测示例，逐一展示每个token和对应的预测标签"""
    # 初始化预测器
    predictor = NERPredictor()

    # 示例文本
    test_texts = [
        "中国浙江省杭州市余杭区葛墩路27号楼",
        "北京市通州区永乐店镇27号楼",
        "新疆维吾尔自治区阿拉尔市金杨镇27号楼",
        "甘肃省南市文县碧口镇27号楼",
        "陕西省渭南市华阴市罗镇27号楼",
        "西藏自治区拉萨市墨竹工卡县工卡镇27号楼",
        "广州市花都区花东镇27号楼",
    ]

    results = []

    for text in test_texts:
        input_tokens, predicted_labels = predictor.predict(text)

        result = {
            'text': text,
            'input_tokens': input_tokens,
            'predicted_labels': predicted_labels
        }
        results.append(result)

    # 逐一展示每个token和对应的预测标签
    for i, result in enumerate(results):
        # print(f"文本 {i + 1}: {result['text']}")
        for token, label in zip(result['input_tokens'], result['predicted_labels']):
            print(f"{token}-{label}", end=" ")
        print()
        print()

    return results


def predict_single(text):
    """预测单个文本，逐一展示每个token和对应的预测标签"""
    predictor = NERPredictor()
    input_tokens, predicted_labels = predictor.predict(text)

    print(f"文本: {text}")
    for token, label in zip(input_tokens, predicted_labels):
        print(f"{token}\t{label}", end="\t")

    return {
        'text': text,
        'input_tokens': input_tokens,
        'predicted_labels': predicted_labels
    }


if __name__ == '__main__':
    # 运行示例
    results = predict_example()

    # 或者预测单个文本
    # text = "中国浙江省杭州市余杭区葛墩路27号楼"
    # result = predict_single(text)
