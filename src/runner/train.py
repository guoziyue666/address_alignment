import time
from dataclasses import dataclass
from pathlib import Path

import torch
from seqeval.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification

from configuration import config
from preprocess.dataset import get_dataset


@dataclass
class TrainingConfig:
    epochs: int = 20
    output_dir: str = './checkpoint'
    log_dir: str = './logs'
    batch_size: int = 16
    learning_rate: float = 2e-5  # 降低学习率以获得更稳定的训练
    save_steps: int = 100
    early_stop_patience: int = 10  # 减少早停耐心，更关注F1分数
    early_stop_metric: str = 'f1'  # 改为使用F1作为早停指标
    use_amp: bool = True
    warmup_steps: int = 100  # 添加学习率预热


class Trainer:
    def __init__(self, model,
                 valid_dataset,
                 collate_fn,
                 compute_metrics,
                 device,
                 train_dataset=None,
                 training_config=TrainingConfig()):
        # 训练参数
        self.training_config = training_config
        # 模型和设备
        self.model = model.to(device)
        self.device = device

        # 优化器 - 使用更小的学习率和权重衰减
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=0.01
        )

        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: min(step / self.training_config.warmup_steps, 1)
        )

        # 数据集和数据整理器
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.collate_fn = collate_fn

        # 评估函数
        self.compute_metrics = compute_metrics

        # 全局的step数
        self.step = 1

        # Tensorboard
        self.writer = SummaryWriter(
            log_dir=str(Path(self.training_config.log_dir) / time.strftime('%Y-%m-%d-%H-%M-%S')))

        # early_stop
        self.early_stop_best_score = -float('inf')
        self.early_stop_counter = 0

        # amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.training_config.use_amp)

        # 存储最佳F1分数
        self.best_f1 = 0

    def _get_dataloader(self, dataset):
        dataset.set_format(type='torch')
        generator = torch.Generator()
        generator.manual_seed(42)
        dataloader = DataLoader(dataset,
                                batch_size=self.training_config.batch_size,
                                shuffle=True,
                                generator=generator,
                                collate_fn=self.collate_fn)
        return dataloader

    def train(self):
        # 读取检查点
        self._load_checkpoint()

        dataloader = self._get_dataloader(self.train_dataset)
        for epoch in range(1, 1 + self.training_config.epochs):
            for index, inputs in enumerate(tqdm(dataloader, desc=f'[Epoch: {epoch}]')):

                # step:500
                current_step = len(dataloader) * (epoch - 1) + index + 1
                if current_step < self.step:
                    continue

                loss = self._train_one_step(inputs)

                # 更新学习率
                self.scheduler.step()

                if self.step % self.training_config.save_steps == 0:
                    # 记录loss
                    tqdm.write(f'[Epoch: {epoch} | Step: {self.step}] loss: {loss:.4f}')
                    self.writer.add_scalar('loss', loss, self.step)

                    # 验证
                    metrics = self.evaluate()

                    # 确保所有指标都是数值类型
                    numeric_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                    metrics_str = ' | '.join([f'{k}: {v:.4f}' for k, v in numeric_metrics.items()])
                    tqdm.write(f'[Evaluate] {metrics_str}')

                    # 记录最佳F1分数
                    if 'f1' in metrics and metrics['f1'] > self.best_f1:
                        self.best_f1 = metrics['f1']
                        tqdm.write(f'[Best F1] {self.best_f1:.4f}')

                    # 早停判断
                    if self._should_stop(metrics):
                        tqdm.write('早停触发')
                        return

                    # 保存检查点
                    self._save_checkpoint()

                self.step += 1

    def _train_one_step(self, inputs):
        self.model.train()
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.training_config.use_amp):
            outputs = self.model(**inputs)
            loss = outputs.loss
        self.scaler.scale(loss).backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        return loss.item()

    def evaluate(self) -> dict:
        dataloader = self._get_dataloader(self.valid_dataset)
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for inputs in tqdm(dataloader, desc='[Evaluation]'):
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                loss = outputs.loss
                # 损失
                total_loss += loss.item()
                # 预测结果
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                all_predictions.extend(predictions.tolist())
                # 标签
                labels = inputs['labels']
                all_labels.extend(labels.tolist())

        loss = total_loss / len(dataloader)
        metrics = self.compute_metrics(all_predictions, all_labels)
        return {'loss': loss, **metrics}

    def _should_stop(self, metrics):
        # 使用F1分数作为早停指标
        if self.training_config.early_stop_metric not in metrics:
            return False

        metric = metrics[self.training_config.early_stop_metric]
        score = metric  # F1分数越高越好

        if score > self.early_stop_best_score:
            self.early_stop_best_score = score
            self.early_stop_counter = 0
            # 保存最佳模型
            self.model.save_pretrained(str(Path(self.training_config.output_dir) / 'best'))
            # 保存tokenizer
            self.tokenizer.save_pretrained(str(Path(self.training_config.output_dir) / 'best'))
            tqdm.write('最佳模型保存成功！')
            return False
        else:
            self.early_stop_counter += 1
            if self.early_stop_counter >= self.training_config.early_stop_patience:
                return True
            else:
                return False

    def _save_checkpoint(self):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'early_stop_best_score': self.early_stop_best_score,
            'early_stop_counter': self.early_stop_counter,
            'step': self.step,
            'best_f1': self.best_f1
        }
        torch.save(checkpoint, str(Path(self.training_config.output_dir) / 'last' / 'checkpoint.pt'))
        tqdm.write('检查点保存成功！')

    def _load_checkpoint(self):
        checkpoint_dir = Path(self.training_config.output_dir) / 'last' / 'checkpoint.pt'
        if checkpoint_dir.exists():
            tqdm.write('发现检查点，继续训练')
            checkpoint = torch.load(checkpoint_dir)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 处理调度器状态 - 检查是否存在
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            else:
                tqdm.write('警告: 检查点中没有调度器状态，将使用默认调度器')

            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            self.early_stop_best_score = checkpoint['early_stop_best_score']
            self.early_stop_counter = checkpoint['early_stop_counter']
            self.step = checkpoint['step']
            self.best_f1 = checkpoint.get('best_f1', 0)
        else:
            tqdm.write('没有检查点,从头开始训练')


def train():
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.PRE_TRAINED_DIR / 'bert-base-chinese')

    # labels
    with open(config.CHECKPOINT_DIR / 'labels.txt', 'r', encoding='utf-8') as f:
        all_labels = f.read().split('\n')
    id2label = {index: label for index, label in enumerate(all_labels)}
    label2id = {label: index for index, label in enumerate(all_labels)}

    # 模型
    model = AutoModelForTokenClassification.from_pretrained(
        config.PRE_TRAINED_DIR / 'bert-base-chinese',
        num_labels=len(all_labels),
        id2label=id2label,
        label2id=label2id,
        output_attentions=False,
        output_hidden_states=False
    )

    # 数据
    train_dataset = get_dataset('train')
    valid_dataset = get_dataset('test')

    # 使用专门用于 Token Classification 的数据整理器
    collate_fn = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        max_length=config.MAX_LENGTH,
        pad_to_multiple_of=8,
        label_pad_token_id=-100
    )

    # 评估函数 - 添加错误处理
    def compute_metrics(predictions, labels) -> dict:
        try:
            # 首先移除padding和特殊token的标签（值为-100）
            true_predictions = [
                [id2label[p] for p, l in zip(prediction, label) if l != -100]
                for prediction, label in zip(predictions, labels)
            ]
            true_labels = [
                [id2label[l] for p, l in zip(prediction, label) if l != -100]
                for prediction, label in zip(predictions, labels)
            ]

            # 检查是否有有效样本
            if not any(true_labels) or not any(true_predictions):
                return {
                    "accuracy": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "report": "No valid samples for evaluation"
                }

            # 使用seqeval计算序列标注的指标
            accuracy = accuracy_score(true_labels, true_predictions)
            precision = precision_score(true_labels, true_predictions, zero_division=0)
            recall = recall_score(true_labels, true_predictions, zero_division=0)
            f1 = f1_score(true_labels, true_predictions, zero_division=0)

            # 生成详细报告
            report = classification_report(true_labels, true_predictions, zero_division=0)

            return {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "report": report
            }
        except Exception as e:
            print(f"计算评估指标时出错: {e}")
            return {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "report": f"Error in metrics calculation: {str(e)}"
            }

    training_config = TrainingConfig(
        output_dir=str(config.CHECKPOINT_DIR),
        log_dir=str(config.LOGS_DIR),
        use_amp=True
    )

    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
        collate_fn=collate_fn,
        compute_metrics=compute_metrics,
        device=device,
        training_config=training_config
    )

    # 保存tokenizer供后续使用
    trainer.tokenizer = tokenizer

    trainer.train()

    # 训练结束后打印最终评估结果
    final_metrics = trainer.evaluate()
    print("\n最终评估结果:")
    print("=" * 50)

    # 确保所有指标都是数值类型
    numeric_metrics = {k: v for k, v in final_metrics.items() if isinstance(v, (int, float))}
    for k, v in numeric_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n详细分类报告:")
    print(final_metrics.get('report', 'No report available'))


if __name__ == '__main__':
    train()