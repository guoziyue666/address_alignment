from pathlib import Path

# 路径
ROOT_DIR = Path(__file__).parent.parent.parent
RAW_DATA_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data' / 'processed'
CHECKPOINT_DIR = ROOT_DIR / 'checkpoint'
PRE_TRAINED_DIR = ROOT_DIR / 'pretrained'
LOGS_DIR = ROOT_DIR / 'logs'

# 训练参数
BATCH_SIZE = 16
MAX_LENGTH = 128

# MySQL配置
MYSQL_CONFIG = {
    'host': '127.0.0.1',
    'port': 3306,
    'user': 'root',
    'password': 'root',
    'db': 'atguigu',
    'charset': 'utf8mb4'
}