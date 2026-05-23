import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import numpy as np
import pickle
import os
import random
import time

# 设置随机种子以保证可重复性
def set_seed(seed=42):
    """设置所有随机种子，确保实验可重复"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 配置参数
CONFIG = {
    'input_dim': 2051,
    'hidden_layers': [],  # 无隐藏层，只有一个线性层
    'dropout_rate': 0.9,  # 进一步增加Dropout率，增强正则化
    'batch_size': 64,  # 保持批次大小
    'learning_rate': 1e-8,  # 进一步降低学习率，减少过拟合
    'weight_decay': 1.0,  # 进一步增加L2正则化强度
    'num_epochs': 50,  # 更多的训练轮数
    'patience': 20,  # 早停机制
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'save_path': '模型架构/CNN_iterative_best_model.pth',
    'train_file': '模型架构/processed_data/train_set_reduced.pt',
    'val_file': '模型架构/processed_data/val_set_reduced.pt',
    'test_file': '模型架构/processed_data/test_set_reduced.pt',
    'embedding_file': '检测embedding/my_embeddings.pkl',
    'gene_pair_file': '检测文件/check_normal_pair_combined.tsv',
    'target_accuracy': 0.95,  # 目标准确率
    'max_iterations': 30  # 更多的迭代次数
}

print(f"Using device: {CONFIG['device']}")

# 数据集加载类
class GeneDataset(Dataset):
    def __init__(self, pt_file_path):
        """
        加载处理好的.pt文件
        预期文件包含字典: {'features': tensor, 'labels': tensor, ...}
        """
        print(f"正在加载数据文件: {pt_file_path}")
        try:
            data = torch.load(pt_file_path)
            print(f"数据加载成功，类型: {type(data)}")
            
            # 兼容逻辑：根据保存的具体结构进行读取
            if isinstance(data, dict):
                print(f"数据包含键: {list(data.keys())}")
                self.features = data['features']
                self.labels = data['labels']
            elif isinstance(data, (list, tuple)):
                print(f"数据长度: {len(data)}")
                self.features = data[0]
                self.labels = data[1]
            else:
                raise ValueError("不支持的.pt文件结构")

            # 确保数据类型正确
            print(f"特征形状: {self.features.shape}")
            print(f"标签形状: {self.labels.shape}")
            
            self.features = self.features.float()
            self.labels = self.labels.float().view(-1, 1)  # 确保标签是 [N, 1]
            
            print(f"处理后特征形状: {self.features.shape}")
            print(f"处理后标签形状: {self.labels.shape}")
            print(f"数据集大小: {len(self.features)}")

        except Exception as e:
            print(f"加载文件 {pt_file_path} 失败: {e}")
            import traceback
            traceback.print_exc()
            raise e

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# MLP 模型定义
class GeneFusionCNN(nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout_rate):
        super(GeneFusionCNN, self).__init__()
        
        # 全连接层
        layers = []
        in_dim = input_dim
        
        for h_dim in hidden_layers:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        
        # 输出层
        layers.append(nn.Linear(in_dim, 1))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        # 全连接层
        return self.fc(x)

# 计算性能指标
def calculate_metrics(y_true, y_pred_prob):
    # 将概率转换为0/1预测
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except:
        auc = 0.5
        
    return acc, prec, rec, f1, auc

# 训练一个epoch
def train_one_epoch(model, loader, criterion, optimizer, device):
    print("进入train_one_epoch函数")
    model.train()
    running_loss = 0.0
    batch_count = 0
    
    try:
        for batch_idx, (inputs, labels) in enumerate(loader):
            if batch_idx % 100 == 0:
                print(f"处理第 {batch_idx} 个批次")
            
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            batch_count += 1
        
        print(f"完成 {batch_count} 个批次的训练")
        epoch_loss = running_loss / len(loader.dataset)
        print(f"计算得到epoch损失: {epoch_loss:.4f}")
        return epoch_loss
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        raise e

# 验证模型
def validate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.extend(probs.flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
    
    epoch_loss = running_loss / len(loader.dataset)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    acc, prec, rec, f1, auc = calculate_metrics(all_labels, all_probs)
    
    return epoch_loss, acc, prec, rec, f1, auc

# 加载嵌入数据
def load_embeddings(embedding_file):
    try:
        with open(embedding_file, 'rb') as f:
            embeddings = pickle.load(f)
        print(f"成功加载 {len(embeddings)} 个基因的嵌入数据")
        return embeddings
    except Exception as e:
        print(f"加载嵌入数据失败: {str(e)}")
        return None

# 加载基因对
def load_gene_pairs(gene_pair_file):
    try:
        pairs = []
        with open(gene_pair_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) == 2:
                        gene1, gene2 = parts
                        # 确保基因对的顺序一致
                        if gene1 > gene2:
                            gene1, gene2 = gene2, gene1
                        pairs.append((gene1, gene2))
        print(f"成功加载 {len(pairs)} 个基因对")
        return pairs
    except Exception as e:
        print(f"加载基因对失败: {str(e)}")
        return []

# 创建特征向量
def create_features(gene1, gene2, embeddings):
    # 获取基因嵌入
    emb1 = embeddings[gene1]
    emb2 = embeddings[gene2]
    
    # 展平嵌入向量
    emb1_flat = emb1.flatten()
    emb2_flat = emb2.flatten()
    
    # 创建默认的空间标签（使用0作为默认值）
    spatial_label = 0
    spatial_onehot = np.zeros(3)
    spatial_onehot[spatial_label] = 1.0
    
    # 拼接特征
    features = np.concatenate([emb1_flat, emb2_flat, spatial_onehot])
    return features

# 数据集类
class EmbeddingDataset(Dataset):
    def __init__(self, gene_pairs, embeddings):
        self.gene_pairs = gene_pairs
        self.embeddings = embeddings
        self.features = self._create_features()

    def _create_features(self):
        features = []
        for gene1, gene2 in self.gene_pairs:
            feature = create_features(gene1, gene2, self.embeddings)
            features.append(feature)
        return torch.tensor(features, dtype=torch.float32)

    def __len__(self):
        return len(self.gene_pairs)

    def __getitem__(self, idx):
        gene1, gene2 = self.gene_pairs[idx]
        gene_pair_str = f"{gene1}::{gene2}"
        return self.features[idx], gene_pair_str

# 训练模型
def train_model():
    # 加载数据
    print("开始加载训练数据...")
    train_dataset = GeneDataset(CONFIG['train_file'])
    print("训练数据加载完成")
    
    print("开始加载验证数据...")
    val_dataset = GeneDataset(CONFIG['val_file'])
    print("验证数据加载完成")
    
    print("创建数据加载器...")
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    print(f"训练数据加载器: {len(train_loader)} 个批次")
    print(f"验证数据加载器: {len(val_loader)} 个批次")
    
    # 初始化模型
    print("初始化模型...")
    model = GeneFusionCNN(
        input_dim=CONFIG['input_dim'],
        hidden_layers=CONFIG['hidden_layers'],
        dropout_rate=CONFIG['dropout_rate']
    ).to(CONFIG['device'])
    print("模型初始化完成")
    
    # 计算类别权重，处理类别不平衡
    print("计算类别权重...")
    labels = train_dataset.labels.cpu().numpy()
    positive_count = float(sum(labels))
    negative_count = float(len(labels) - positive_count)
    print(f"训练数据中，融合基因对数量: {int(positive_count)}, 非融合基因对数量: {int(negative_count)}")
    
    # 计算类别权重
    if positive_count > 0 and negative_count > 0:
        weight = negative_count / positive_count
        print(f"类别权重: {weight:.4f}")
        # 检查是否需要类别权重
        if abs(weight - 1.0) > 0.1:
            # 创建权重张量
            pos_weight = torch.tensor([weight], device=CONFIG['device'])
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            print("使用加权损失函数")
        else:
            print("类别平衡，使用默认损失函数")
            criterion = nn.BCEWithLogitsLoss()
    else:
        print("类别不平衡不严重，使用默认损失函数")
        criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    print("损失函数和优化器定义完成")
    
    # 早停机制
    best_val_loss = float('inf')
    patience = CONFIG['patience']
    counter = 0
    
    # 训练循环
    print("开始训练循环...")
    for epoch in range(CONFIG['num_epochs']):
        print(f"\n开始第 {epoch+1} 轮训练...")
        start_time = time.time()
        
        # 训练
        print("开始训练...")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'])
        print(f"训练完成，损失: {train_loss:.4f}")
        
        # 验证
        print("开始验证...")
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc = validate_model(model, val_loader, criterion, CONFIG['device'])
        print(f"验证完成，损失: {val_loss:.4f}")
        
        # 计算训练时间
        epoch_time = time.time() - start_time
        
        # 打印训练信息
        print(f"Epoch [{epoch+1}/{CONFIG['num_epochs']}] - Time: {epoch_time:.2f}s")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")
        print("-" * 60)
        
        # 早停机制
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), CONFIG['save_path'])
            print(f"保存最佳模型到 {CONFIG['save_path']}")
        else:
            counter += 1
            if counter >= patience:
                print(f"早停机制触发，在第 {epoch+1} 轮停止训练")
                break
    
    print("训练完成，返回模型")
    return model

# 主函数
def main():
    print("=" * 80)
    print("  开始模型训练")
    print("=" * 80)
    print(f"当前配置: {CONFIG}")
    
    # 检查文件是否存在
    print("\n检查必要文件是否存在:")
    files_to_check = [
        CONFIG['train_file'],
        CONFIG['val_file'],
        CONFIG['test_file']
    ]
    
    for file_path in files_to_check:
        if os.path.exists(file_path):
            print(f"[OK] {file_path} 存在")
        else:
            print(f"[ERROR] {file_path} 不存在")
    
    # 训练模型
    print("开始训练模型...")
    model = train_model()
    print("模型训练完成")
    
    # 加载最佳模型
    if os.path.exists(CONFIG['save_path']):
        print(f"加载最佳模型: {CONFIG['save_path']}")
        try:
            model.load_state_dict(torch.load(CONFIG['save_path'], map_location=CONFIG['device']))
            model.eval()
            print("模型加载成功")
        except Exception as e:
            print(f"模型文件损坏: {e}")
    else:
        print(f"模型文件不存在: {CONFIG['save_path']}")
    
    print("\n" + "=" * 80)
    print("  模型训练完成")
    print("=" * 80)

if __name__ == "__main__":
    set_seed()
    main()
