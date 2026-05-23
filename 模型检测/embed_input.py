"""
基因对预测数据处理模块
功能：加载基因嵌入、空间标签、基因对列表，生成MLP模型预测用的特征张量
"""
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import os
from typing import Dict, List, Tuple, Optional

# ===================== 可导入的核心类 =====================
class GenePairInferenceDataset(Dataset):
    """
    生成用于MLP模型预测的基因对特征张量数据集
    输入：基因嵌入文件、基因对文件、空间接触标签文件
    输出：可迭代的Dataset，返回MLP输入特征+元信息
    """
    def __init__(self, 
                 gene_emb_file: str,
                 gene_pair_file: str,
                 hic_label_file: str):
        """
        参数：
        - gene_emb_file: 单个包含所有预测基因嵌入的pkl文件（key=基因名，value=1024维张量）
        - gene_pair_file: 待预测的gene pair文件（TSV，每行geneA\tgeneB，无表头）
        - hic_label_file: 基因对接触值标签文件（TSV，有表头，第4列为空间标签）
        """
        self.gene_tensors = self._load_gene_embeddings(gene_emb_file)
        self.spatial_labels = self._load_hic_labels(hic_label_file)
        self.samples = self._build_inference_samples(gene_pair_file)

    def _load_gene_embeddings(self, emb_file: str) -> Dict[str, np.ndarray]:
        """加载基因嵌入文件，返回{基因名: 1024维float32数组}"""
        gene_tensors = {}
        try:
            with open(emb_file, 'rb') as f:
                emb_data = pickle.load(f)
            
            for gene_name, tensor in emb_data.items():
                if isinstance(tensor, np.ndarray):
                    gene_tensors[gene_name] = tensor.astype(np.float32)
                elif isinstance(tensor, torch.Tensor):
                    gene_tensors[gene_name] = tensor.cpu().numpy().astype(np.float32)
                else:
                    raise ValueError(f"不支持的嵌入类型 {type(tensor)}（仅支持numpy数组/torch张量）")
            
            print(f"✅ 成功加载 {len(gene_tensors)} 个基因的嵌入向量")
            return gene_tensors
        
        except Exception as e:
            raise RuntimeError(f"加载嵌入文件失败：{str(e)}")

    def _load_hic_labels(self, hic_file: str) -> Dict[str, int]:
        """加载空间接触标签，返回{基因对key: 空间标签(0/1/2)}"""
        spatial_labels = {}
        try:
            with open(hic_file, 'r') as f:
                f.readline()  # 跳过表头
                for line_num, line in enumerate(f, 2):
                    parts = line.strip().split('\t')
                    if len(parts) < 3:
                        print(f"⚠️  警告：第{line_num}行数据不完整，跳过")
                        continue
                
                    geneA, geneB = parts[0], parts[1]
                    try:
                    # ✅ 修复1：先转 float 再转 int
                        label = int(float(parts[2]))

                        if label not in (0, 1, 2):
                            print(f"⚠️  警告：第{line_num}行标签{label}超出范围，默认设为1")
                            label = 1
                    except ValueError:
                    # ✅ 修复2：parts[3] → parts[2]
                        print(f"⚠️  警告：第{line_num}行标签{parts[2]}非有效数字，默认设为1")
                        label = 1
                
                    key = self._get_gene_pair_key(geneA, geneB)
                    spatial_labels[key] = label
        
            print(f"✅ 成功加载 {len(spatial_labels)} 个基因对的空间标签")
            return spatial_labels
    
        except Exception as e:
            raise RuntimeError(f"加载接触标签文件失败：{str(e)}")

    def _get_gene_pair_key(self, geneA: str, geneB: str) -> str:
        """生成统一的基因对key（避免顺序/分隔符问题）"""
        return f"{min(geneA, geneB)}::{max(geneA, geneB)}"

    def _build_inference_samples(self, pair_file: str) -> List[Dict]:
        """构建待预测样本列表，过滤无效基因对"""
        samples = []
        missing_genes = set()
        
        try:
            with open(pair_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split('\t')
                    if len(parts) != 2:
                        print(f"⚠️  警告：第{line_num}行格式错误（需geneA\tgeneB），跳过")
                        continue
                    
                    geneA, geneB = parts[0], parts[1]
                    # 检查基因嵌入是否存在
                    if geneA not in self.gene_tensors:
                        missing_genes.add(geneA)
                        continue
                    if geneB not in self.gene_tensors:
                        missing_genes.add(geneB)
                        continue
                    
                    key = self._get_gene_pair_key(geneA, geneB)
                    samples.append({
                        'genes': (geneA, geneB),
                        'key': key,
                        'line_num': line_num
                    })
            
            # 输出缺失基因提示
            if missing_genes:
                print(f"⚠️  警告：共{len(missing_genes)}个基因无嵌入向量：{', '.join(missing_genes)}")
            print(f"✅ 成功构建 {len(samples)} 个待预测样本")
            return samples
        
        except Exception as e:
            raise RuntimeError(f"加载基因对文件失败：{str(e)}")

    def __len__(self) -> int:
        """返回待预测样本总数"""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str | int]:
        """生成单样本特征张量（MLP输入格式）"""
        sample = self.samples[idx]
        geneA, geneB = sample['genes']
        key = sample['key']
        
        # 加载并转换基因嵌入张量
        tensorA = torch.tensor(self.gene_tensors[geneA], dtype=torch.float32)
        tensorB = torch.tensor(self.gene_tensors[geneB], dtype=torch.float32)
        
        # 生成空间标签独热向量
        spatial_label = self.spatial_labels.get(key, 1)
        spatial_onehot = torch.zeros(3, dtype=torch.float32)
        spatial_onehot[spatial_label] = 1.0
        
        # 拼接最终特征张量（2051维）
        combined_features = torch.cat([
            tensorA.flatten(),
            tensorB.flatten(),
            spatial_onehot
        ])
        
        return {
            'features': combined_features,       # [2051] MLP输入张量
            'gene_pair': f"{geneA}::{geneB}",    # 基因对名称
            'spatial_label': torch.tensor(spatial_label, dtype=torch.long),  # 空间标签
            'line_num': sample['line_num']       # 原文件行号
        }

# ===================== 可导入的核心函数 =====================
def save_inference_data(
    dataset: GenePairInferenceDataset,
    save_dir: str = 'inference_data/',
    save_name: str = 'inference_set.pt'
) -> str:
    """
    将预测数据集保存为PT文件（可直接输入MLP模型）
    参数：
    - dataset: GenePairInferenceDataset实例
    - save_dir: 保存目录（自动创建）
    - save_name: 输出文件名
    返回：
    - save_path: 最终保存路径
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_name)
    
    # 收集所有样本数据
    all_features = []
    all_gene_pairs = []
    all_spatial_labels = []
    all_line_nums = []
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        all_features.append(sample['features'])
        all_gene_pairs.append(sample['gene_pair'])
        all_spatial_labels.append(sample['spatial_label'])
        all_line_nums.append(sample['line_num'])
    
    # 拼接为批量张量
    batch_features = torch.stack(all_features)  # [样本数, 2051]
    batch_spatial_labels = torch.stack(all_spatial_labels)  # [样本数]
    
    # 保存字典
    save_dict = {
        'features': batch_features,
        'gene_pairs': all_gene_pairs,
        'spatial_labels': batch_spatial_labels,
        'line_nums': all_line_nums
    }
    
    torch.save(save_dict, save_path)
    print(f"\n✅ 预测数据已保存至：{save_path}")
    print(f"   特征张量形状：{batch_features.shape}")
    print(f"   待预测样本数：{len(all_gene_pairs)}")
    
    return save_path

def build_inference_data(
    gene_emb_file: str,
    gene_pair_file: str,
    hic_label_file: str,
    save_dir: str = 'inference_data/',
    save_name: str = 'inference_set.pt'
) -> str:
    """
    一站式构建预测数据并保存（简化调用）
    参数：
    - gene_emb_file: 基因嵌入pkl文件路径
    - gene_pair_file: 基因对TSV文件路径
    - hic_label_file: 空间标签TSV文件路径
    - save_dir: 保存目录
    - save_name: 输出文件名
    返回：
    - save_path: 保存路径
    """
    print("========== 开始处理预测数据 ==========")
    # 初始化数据集
    dataset = GenePairInferenceDataset(
        gene_emb_file=gene_emb_file,
        gene_pair_file=gene_pair_file,
        hic_label_file=hic_label_file
    )
    # 保存数据
    save_path = save_inference_data(dataset, save_dir, save_name)
    print("========== 数据处理完成 ==========")
    return save_path

# ===================== 主函数（独立运行时使用） =====================
def main():
    """独立运行时的示例入口"""
    # 配置参数（请根据实际路径修改）
    CONFIG = {
        'gene_emb_file': '/path/to/your/gene_embeddings.pkl',
        'gene_pair_file': '/path/to/your/gene_pair.tsv',
        'hic_label_file': '/path/to/test_hic_label_pair_KR.tsv',
        'save_dir': 'inference_data/',
        'save_name': 'inference_set.pt'
    }
    
    # 调用一站式函数
    build_inference_data(
        gene_emb_file=CONFIG['gene_emb_file'],
        gene_pair_file=CONFIG['gene_pair_file'],
        hic_label_file=CONFIG['hic_label_file'],
        save_dir=CONFIG['save_dir'],
        save_name=CONFIG['save_name']
    )

if __name__ == "__main__":
    main()
