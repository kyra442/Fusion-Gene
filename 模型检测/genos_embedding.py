from genos import create_client
import re
import pickle
import logging
from collections import defaultdict
from typing import List, Dict, Optional
import numpy as np
import time
import sys
import argparse

# ===================== 全局配置（可外部修改） =====================
# 移除硬编码的TOKEN，改为动态初始化
FASTA_PATH = "fusion_combined.fasta"  # 输入FASTA文件路径
OUTPUT_PATH = "fusion_combined_embeddings.pkl"  # 输出嵌入向量文件路径
WINDOW_SIZE = 128000  # 128kb 窗口大小
STRIDE = 64000  # 滑动步长
BATCH_SIZE = 32  # 批处理大小
MAX_RETRIES = 2  # API重试次数
LENGTH_THRESHOLD = 128000  # 判断长序列/短序列的阈值

# 日志配置（模块导入时自动初始化）
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局Genos客户端（动态初始化）
client: Optional[create_client] = None

# ===================== 初始化函数（核心新增） =====================
def init_genos_client(token: str) -> None:
    """
    初始化Genos客户端（必须在调用嵌入函数前执行）
    :param token: 用户提供的Genos API Token
    """
    global client
    if not token:
        raise ValueError("Genos API Token不能为空！")
    try:
        client = create_client(token=token)
        logger.info("Genos客户端初始化成功")
    except Exception as e:
        raise RuntimeError(f"Genos客户端初始化失败: {e}")

# ===================== 工具函数（兼容修改） =====================
def read_and_clean_fasta(file_path: str) -> Dict[str, str]:
    """
    读取并清洗FASTA文件
    :param file_path: FASTA文件路径
    :return: 字典 {基因ID: 清洗后的序列}
    """
    fasta_dict = {}
    current_id = None
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current_id = line[1:]
                fasta_dict[current_id] = ""
            else:
                # 清洗序列：大写化、去除非ATCGN字符
                cleaned = re.sub(r"[^ATCGN]", "", line.upper())
                fasta_dict[current_id] += cleaned
    
    # 过滤空序列
    fasta_dict = {k: v for k, v in fasta_dict.items() if v}
    logger.info(f"从 '{file_path}' 读取并清洗了 {len(fasta_dict)} 条有效序列")
    
    # 打印序列长度信息
    for gene_id, seq in fasta_dict.items():
        logger.info(f"序列 {gene_id}: 长度 = {len(seq)} bp")
    
    return fasta_dict

def get_single_sequence_embedding(sequence: str, gene_id: str) -> np.ndarray:
    """
    处理短序列（<=128kb）：直接调用API获取嵌入向量
    :param sequence: 清洗后的DNA序列字符串
    :param gene_id: 基因ID（用于日志输出）
    :return: 形状为 (1, 1024) 的numpy数组
    """
    # 检查客户端是否初始化
    if client is None:
        raise RuntimeError("Genos客户端未初始化！请先调用 init_genos_client(token) 初始化")
    
    logger.info(f"处理短序列 {gene_id} (长度: {len(sequence)})")
    
    retry_count = 0
    last_exception = None
    while retry_count <= MAX_RETRIES:
        try:
            res = client.get_embedding(
                sequence=sequence,
                model_name="Genos-1.2B",
                pooling_method="mean"
            )['result']
            
            # 验证并处理嵌入向量
            if 'embedding' not in res:
                raise ValueError(f"API响应缺少 'embedding' 字段，响应内容: {res}")
            
            emb = res['embedding']
            # 转换为列表
            if hasattr(emb, 'tolist'):
                emb_list = emb.tolist()
            elif isinstance(emb, list):
                emb_list = emb
            else:
                raise ValueError(f"不支持的embedding类型: {type(emb)}")
            
            # 处理维度
            if len(emb_list) == 1 and isinstance(emb_list[0], list) and len(emb_list[0]) == 1024:
                emb_list = emb_list[0]
            elif len(emb_list) != 1024:
                raise ValueError(f"embedding长度错误，预期1024，实际{len(emb_list)}")
            
            # 转换为numpy数组并调整形状为(1, 1024)
            emb_array = np.array(emb_list, dtype=np.float32).reshape(1, -1)
            
            logger.info(f"  - sequence_length: {res['sequence_length']}")
            logger.info(f"  - embedding_dim: {res['embedding_dim']}")
            logger.info(f"  - embedding_shape: {emb_array.shape}")
            
            return emb_array
        
        except Exception as e:
            last_exception = e
            retry_count += 1
            if retry_count <= MAX_RETRIES:
                wait_time = 3 ** retry_count
                logger.warning(f"序列 {gene_id} 请求失败，第 {retry_count} 次重试（{wait_time}s后）... 错误: {e}")
                time.sleep(wait_time)
    
    # 所有重试都失败
    raise RuntimeError(f"序列 {gene_id} 处理失败（已重试{MAX_RETRIES}次），最后错误: {last_exception}")

def generate_sliding_windows(sequence: str, gene_id: str) -> List[tuple]:
    """
    为长序列生成滑动窗口
    :param sequence: 清洗后的长序列字符串
    :param gene_id: 基因ID（用于日志输出）
    :return: 列表 [(基因ID, 窗口索引, 起始位置, 结束位置, 子序列)]
    """
    windows = []
    seq_len = len(sequence)
    window_index = 0
    for start in range(0, seq_len, STRIDE):
        end = start + WINDOW_SIZE
        actual_end = min(end, seq_len)
        sub_seq = sequence[start:actual_end]
        windows.append((gene_id, window_index, start, actual_end, sub_seq))
        window_index += 1
    logger.info(f"基因 {gene_id}: 长度 {seq_len} -> 切分为 {len(windows)} 个窗口")
    return windows

def get_embedding_for_batch(seq_batch: List[str]) -> np.ndarray:
    """
    批量获取窗口序列的嵌入向量
    :param seq_batch: 窗口子序列列表
    :return: 形状为 (批次大小, 1024) 的numpy数组
    """
    # 检查客户端是否初始化
    if client is None:
        raise RuntimeError("Genos客户端未初始化！请先调用 init_genos_client(token) 初始化")
    
    embeddings = []
    for seq in seq_batch:
        retry_count = 0
        success = False
        last_exception = None
        while retry_count <= MAX_RETRIES and not success:
            try:
                res = client.get_embedding(
                    sequence=seq,
                    model_name="Genos-1.2B",
                    pooling_method="mean"
                )['result']
                
                if 'embedding' not in res:
                    raise ValueError(f"API响应中缺少 'embedding' 字段。完整响应: {res}")
                
                emb = res['embedding']
                # 转换为列表
                if hasattr(emb, 'tolist'):
                    emb_list = emb.tolist()
                elif isinstance(emb, list):
                    emb_list = emb
                else:
                    raise ValueError(f"不支持的 embedding 类型: {type(emb)}")
                
                # 处理维度
                if len(emb_list) == 1 and isinstance(emb_list[0], list) and len(emb_list[0]) == 1024:
                    emb_list = emb_list[0]
                elif len(emb_list) != 1024:
                    raise ValueError(f"embedding 长度错误: {len(emb_list)}，预期 1024")
                
                emb_array = np.array(emb_list, dtype=np.float32)
                embeddings.append(emb_array)
                success = True
                
            except Exception as e:
                last_exception = e
                retry_count += 1
                if retry_count <= MAX_RETRIES:
                    wait_time = 3 ** retry_count
                    logger.warning(f"窗口序列请求失败，第 {retry_count} 次重试（{wait_time}s后）... 错误: {e}")
                    time.sleep(wait_time)
                else:
                    error_msg = (f"窗口序列处理失败（已重试{MAX_RETRIES}次），无法获取嵌入向量。"
                                 f"序列前50bp: {seq[:50]}，最后错误: {last_exception}")
                    logger.error(error_msg)
                    raise RuntimeError(error_msg) from last_exception
    
    # 检查向量形状
    if embeddings:
        first_shape = embeddings[0].shape
        for i, emb in enumerate(embeddings):
            if emb.shape != first_shape:
                raise ValueError(f"第 {i} 个向量形状 {emb.shape} 与第一个 {first_shape} 不符")
    
    return np.stack(embeddings) if embeddings else np.zeros((0, 1024))

def process_long_sequence(gene_id: str, sequence: str) -> np.ndarray:
    """
    处理长序列（>128kb）：滑动窗口 + 批量获取嵌入 + 平均池化
    :param gene_id: 基因ID（用于日志输出）
    :param sequence: 清洗后的长序列字符串
    :return: 形状为 (1, 1024) 的numpy数组
    """
    # 检查客户端是否初始化
    if client is None:
        raise RuntimeError("Genos客户端未初始化！请先调用 init_genos_client(token) 初始化")
    
    logger.info(f"处理长序列 {gene_id} (长度: {len(sequence)})")
    
    # 生成滑动窗口
    windows = generate_sliding_windows(sequence, gene_id)
    if not windows:
        raise ValueError(f"基因 {gene_id} 生成滑动窗口为空")
    
    # 提取窗口序列
    all_windows_seqs = [win[4] for win in windows]
    total_windows = len(all_windows_seqs)
    
    # 分批获取嵌入
    all_window_embeddings = []
    for batch_start in range(0, total_windows, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total_windows)
        batch_seqs = all_windows_seqs[batch_start:batch_end]
        logger.info(f"  处理批次 {batch_start//BATCH_SIZE + 1}/{(total_windows-1)//BATCH_SIZE + 1} "
                    f"(窗口 {batch_start} 到 {batch_end-1})")
        
        batch_embeddings = get_embedding_for_batch(batch_seqs)
        all_window_embeddings.append(batch_embeddings)
    
    # 合并所有窗口嵌入
    all_window_embeddings = np.vstack(all_window_embeddings)
    logger.info(f"  所有窗口嵌入完成，总嵌入矩阵形状: {all_window_embeddings.shape}")
    
    # 平均池化得到最终向量
    avg_vector = np.mean(all_window_embeddings, axis=0).reshape(1, -1)
    logger.info(f"  平均池化后向量形状: {avg_vector.shape}")
    
    return avg_vector

def process_all_sequences(fasta_path: str = None, output_path: str = None) -> Dict[str, np.ndarray]:
    """
    批量处理FASTA文件中的所有序列（核心对外接口）
    :param fasta_path: 输入FASTA路径（默认使用模块配置）
    :param output_path: 输出嵌入向量路径（None则不保存）
    :return: 字典 {基因ID: 嵌入向量(1,1024)}
    """
    # 检查客户端是否初始化
    if client is None:
        raise RuntimeError("Genos客户端未初始化！请先调用 init_genos_client(token) 初始化")
    
    # 使用传入参数或模块默认配置
    fasta_path = fasta_path or FASTA_PATH
    output_path = output_path or OUTPUT_PATH
    
    # 1. 读取并清洗FASTA
    gene_sequences = read_and_clean_fasta(fasta_path)
    if not gene_sequences:
        raise ValueError("未读取到有效序列")
    
    # 2. 分类处理序列
    final_embeddings = {}
    short_seq_count = 0
    long_seq_count = 0
    
    for gene_id, seq in gene_sequences.items():
        seq_len = len(seq)
        # 判断序列长度并选择处理方式
        if seq_len <= LENGTH_THRESHOLD:
            # 处理短序列
            emb = get_single_sequence_embedding(seq, gene_id)
            short_seq_count += 1
        else:
            # 处理长序列
            emb = process_long_sequence(gene_id, seq)
            long_seq_count += 1
        
        final_embeddings[gene_id] = emb
    
    # 3. 保存结果（如果指定输出路径）
    if output_path:
        logger.info(f"\n=== 处理统计 ===")
        logger.info(f"总序列数: {len(gene_sequences)}")
        logger.info(f"短序列数 (<=128kb): {short_seq_count}")
        logger.info(f"长序列数 (>128kb): {long_seq_count}")
        
        logger.info(f"\n保存结果到 '{output_path}'")
        with open(output_path, "wb") as f:
            pickle.dump(final_embeddings, f)
        
        # 打印结果示例
        logger.info("\n前3个基因的嵌入向量信息:")
        for i, (gene_id, vec) in enumerate(list(final_embeddings.items())[:3]):
            logger.info(f"  {gene_id}: shape={vec.shape}, mean={vec.mean():.6f}, std={vec.std():.6f}")
    
    return final_embeddings

# ===================== 命令行参数处理 + 主函数（增强） =====================
def parse_args():
    """解析命令行参数（支持用户输入Token、FASTA路径等）"""
    parser = argparse.ArgumentParser(description="Genos序列嵌入工具（需输入API Token）")
    parser.add_argument("--token", required=False, help="Genos API Token（必填，也可交互式输入）")
    parser.add_argument("--fasta", default=FASTA_PATH, help=f"输入FASTA文件路径（默认: {FASTA_PATH}）")
    parser.add_argument("--output", default=OUTPUT_PATH, help=f"输出嵌入向量路径（默认: {OUTPUT_PATH}）")
    return parser.parse_args()

def main():
    try:
        # 1. 解析命令行参数
        args = parse_args()
        
        # 2. 获取API Token（优先级：命令行参数 > 交互式输入）
        token = args.token
        if not token:
            logger.info("请输入你的Genos API Token（输入后按回车）：")
            token = input().strip()
            if not token:
                raise ValueError("API Token不能为空！")
        
        # 3. 初始化Genos客户端
        init_genos_client(token)
        
        # 4. 执行序列处理
        logger.info("=== 开始处理基因序列嵌入 ===")
        process_all_sequences(fasta_path=args.fasta, output_path=args.output)
        logger.info("\n=== 所有序列处理完成 ===")
    
    except Exception as e:
        logger.error(f"程序异常终止: {str(e)}", exc_info=True)
        sys.exit(1)

# 仅当直接运行该文件时，才执行main函数
if __name__ == "__main__":
    main()
