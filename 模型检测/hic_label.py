#!/usr/bin/env python3
"""
整合流程：
1. 从bed文件和bin_chr.tsv生成基因-bin映射文件
2. 基于基因-bin映射和KR_balanced.tsv计算基因对互作值
3. 对互作值添加动态分类标签（基于中位数）
支持两种调用方式：
- 命令行传参：python script.py --bed xxx --gene_pair xxx
- 代码内传参：main(bed_file="xxx", gene_pair_file="xxx")
"""

import os
import sys
import argparse
import pandas as pd
from tqdm import tqdm


# ====================== 模块1：基因-Bin映射生成 ======================
def find_gene_bins_simple(bin_file, bed_file, output_file):
    """
    为每个基因找到所有重叠的bin，并计算重叠部分占基因长度的百分比
    参数:
    - bin_file: bin信息文件 (TSV格式，有表头)
    - bed_file: 基因信息文件 (BED格式，无表头)
    - output_file: 输出文件路径
    返回:
    - result_df: 基因-bin映射的DataFrame
    """
    print("=== 步骤1：生成基因-Bin映射 ===")
    # 1. 读取bin文件
    try:
        bin_df = pd.read_csv(bin_file, sep='\t')
        print(f"已读取bin文件: {bin_file} (数量: {len(bin_df)})")
    except Exception as e:
        print(f"读取bin文件失败: {e}")
        sys.exit(1)

    # 2. 读取bed文件
    try:
        bed_df = pd.read_csv(bed_file, sep='\t', header=None,
                            names=['chrom', 'start', 'end', 'gene_name'])
        bed_df['gene_length'] = bed_df['end'] - bed_df['start']
        print(f"已读取bed文件: {bed_file} (基因数量: {len(bed_df)})")
    except Exception as e:
        print(f"读取bed文件失败: {e}")
        sys.exit(1)

    # 3. 为每个基因找到对应的bin并计算百分比
    gene_results = {}
    for _, gene_row in bed_df.iterrows():
        gene_chrom = gene_row['chrom']
        gene_start = gene_row['start']
        gene_end = gene_row['end']
        gene_name = gene_row['gene_name']
        gene_len = gene_row['gene_length']

        # 筛选同染色体的bin
        chrom_bins = bin_df[bin_df['chrom'] == gene_chrom]
        if len(chrom_bins) == 0:
            gene_results[gene_name] = []
            continue

        # 筛选重叠的bin
        overlapping_bins = chrom_bins[
            (chrom_bins['start'] < gene_end) &
            (chrom_bins['end'] > gene_start)
        ].sort_values('bin_id').reset_index(drop=True)

        if len(overlapping_bins) == 0:
            gene_results[gene_name] = []
            continue

        # 计算每个bin的重叠百分比
        gene_bins_info = []
        for _, bin_row in overlapping_bins.iterrows():
            bin_id = bin_row['bin_id']
            bin_start = bin_row['start']
            bin_end = bin_row['end']

            overlap_start = max(gene_start, bin_start)
            overlap_end = min(gene_end, bin_end)
            overlap_len = overlap_end - overlap_start

            if overlap_len <= 0:
                continue

            percentage_of_gene = (overlap_len / gene_len) * 100
            gene_bins_info.append((bin_id, round(percentage_of_gene, 2)))

        gene_results[gene_name] = gene_bins_info

    # 4. 准备输出数据
    output_rows = []
    for gene_name, bin_info_list in gene_results.items():
        row_data = [gene_name]
        for bin_id, percentage in bin_info_list:
            row_data.extend([bin_id, percentage])
        output_rows.append(row_data)

    # 5. 统一列数并填充空值
    max_cols = max(len(row) for row in output_rows) if output_rows else 1
    column_names = ['gene_name']
    for i in range(1, (max_cols - 1) // 2 + 1):
        column_names.extend([f'bin{i}_id', f'bin{i}_percentage'])

    padded_rows = []
    for row in output_rows:
        padded_row = row + [''] * (max_cols - len(row))
        padded_rows.append(padded_row)

    # 6. 保存结果
    result_df = pd.DataFrame(padded_rows, columns=column_names)
    try:
        result_df.to_csv(output_file, sep='\t', index=False)
        print(f"基因-Bin映射文件已保存: {output_file}")
    except Exception as e:
        print(f"保存基因-Bin映射文件失败: {e}")
        sys.exit(1)

    return result_df


# ====================== 模块2：基因对互作计算 ======================
def load_gene_bins(bin_file):
    """加载基因-bin映射文件，构建基因到bin及比例的字典"""
    gene_bin_map = {}
    df = pd.read_csv(bin_file, sep="\t")
    for _, row in df.iterrows():
        gene = row['gene_name']
        bins = []
        # 遍历bin列（最多支持bin1~bin5，可扩展）
        for i in range(1, 6):
            bin_id = row.get(f'bin{i}_id')
            bin_perc = row.get(f'bin{i}_percentage')
            if pd.notna(bin_id) and pd.notna(bin_perc):
                bins.append((int(bin_id), bin_perc / 100.0))  # 百分比转小数
        if bins:
            gene_bin_map[gene] = bins
    return gene_bin_map


def load_bin_interactions(kr_file):
    """加载KR互作文件，构建bin对到KR值的字典（双向映射）"""
    bin_interaction_map = {}
    df = pd.read_csv(kr_file, sep="\t")
    for _, row in df.iterrows():
        bin1 = int(row.iloc[0])
        bin2 = int(row.iloc[1])
        kr_value = row.iloc[3]  # 第四列是KR值（根据实际文件调整）
        if bin1 != bin2:
            bin_interaction_map[(bin1, bin2)] = kr_value
            bin_interaction_map[(bin2, bin1)] = kr_value
    return bin_interaction_map


def calculate_gene_pair_interaction(geneA, geneB, gene_bin_map, bin_interaction_map):
    """计算单个基因对的互作值"""
    binsA = gene_bin_map.get(geneA, [])
    binsB = gene_bin_map.get(geneB, [])
    if not binsA or not binsB:
        return None

    # 计算互作值a (A→B)
    a = 0.0
    for (binA, percA) in binsA:
        for (binB, percB) in binsB:
            if binA == binB:
                continue
            kr = bin_interaction_map.get((binA, binB), 0.0)
            a += percA * kr

    # 计算互作值b (B→A)
    b = 0.0
    for (binB, percB) in binsB:
        for (binA, percA) in binsA:
            if binB == binA:
                continue
            kr = bin_interaction_map.get((binB, binA), 0.0)
            b += percB * kr

    # 求均值
    if a == 0 and b == 0:
        return 0.0
    return (a + b) / 2.0


def calculate_gene_pair_kr(gene_bin_file, kr_balanced_file, gene_pair_file, output_kr_file):
    """
    批量计算基因对的KR互作值
    参数:
    - gene_bin_file: 基因-bin映射文件（步骤1输出）
    - kr_balanced_file: KR_balanced.tsv文件
    - gene_pair_file: 基因对文件（geneA<tab>geneB）
    - output_kr_file: 基因对KR值输出文件
    """
    print("\n=== 步骤2：计算基因对KR互作值 ===")
    # 加载数据
    print("加载基因-Bin映射...")
    gene_bin_map = load_gene_bins(gene_bin_file)
    print("加载Bin互作数据...")
    bin_interaction_map = load_bin_interactions(kr_balanced_file)
    print("加载基因对列表...")
    pair_df = pd.read_csv(gene_pair_file, sep="\t", header=None, names=['geneA', 'geneB'])

    # 计算每对基因的互作值
    results = []
    print("计算互作值...")
    for _, row in tqdm(pair_df.iterrows(), total=len(pair_df)):
        geneA = row['geneA']
        geneB = row['geneB']
        interaction = calculate_gene_pair_interaction(geneA, geneB, gene_bin_map, bin_interaction_map)
        results.append({'geneA': geneA, 'geneB': geneB, 'contact_value': interaction})

    # 保存结果
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_kr_file, sep="\t", index=False)
    print(f"基因对KR值文件已保存: {output_kr_file}")
    return result_df


# ====================== 模块3：动态添加分类标签 ======================
def add_hic_label(kr_input_file, output_label_file):
    """
    为KR值添加动态分类标签（基于contact_value列的中位数）：
    - 0: contact_value=0.0
    - 1: 0 < contact_value ≤ 中位数
    - 2: contact_value > 中位数
    - -1: 其他（如NaN/异常值）
    参数:
    - kr_input_file: 基因对KR值文件（步骤2输出）
    - output_label_file: 带标签的输出文件
    """
    print("\n=== 步骤3：添加动态Hi-C分类标签（基于中位数） ===")
    # 读取KR值文件
    df = pd.read_csv(kr_input_file, sep="\t")

    # 处理空值并转换为数值类型
    df['contact_value'] = pd.to_numeric(df['contact_value'], errors='coerce')

    # 计算非0值的中位数
    valid_values = df[
        (df['contact_value'] > 0) & 
        (pd.notna(df['contact_value']))
    ]['contact_value']
    
    if len(valid_values) == 0:
        print("警告：没有找到>0的有效contact_value，无法计算中位数！")
        median_value = 0.0
    else:
        median_value = valid_values.median()
        print(f"计算得到有效contact_value的中位数: {median_value:.4f}")

    # 定义动态标签规则
    def get_dynamic_label(val):
        if pd.isna(val):
            return -1
        val = float(val)
        if val == 0.0:
            return 0
        elif 0 < val <= median_value:
            return 1
        elif val > median_value:
            return 2
        else:
            return -1

    # 添加标签列
    df['Label'] = df['contact_value'].apply(get_dynamic_label)

    # 打印标签分布统计
    label_counts = df['Label'].value_counts().sort_index()
    print("\n标签分布统计:")
    for label, count in label_counts.items():
        label_desc = {
            -1: "异常值/空值",
            0: "contact_value=0",
            1: f"0 < 值 ≤ {median_value:.4f}",
            2: f"值 > {median_value:.4f}"
        }.get(label, "未知标签")
        print(f"  标签{label} ({label_desc}): {count} 条")

    # 保存结果
    df.to_csv(output_label_file, sep="\t", index=False)
    print(f"\n带动态标签的文件已保存: {output_label_file}")
    return df, median_value


# ====================== 主函数：支持代码内传参 + 命令行传参 ======================
def main(bed_file=None, gene_pair_file=None, bin_chr="bin_chr.tsv", kr_balanced="KR_balanced.tsv", output_prefix="result"):
    """
    整合全流程主函数（支持代码内直接传参）
    参数:
    - bed_file: 输入的BED文件路径（必填）
    - gene_pair_file: 输入的基因对文件路径（必填）
    - bin_chr: bin_chr.tsv文件路径（默认：当前目录）
    - kr_balanced: KR_balanced.tsv文件路径（默认：当前目录）
    - output_prefix: 输出文件前缀（默认：result）
    """
    # ------------- 兼容命令行参数解析 -------------
    # 如果代码内未传必填参数（bed/gene_pair），则解析命令行参数
    if bed_file is None or gene_pair_file is None:
        parser = argparse.ArgumentParser(description='整合流程：基因-Bin映射 → 基因对KR计算 → 动态标签标注（基于中位数）')
        parser.add_argument('--bed', required=True, help='输入的BED文件路径（基因位置信息）')
        parser.add_argument('--gene_pair', required=True, help='输入的基因对文件路径（geneA<tab>geneB）')
        parser.add_argument('--bin_chr', default='bin_chr.tsv', help='bin_chr.tsv文件路径（默认：当前目录）')
        parser.add_argument('--kr_balanced', default='KR_balanced.tsv', help='KR_balanced.tsv文件路径（默认：当前目录）')
        parser.add_argument('--output_prefix', default='result', help='输出文件前缀（默认：result）')
        args = parser.parse_args()
        
        # 用命令行参数赋值
        bed_file = args.bed
        gene_pair_file = args.gene_pair
        bin_chr = args.bin_chr
        kr_balanced = args.kr_balanced
        output_prefix = args.output_prefix

    # ------------- 核心流程逻辑 -------------
    # 定义文件路径
    temp_gene_bin_file = f"{output_prefix}_gene_bin.tsv"
    temp_kr_file = f"{output_prefix}_pair_KR.tsv"
    final_label_file = f"{output_prefix}_hic_label.tsv"

    # 检查必要文件是否存在
    for file_path in [bin_chr, kr_balanced]:
        if not os.path.exists(file_path):
            print(f"错误：文件 {file_path} 不存在！")
            sys.exit(1)

    # 执行全流程
    try:
        # 步骤1：生成基因-Bin映射
        find_gene_bins_simple(
            bin_file=bin_chr,
            bed_file=bed_file,
            output_file=temp_gene_bin_file
        )

        # 步骤2：计算基因对KR值
        calculate_gene_pair_kr(
            gene_bin_file=temp_gene_bin_file,
            kr_balanced_file=kr_balanced,
            gene_pair_file=gene_pair_file,
            output_kr_file=temp_kr_file
        )

        # 步骤3：添加动态标签
        _, median_value = add_hic_label(
            kr_input_file=temp_kr_file,
            output_label_file=final_label_file
        )

        print("\n=== 全流程执行完成 ===")
        print(f"最终输出文件: {final_label_file}")
        print(f"中间文件1（基因-Bin映射）: {temp_gene_bin_file}")
        print(f"中间文件2（基因对KR值）: {temp_kr_file}")
        print(f"本次使用的动态中位数阈值: {median_value:.4f}")

    except Exception as e:
        print(f"执行失败: {e}")
        sys.exit(1)


# ------------- 保留命令行执行入口 -------------
if __name__ == "__main__":
    main()
