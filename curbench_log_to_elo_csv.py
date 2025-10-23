#!/usr/bin/env python3
import re
import pandas as pd
import argparse
from pathlib import Path

def parse_curbench_log(log_path):
    """
    Parse CurBench-style train.log.
    Extract for each epoch:
      - epoch id (continuous numbering from 1)
      - train acc
      - val acc
      - loss
    """
    # 匹配训练和验证行
    pattern_train = re.compile(r"\[ *\d+\].*?Train Data.*?Acc\s*=\s*([0-9.]+).*?Loss\s*=\s*([0-9.]+)", re.I)
    pattern_valid = re.compile(r"\[ *\d+\].*?Valid Data.*?Acc\s*=\s*([0-9.]+)", re.I)

    records = {}
    epoch_counter = 0  # 连续编号，从 1 开始

    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            m_train = pattern_train.search(line)
            if m_train:
                epoch_counter += 1
                train_acc = float(m_train.group(1))
                loss = float(m_train.group(2))
                rec = records.setdefault(epoch_counter, {})
                rec['train_acc'] = train_acc
                rec['loss'] = loss
                continue

            m_val = pattern_valid.search(line)
            if m_val:
                val_acc = float(m_val.group(1))
                rec = records.setdefault(epoch_counter, {})
                rec['val_acc'] = val_acc

    # 转成 DataFrame
    rows = []
    for e in sorted(records.keys()):
        row = {'epoch': e}
        row.update(records[e])
        rows.append(row)
    df = pd.DataFrame(rows)
    return df

def compute_elo_from_valacc(df, base_score=1000.0):
    """
    Simple Elo-like score derived from validation accuracy progression.
    """
    elo_scores = []
    score = base_score
    for i, row in df.iterrows():
        if i == 0:
            elo_scores.append(score)
            continue
        prev = df.loc[i-1, 'val_acc'] if 'val_acc' in df.columns and not pd.isna(df.loc[i-1, 'val_acc']) else df.loc[i-1].get('train_acc', 0)
        cur = row.get('val_acc', row.get('train_acc', 0))
        delta = (cur - prev) * 400.0
        score += delta
        elo_scores.append(score)
    df['Elo_Score'] = elo_scores
    return df

def main():
    parser = argparse.ArgumentParser(description="Convert CurBench train.log to Elo CSV (epoch-level)")
    parser.add_argument('--log', required=True, help='path to CurBench train.log file')
    parser.add_argument('--model', default='resnet18', help='model name used in CSV')
    parser.add_argument('--save', default='./data/classification/ImageNet/val/model_elo_scores.csv', help='output CSV path')
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"ERROR: log file not found: {log_path}")
        return

    df = parse_curbench_log(str(log_path))
    if df.empty:
        print("No epoch records parsed from log. Please check log format.")
        return

    # 填充缺失列
    for col in ['train_acc', 'val_acc', 'loss']:
        if col not in df.columns:
            df[col] = pd.NA

    df = compute_elo_from_valacc(df, base_score=1000.0)

    # 生成 CSV
    df['Model'] = args.model
    df['Image Filename'] = df['epoch'].apply(lambda e: f"epoch_{e}.png")
    out_df = df[['Image Filename', 'Model', 'train_acc', 'val_acc', 'loss', 'Elo_Score']]
    out_df = out_df.rename(columns={'train_acc':'Train_Acc','val_acc':'Val_Acc','loss':'Loss'})

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(save_path, index=False)
    print(f"Saved Elo CSV to: {save_path}")
    print("Preview (first 10 rows):")
    print(out_df.head(10).to_string(index=False))
    print("Preview (last 10 rows):")
    print(out_df.tail(10).to_string(index=False))

if __name__ == '__main__':
    main()
