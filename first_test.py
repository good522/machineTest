def calc_pr_f1(true_labels, pred_labels):
    #计算 Precision、Recall 和 F1 值
    tp = fp = fn = 0

    for true, pred in zip(true_labels, pred_labels):
        if pred == 1:
            if true == 1:
                tp += 1
            else:
                fp += 1
        elif true == 1:
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)

    return precision, recall, f1


def calc_auc(pred_probs, true_labels):
    #根据预测概率计算 AUC
    pairs = sorted(zip(pred_probs, true_labels), key=lambda x: x[0], reverse=True)
    total_pos = sum(label for _, label in pairs)
    total_neg = len(pairs) - total_pos

    if total_pos == 0 or total_neg == 0:
        return 0.5  # 无法计算时返回 0.5

    auc = 0.0
    neg_count = 0
    for _, label in pairs:
        if label == 0:
            neg_count += 1
        else:
            auc += neg_count

    return auc / (total_pos * total_neg)


if __name__ == "__main__":
    true_labels = [1, 0, 1, 1, 0, 1, 0, 0]
    pred_labels = [1, 1, 1, 0, 0, 1, 1, 0]
    pred_probs = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]

    precision, recall, f1 = calc_pr_f1(true_labels, pred_labels)
    auc = calc_auc(pred_probs, true_labels)

    print(f"精确率(P)：{precision:.4f}")
    print(f"召回率(R)：{recall:.4f}")
    print(f"F1值     ：{f1:.4f}")
    print(f"AUC值    ：{auc:.4f}")
