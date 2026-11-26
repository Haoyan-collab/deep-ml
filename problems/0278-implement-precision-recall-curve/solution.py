import numpy as np

def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.
    
    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores
    
    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    # Your code here
    y_scores = np.array(y_scores)
    y_true = np.array(y_true)

    y_indice = np.argsort(-y_scores)
    y_scores = y_scores[y_indice]
    y_true = y_true[y_indice]
    
    tp = np.cumsum(y_true)
    pred_pos = np.arange(1,len(y_true)+1)

    indices = np.where(np.diff(y_scores))[0]
    indices = np.append(indices,len(y_scores)-1)

    precision = tp[indices]/pred_pos[indices]

    P = np.sum(y_true==1)
    if P==0:
        recall = np.zeros(len(indices))
    else:
        recall = tp[indices]/P
    
    thresholds = y_scores[indices]

    return (precision.tolist(),recall.tolist(),thresholds.tolist())






