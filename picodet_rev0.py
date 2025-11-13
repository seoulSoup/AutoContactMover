import numpy as np

def box_center(box):
    x1, y1, x2, y2 = box[:4]
    return (0.5*(x1+x2), 0.5*(y1+y2))

def iou_xyxy(a, b):
    # a: [M,4], b: [K,4]
    M, K = a.shape[0], b.shape[0]
    ious = np.zeros((M, K), dtype=np.float32)
    for i in range(M):
        ax1, ay1, ax2, ay2 = a[i]
        aarea = max(0, ax2-ax1) * max(0, ay2-ay1)
        for j in range(K):
            bx1, by1, bx2, by2 = b[j]
            iw = max(0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0, min(ay2, by2) - max(ay1, by1))
            inter = iw * ih
            barea = max(0, bx2-bx1) * max(0, by2-by1)
            union = aarea + barea - inter + 1e-6
            ious[i, j] = inter / union
    return ious

def center_in_box(cx, cy, box):
    x1, y1, x2, y2 = box[:4]
    return (cx >= x1) and (cx <= x2) and (cy >= y1) and (cy <= y2)

def relation_aware_filter(dets, cls_a=0, cls_b=1,
                          min_iou_with_parent=0.05,
                          center_required=True,
                          score_boost=True):
    """
    dets: np.ndarray [N,6] = [x1,y1,x2,y2,score,cls]
    규칙: A는 B 내부여야 함. (B는 자유)
    전략:
      1) 기본 NMS 완료된 dets를 받았다고 가정.
      2) A 박스는 (i) 중심이 어떤 B 안에 있고, (ii) 해당 B와 IoU>=min_iou_with_parent 면 유지.
      3) 선택적으로 A score를 'max IoU(A,B)'로 살짝 보정(증거 강화).
    """
    if dets.size == 0:
        return dets

    A = dets[dets[:,5] == cls_a].copy()
    B = dets[dets[:,5] == cls_b].copy()
    keep_A = []

    if len(A) > 0 and len(B) > 0:
        ious = iou_xyxy(A[:,:4], B[:,:4])  # [len(A), len(B)]
        for i, a in enumerate(A):
            cx, cy = box_center(a)
            # 후보 B: IoU와 center 조건 확인
            valid_parents = []
            for j, b in enumerate(B):
                cond_center = (not center_required) or center_in_box(cx, cy, b)
                cond_iou = ious[i, j] >= min_iou_with_parent
                if cond_center and cond_iou:
                    valid_parents.append((j, ious[i, j]))
            if valid_parents:
                if score_boost:
                    # 부모 B 중 최대 IoU로 점수 보정 (클리핑)
                    best_iou = max(v[1] for v in valid_parents)
                    a[4] = float(np.clip(a[4] * (1.0 + 0.25*best_iou), 0.0, 1.0))
                keep_A.append(a)
        A_kept = np.array(keep_A) if keep_A else np.zeros((0,6), dtype=np.float32)
    else:
        # B가 하나도 없으면 A는 모두 무효(규칙 위반)
        A_kept = np.zeros((0,6), dtype=np.float32)

    out = [A_kept, B] if len(B) > 0 else [A_kept]
    return np.concatenate(out, axis=0) if out else A_kept
