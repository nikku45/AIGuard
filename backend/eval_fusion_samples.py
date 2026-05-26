import os, random, time
from services.image_detector import image_detector
from pathlib import Path
import numpy as np

AI_DIR = Path('../datasets/image/train/ai').resolve()
REAL_DIR = Path('../datasets/image/train/real').resolve()

N_PER_CLASS = 200

ai_files = list(AI_DIR.glob('*.jpg'))
real_files = list(REAL_DIR.glob('*.jpg'))

ai_sample = random.sample(ai_files, min(N_PER_CLASS, len(ai_files)))
real_sample = random.sample(real_files, min(N_PER_CLASS, len(real_files)))

y_true = []
y_scores = []
labels = []
start = time.time()

for p in ai_sample:
    with open(p, 'rb') as f:
        b = f.read()
    try:
        res = image_detector.analyze(b)
        score = res.get('ai_probability', 0.5)
        label = res.get('label', 'Uncertain')
    except Exception as e:
        print('Error analyzing', p, e)
        score = 0.5
        label = 'Uncertain'
    y_true.append(1)
    y_scores.append(score)
    labels.append(label)

for p in real_sample:
    with open(p, 'rb') as f:
        b = f.read()
    try:
        res = image_detector.analyze(b)
        score = res.get('ai_probability', 0.5)
        label = res.get('label', 'Uncertain')
    except Exception as e:
        print('Error analyzing', p, e)
        score = 0.5
        label = 'Uncertain'
    y_true.append(0)
    y_scores.append(score)
    labels.append(label)

end = time.time()
print(f'Analyzed {len(y_true)} images in {end-start:.1f}s')

# Metrics
from math import fabs

threshold = 0.5
preds = [1 if s >= threshold else 0 for s in y_scores]

TP = sum(1 for t,p in zip(y_true,preds) if t==1 and p==1)
TN = sum(1 for t,p in zip(y_true,preds) if t==0 and p==0)
FP = sum(1 for t,p in zip(y_true,preds) if t==0 and p==1)
FN = sum(1 for t,p in zip(y_true,preds) if t==1 and p==0)

accuracy = (TP+TN)/len(y_true)
precision = TP/(TP+FP) if (TP+FP)>0 else 0.0
recall = TP/(TP+FN) if (TP+FN)>0 else 0.0

# AUC: try sklearn, else compute simple trapezoidal
auc = None
try:
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_true, y_scores)
except Exception:
    # simple approx
    sorted_pairs = sorted(zip(y_scores, y_true))
    xs = []
    ys = []
    P = sum(y_true)
    N = len(y_true)-P
    tp = 0
    fp = 0
    last_score = None
    for score, label in sorted_pairs:
        if label==1:
            tp += 1
        else:
            fp += 1
        xs.append(fp/N if N>0 else 0)
        ys.append(tp/P if P>0 else 0)
    # trapezoid
    auc = 0.0
    for i in range(1,len(xs)):
        auc += (xs[i]-xs[i-1])*(ys[i]+ys[i-1])/2

print('Results:')
print('Count:', len(y_true))
print('Accuracy:', round(accuracy,4))
print('Precision:', round(precision,4))
print('Recall:', round(recall,4))
print('AUC:', round(float(auc),4))

# Per-domain breakdown using predicted domain from image_detector._predict_domain
from collections import defaultdict
from PIL import Image
per_domain = defaultdict(list)

# Use lightweight domain prediction for grouping
all_paths = ai_sample + real_sample
for idx, path in enumerate(all_paths):
    try:
        img = Image.open(path).convert('RGB')
        dom = image_detector._predict_domain({}, img)
    except Exception:
        dom = 'error'
    per_domain[dom].append((y_true[idx], y_scores[idx]))

print('\nPer-domain counts:')
for k,v in per_domain.items():
    cnt = len(v)
    pos = sum(1 for t,s in v if t==1)
    neg = cnt - pos
    print(f'{k}: total={cnt}, ai={pos}, real={neg}')
